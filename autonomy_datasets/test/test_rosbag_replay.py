# Copyright Thinking Cars GmbH
# SPDX-License-Identifier: Apache-2.0

"""Integration tests verifying the rosbag record/replay round-trip of the dataset node.

A first run (``write_rosbag:=true``, ``overwrite_rosbag:=true``) records the generated samples
to a rosbag; a second run replays them from that rosbag instead of regenerating from the raw
data. A third run (``replay_only:=true``) replays them without the raw data being available. The
tests confirm which path each run takes and that the replayed data, including the scene IDs,
matches what was recorded. Two further runs (``replay_scenes``) replay the rosbag of a selected
scene only, and fail rather than replay a subset of the selected scenes if one has no rosbag.
"""

import collections
import os
import re
import shutil
import tempfile
import time
from unittest import mock

import rosbag2_py
import yaml
from ament_index_python import get_package_share_directory
from autonomy_datasets.autonomy_datasets import DATASET_ADAPTERS
from autonomy_datasets.datasets.rosbag.rosbag import find_existing_rosbags, get_rosbag_root_dir
from autonomy_datasets_msgs.msg import ObjectListMetaInfo, SampleInfo
from autonomy_datasets_msgs.srv import RequestSamples
from custom_rosbag_recordings import (
    compress_image,
    compress_point_cloud,
    DURATION_NS,
    image,
    point_cloud,
    recorded_messages,
    stamp_ns,
    START_NS,
    TOPICS,
    write_recording,
)
from dataset_test_base import DatasetNodeTestBase, SAMPLE_INFO_TOPIC
from mcap.reader import make_reader
from perception_msgs.msg import EgoData, ObjectList
from point_cloud_interfaces.msg import CompressedPointCloud2
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.serialization import deserialize_message
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CompressedImage, Image, Imu, PointCloud2
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage

# Timeout for a recording run to generate all samples and close its rosbag.
RECORD_TIMEOUT_S = 300.0

# Timeout for a log line of a node that is still running to reach its captured log file.
LOG_FLUSH_TIMEOUT_S = 30.0

# QoS of the subscriptions to replayed topics, deep enough to hold all replayed messages, so that none is dropped
# while the test node does not spin.
REPLAY_QOS = QoSProfile(
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.VOLATILE,
    history=HistoryPolicy.KEEP_LAST,
    depth=10_000,
)

# Color escape sequences the ROS console logger wraps its output in.
ANSI_ESCAPE_PATTERN = re.compile(r"\x1b\[[0-9;]*m")


class RosbagRoundtripTestBase(DatasetNodeTestBase):
    """Verify the record-then-replay rosbag round-trip.

    Subclasses set :attr:`DATASET`, :attr:`ROUNDTRIP_CONFIG` (a parameter file that keeps
    generation fast, i.e. no image/point-cloud decode) and :attr:`ROUNDTRIP_TOPICS` (the topics
    that configuration publishes).
    """

    ROUNDTRIP_CONFIG: str = ""
    ROUNDTRIP_TOPICS: dict = {}
    #: Whether the dataset stores a map next to each rosbag (only datasets that provide one).
    ROUNDTRIP_EXPECTS_MAP: bool = False
    #: Topics whose first replayed message is checked by :meth:`_assert_replayed`.
    ROUNDTRIP_CAPTURED_TOPICS: tuple = ()
    #: Topics whose replayed messages are counted, by their type, see :meth:`_expected_message_count`.
    ROUNDTRIP_COUNTED_TOPICS: dict = {}

    def _expected_message_count(self, topic, stored_counts):
        """Return the number of messages replaying all recorded rosbags publishes on a counted topic.

        Args:
            topic: Counted topic.
            stored_counts: Number of the messages of each topic stored in the recorded rosbags.
        """
        return stored_counts.get(topic, 0)

    def _expected_listed_counts(self, stored_counts):
        """Return the number of messages of each topic the sample infos of all replayed samples list, by default every stored one.

        Args:
            stored_counts: Number of the messages of each topic stored in the recorded rosbags.
        """
        # the sample infos list the topics by their resolved names, also those stored relative
        return {"/" + topic.lstrip("/"): count for topic, count in stored_counts.items()}

    def _expected_first_clock(self, bag_path):
        """Return (sec, nanosec) of the first sample replayed from a rosbag, by default of its first ``/clock`` message."""
        return self._first_clock_in_bag(bag_path)

    def _count_messages(self, topics):
        """Subscribe to topics, returning the number of messages received on each, which grows as they are received."""
        counts = dict.fromkeys(topics, 0)

        def count(topic):
            def callback(_):
                counts[topic] += 1

            return callback

        for topic, message_type in topics.items():
            subscription = self.node.create_subscription(message_type, topic, count(topic), REPLAY_QOS)
            self.addCleanup(self.node.destroy_subscription, subscription)
        return counts

    def _collect_sample_infos(self, topic=SAMPLE_INFO_TOPIC):
        """Subscribe to the sample info, returning the received sample infos, which grow as they are received."""
        sample_infos = []
        subscription = self.node.create_subscription(SampleInfo, topic, sample_infos.append, REPLAY_QOS)
        self.addCleanup(self.node.destroy_subscription, subscription)
        return sample_infos

    def _assert_replayed(self, bag_path, first_messages):
        """Assert properties of a recorded rosbag and of the first messages replayed from it specific to the dataset."""

    def _write_temp_config(self):
        """Write ``ROUNDTRIP_CONFIG`` to a temp file and schedule its removal."""
        fd, path = tempfile.mkstemp(suffix=".yml", prefix=f"{self.DATASET}_roundtrip_")
        with os.fdopen(fd, "w") as config_file:
            config_file.write(self.ROUNDTRIP_CONFIG)
        self.addCleanup(os.remove, path)
        return path

    def _temp_log(self):
        """Return a temp file path for capturing a node's output, scheduled for removal."""
        fd, path = tempfile.mkstemp(suffix=".log", prefix=f"{self.DATASET}_roundtrip_")
        os.close(fd)
        self.addCleanup(os.remove, path)
        return path

    @staticmethod
    def _read(path):
        """Read a captured log file as text."""
        with open(path, "r", errors="replace") as log_file:
            return log_file.read()

    def _wait_for_log(self, proc, log_path, marker, timeout_s):
        """Wait until ``marker`` appears in the process log, the process ends, or timeout."""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if marker in self._read(log_path):
                return True
            if proc.poll() is not None:  # process ended (e.g. crashed) without the marker
                break
            time.sleep(0.5)
        return marker in self._read(log_path)

    @property
    def _dataset_path(self):
        """Return the directory of the dataset, below which its rosbags are stored."""
        return os.path.join(self.datasets_path, self.DATASET)

    @property
    def _dataset_version(self):
        """Return the adapter version whose rosbags a run of this dataset records and replays."""
        return DATASET_ADAPTERS[self.DATASET].VERSION

    @staticmethod
    def _split_of(params):
        """Return the ``dataset_split`` set by the contents of a parameter file, or None."""
        for node_params in params.values():
            if isinstance(node_params, dict):
                split = (node_params.get("ros__parameters") or {}).get("dataset_split")
                if split:
                    return split
        return None

    def _configured_split(self):
        """Return the dataset split the round-trip runs record and replay.

        ``ROUNDTRIP_CONFIG`` may leave the split to the parameter file shipped with the package,
        which is consulted as the node would whenever the round-trip config does not set one.
        """
        split = self._split_of(yaml.safe_load(self.ROUNDTRIP_CONFIG) or {})
        if split is None:
            packaged_config = os.path.join(
                get_package_share_directory("autonomy_datasets"),
                "config",
                f"params_{self.DATASET}.yml",
            )
            with open(packaged_config) as config_file:
                split = self._split_of(yaml.safe_load(config_file) or {})
        self.assertIsNotNone(split, msg=f"Neither round-trip nor packaged config sets 'dataset_split' for '{self.DATASET}'")
        return split

    def _find_bags(self):
        """Return the rosbags of this run's dataset version and split, in the order they are replayed.

        The node stores rosbags in a subfolder per dataset adapter version and only picks up the
        ones of the version and split it runs with, so the lookup here is scoped the same way and
        through the same helper. Rosbags of another version or split belong to a different run:
        they are never replayed here, so treating them as recorded by this run would compare the
        replayed data against a rosbag the run never wrote, and delete them on cleanup.
        """
        return find_existing_rosbags(self._dataset_path, self.DATASET, self._configured_split(), self._dataset_version)

    def _remove_recorded_bags(self):
        """Remove the rosbags this run recorded, including the maps stored with them."""
        for bag_path in self._find_bags():
            shutil.rmtree(bag_path, ignore_errors=True)

    @staticmethod
    def _first_clock_in_bag(bag_path):
        """Return (sec, nanosec) of the first ``/clock`` message in a rosbag, or None."""
        reader = rosbag2_py.SequentialReader()
        reader.open(
            rosbag2_py.StorageOptions(uri=bag_path, storage_id="mcap"),
            rosbag2_py.ConverterOptions(input_serialization_format="", output_serialization_format=""),
        )
        try:
            while reader.has_next():
                topic, data, _ = reader.read_next()
                if topic == "/clock":
                    clock = deserialize_message(data, Clock)
                    return clock.clock.sec, clock.clock.nanosec
        finally:
            reader.close()
        return None

    @staticmethod
    def _read_stored_map(bag_path):
        """Return the map contents stored next to a rosbag, or None if none is stored."""
        metadata_path = os.path.join(bag_path, "map.yaml")
        if not os.path.isfile(metadata_path):
            return None
        with open(metadata_path) as metadata_file:
            metadata = yaml.safe_load(metadata_file) or {}
        map_path = os.path.join(bag_path, metadata.get("map_contents_file", "map.osm"))
        if not os.path.isfile(map_path):
            return None
        with open(map_path) as map_file:
            return map_file.read()

    @staticmethod
    def _first_map_log_line(output):
        """Return the first map parameter update logged by a node run, or None."""
        marker = "Updated map parameters"
        for line in output.splitlines():
            if marker in line:
                return ANSI_ESCAPE_PATTERN.sub("", line[line.index(marker) :]).rstrip()
        return None

    @staticmethod
    def _logged_map_size(map_log_line):
        """Return the ``map_contents`` size reported by a map parameter log line, or None."""
        match = re.search(r"map_contents size=(\d+)", map_log_line)
        return int(match.group(1)) if match else None

    def test_records_then_replays_rosbag(self):
        """First run records to a rosbag; second run replays it instead of regenerating."""
        config = self._write_temp_config()
        bags_dir = get_rosbag_root_dir(self._dataset_path, self._dataset_version)
        # Bags mutate the (mounted) dataset; remove whatever this test produces afterwards.
        self.addCleanup(self._remove_recorded_bags)

        # --- Run 1: generate samples from raw data and record them to a rosbag. ---
        record_log = self._temp_log()
        record_proc = self._launch(
            log_path=record_log,
            config=config,
            write_rosbag="true",
            overwrite_rosbag="true",
            publish_samples="false",
            wait_for_ack="false",
        )
        # The node shuts itself down once generation is complete; wait for the completion log
        # (printed once the rosbag has been written and closed), after which the process exits.
        finished = self._wait_for_log(record_proc, record_log, "Finished publishing all samples", RECORD_TIMEOUT_S)
        self._terminate_launch(record_proc)
        self.assertTrue(finished, msg=f"Recording run did not finish in time:\n{self._read(record_log)}")

        record_output = self._read(record_log)
        self.assertNotIn(
            "replaying instead of generating",
            record_output,
            msg="First run must generate samples from raw data, not replay a rosbag",
        )

        bags = self._find_bags()
        self.assertTrue(bags, msg=f"First run recorded no rosbag in '{bags_dir}'")
        recorded_first_clock = self._expected_first_clock(bags[0])
        self.assertIsNotNone(recorded_first_clock, msg="Recorded rosbag contains no /clock messages")

        # The scene's map is stored next to the rosbag, as it is no topic but a set of parameters.
        recorded_map_params = None
        if self.ROUNDTRIP_EXPECTS_MAP:
            stored_map = self._read_stored_map(bags[0])
            self.assertTrue(stored_map, msg=f"First run stored no map next to the rosbag '{bags[0]}'")
            recorded_map_params = self._first_map_log_line(record_output)
            self.assertIsNotNone(recorded_map_params, msg="First run set no map parameters")
            self.assertEqual(
                self._logged_map_size(recorded_map_params),
                len(stored_map),
                msg="Map stored next to the rosbag differs from the map set as parameter",
            )

        # --- Run 2: replay the recorded rosbag instead of regenerating from raw data. ---
        # subscribed before the replay starts, so that every replayed message is counted
        replayed_counts = self._count_messages(self.ROUNDTRIP_COUNTED_TOPICS)
        sample_infos = self._collect_sample_infos()
        replay_log = self._temp_log()
        replay_proc = self._launch(
            log_path=replay_log,
            config=config,
            write_rosbag="false",
            overwrite_rosbag="false",
            publish_samples="true",
            wait_for_ack="true",
        )
        first_messages = self._assert_topics_published(
            self.ROUNDTRIP_TOPICS, capture_first=("/clock", *self.ROUNDTRIP_CAPTURED_TOPICS)
        )

        # Unlike the recording run, this node keeps running, so its output is only guaranteed to
        # have reached the captured log once the expected line shows up there.
        replaying = self._wait_for_log(replay_proc, replay_log, "replaying instead of generating", LOG_FLUSH_TIMEOUT_S)
        self.assertTrue(
            replaying,
            msg=f"Second run must replay the recorded rosbag, not regenerate from raw data:\n{self._read(replay_log)}",
        )

        # The map parameters must be restored from the stored map, not from the raw dataset.
        if self.ROUNDTRIP_EXPECTS_MAP:
            self._wait_for_log(replay_proc, replay_log, "Updated map parameters", LOG_FLUSH_TIMEOUT_S)
            self.assertEqual(
                self._first_map_log_line(self._read(replay_log)),
                recorded_map_params,
                msg="Map parameters restored on replay do not match the ones set while recording",
            )

        # --- The replayed data must match what was recorded. ---
        replayed_clock = first_messages.get("/clock")
        self.assertIsNotNone(replayed_clock, msg="No /clock message received during replay")
        self.assertEqual(
            (replayed_clock.clock.sec, replayed_clock.clock.nanosec),
            recorded_first_clock,
            msg="First /clock replayed does not match the recorded rosbag",
        )
        self._assert_replayed(bags[0], first_messages)

        # every stored message is replayed, also if a sample holds more messages of a topic than its publisher queues
        if replayed_counts:
            stored_counts = {}
            for bag_path in bags:
                for topic in rosbag2_py.MetadataIo().read_metadata(bag_path).topics_with_message_count:
                    stored_counts[topic.topic_metadata.name] = (
                        stored_counts.get(topic.topic_metadata.name, 0) + topic.message_count
                    )
            expected_counts = {topic: self._expected_message_count(topic, stored_counts) for topic in replayed_counts}
            finished = self._wait_for_log(replay_proc, replay_log, "Finished publishing all samples", RECORD_TIMEOUT_S)
            self.assertTrue(finished, msg=f"Replay did not finish in time:\n{self._read(replay_log)}")
            # the replayed messages have been received, but their callbacks may not have been called yet
            self._spin_until(lambda: replayed_counts == expected_counts, LOG_FLUSH_TIMEOUT_S)
            self.assertEqual(replayed_counts, expected_counts, msg="Replay did not publish every stored message")
            # one sample info per replayed sample, listing the topic and header of each of its messages
            listed_counts = self._expected_listed_counts(stored_counts)
            num_samples = listed_counts["/clock"]
            self._spin_until(lambda: len(sample_infos) == num_samples, LOG_FLUSH_TIMEOUT_S)
            self.assertEqual([info.sample_id for info in sample_infos], list(range(num_samples)))
            self.assertTrue(all(len(info.headers) == len(info.topics) for info in sample_infos))
            self.assertEqual(
                collections.Counter(topic for info in sample_infos for topic in info.topics),
                collections.Counter(listed_counts),
                msg="Sample infos do not list the messages of the replayed samples",
            )
        self._terminate_launch(replay_proc)

        # --- Run 3: replay the recorded rosbags without the raw data of the dataset. ---
        # a datasets directory that holds the rosbags of the dataset, but none of its raw data
        rosbags_only_datasets_path = tempfile.mkdtemp(prefix=f"{self.DATASET}_rosbags_only_")
        self.addCleanup(shutil.rmtree, rosbags_only_datasets_path)
        os.makedirs(os.path.join(rosbags_only_datasets_path, self.DATASET))
        os.symlink(get_rosbag_root_dir(self._dataset_path), os.path.join(rosbags_only_datasets_path, self.DATASET, "bags"))
        replay_only_log = self._temp_log()
        replay_only_proc = self._launch(
            log_path=replay_only_log,
            config=config,
            datasets_path=rosbags_only_datasets_path,
            replay_only="true",
            write_rosbag="false",
            overwrite_rosbag="false",
            start_paused="true",
            publish_samples="true",
            wait_for_ack="false",
        )
        client = self.node.create_client(RequestSamples, "/datasets/request_samples")
        self.assertTrue(
            client.wait_for_service(timeout_sec=LOG_FLUSH_TIMEOUT_S),
            msg=f"Replay without raw data offers no sample request service:\n{self._read(replay_only_log)}",
        )
        future = client.call_async(RequestSamples.Request(mode=RequestSamples.Request.MODE_ALL_SAMPLES))
        self._spin_until(future.done, RECORD_TIMEOUT_S)
        self.assertTrue(future.done(), msg=f"Replay without raw data did not publish all samples:\n{self._read(replay_only_log)}")
        response = future.result()
        self.assertTrue(response.end_of_dataset, msg=response.message)

        # the scene IDs published during replay must be the ones the samples were generated with
        recorded_scene_ids = re.findall(r"Processing scene \d+: (\S+)", ANSI_ESCAPE_PATTERN.sub("", record_output))
        self.assertTrue(recorded_scene_ids, msg=f"First run logged no scene:\n{record_output}")
        self.assertEqual(
            list(dict.fromkeys(response.published_scene_ids)),
            recorded_scene_ids,
            msg="Scene IDs published during replay differ from the ones published during the rosbag generation",
        )
        self._terminate_launch(replay_only_proc)

        # --- Run 4: replay the rosbag of a selected scene only, which is selected by its scene ID. ---
        selected_scene_id = recorded_scene_ids[-1]
        selected_log = self._temp_log()
        selected_proc = self._launch(
            log_path=selected_log,
            config=config,
            datasets_path=rosbags_only_datasets_path,
            replay_scenes=selected_scene_id,
            write_rosbag="false",
            overwrite_rosbag="false",
            start_paused="true",
            publish_samples="true",
            wait_for_ack="false",
        )
        # the service of the previous run may still be known; requests are only sent once this run waits for one
        self.assertTrue(
            self._wait_for_log(selected_proc, selected_log, "Playback is waiting for a sample request", RECORD_TIMEOUT_S),
            msg=f"Replay of a selected scene does not wait for a sample request:\n{self._read(selected_log)}",
        )
        self.assertTrue(client.wait_for_service(timeout_sec=LOG_FLUSH_TIMEOUT_S))
        future = client.call_async(RequestSamples.Request(mode=RequestSamples.Request.MODE_ALL_SAMPLES))
        self._spin_until(future.done, RECORD_TIMEOUT_S)
        self.assertTrue(future.done(), msg=f"Replay of a selected scene did not publish all samples:\n{self._read(selected_log)}")
        response = future.result()
        self.assertTrue(response.success, msg=response.message)
        self.assertEqual(
            list(dict.fromkeys(response.published_scene_ids)),
            [selected_scene_id],
            msg="Replay of a selected scene published other scenes than the selected one",
        )
        self._terminate_launch(selected_proc)

        # --- Run 5: a selected scene without a rosbag fails the replay instead of replaying the others. ---
        missing_log = self._temp_log()
        missing_proc = self._launch(
            log_path=missing_log,
            config=config,
            datasets_path=rosbags_only_datasets_path,
            replay_scenes=f"{selected_scene_id},scene-without-rosbag",
            write_rosbag="false",
            overwrite_rosbag="false",
            start_paused="false",
            publish_samples="true",
            wait_for_ack="false",
        )
        failed = self._wait_for_log(
            missing_proc, missing_log, "No rosbag of 1 of the 2 scene(s) of 'replay_scenes'", LOG_FLUSH_TIMEOUT_S
        )
        self._terminate_launch(missing_proc)
        missing_output = self._read(missing_log)
        self.assertTrue(failed, msg=f"Replay of a selected scene without a rosbag did not fail:\n{missing_output}")
        self.assertIn("scene-without-rosbag", missing_output)
        self.assertNotIn("Replaying scene", missing_output, msg="Replay of the other selected scenes started")

        # --- Run 6: data of a selected scene that turns out corrupted while replaying fails the request. ---
        # overwriting data within the rosbag keeps it looking complete, so that it is only noticed while replaying; the
        # start of its largest chunk, i.e. message, is overwritten, as corrupted bytes within e.g. a JPEG image or a
        # compressed point cloud are read without an error, and as every sample requires its small '/clock' message
        selected_bag = next(bag for bag in bags if bag.endswith(f"_{selected_scene_id}"))
        mcap_path = next(os.path.join(selected_bag, name) for name in sorted(os.listdir(selected_bag)) if name.endswith(".mcap"))
        with open(mcap_path, "r+b") as mcap_file:
            largest_chunk = max(make_reader(mcap_file).get_summary().chunk_indexes, key=lambda chunk: chunk.chunk_length)
            mcap_file.seek(largest_chunk.chunk_start_offset)
            mcap_file.write(b"\x5a" * 1_000)
        corrupted_log = self._temp_log()
        corrupted_proc = self._launch(
            log_path=corrupted_log,
            config=config,
            datasets_path=rosbags_only_datasets_path,
            replay_scenes=selected_scene_id,
            write_rosbag="false",
            overwrite_rosbag="false",
            start_paused="true",
            publish_samples="true",
            wait_for_ack="false",
        )
        self.assertTrue(
            self._wait_for_log(corrupted_proc, corrupted_log, "Playback is waiting for a sample request", RECORD_TIMEOUT_S),
            msg=f"Replay of a corrupted selected scene does not wait for a sample request:\n{self._read(corrupted_log)}",
        )
        self.assertTrue(client.wait_for_service(timeout_sec=LOG_FLUSH_TIMEOUT_S))
        future = client.call_async(RequestSamples.Request(mode=RequestSamples.Request.MODE_ALL_SAMPLES))
        self._spin_until(future.done, RECORD_TIMEOUT_S)
        self.assertTrue(future.done(), msg=f"Replay of a corrupted selected scene was not answered:\n{self._read(corrupted_log)}")
        response = future.result()
        self.assertFalse(response.success, msg="A request for all samples succeeded although a selected scene is corrupted")
        self.assertIn("IncompleteReplayError", response.message)
        self._terminate_launch(corrupted_proc)


# nuscenes is fully local and fast to generate with image/point-cloud decoding disabled, which
# makes it the reference for the record/replay round-trip (the mechanism is dataset-agnostic).
NUSCENES_ROUNDTRIP_CONFIG = """\
/**/*:
  ros__parameters:
    dataset: nuscenes
    dataset_split: mini_val
    include_topics: ["ego_data", "object_list/lidar_01", "object_list/camera_01", "tf", "tf_static"]
    publish_lanelet2_map: true
"""


class TestNuscenesRosbagRoundtrip(RosbagRoundtripTestBase):
    """Record-then-replay round-trip test for the nuscenes dataset."""

    __test__ = True
    DATASET = "nuscenes"
    ROUNDTRIP_CONFIG = NUSCENES_ROUNDTRIP_CONFIG
    ROUNDTRIP_EXPECTS_MAP = True
    ROUNDTRIP_TOPICS = {
        "/clock": Clock,
        "/tf": TFMessage,
        "/tf_static": TFMessage,
        "/ego_data": EgoData,
        "/object_list/lidar_01": ObjectList,
        "/object_list/lidar_01/meta_info": ObjectListMetaInfo,
        "/object_list/camera_01": ObjectList,
        "/object_list/camera_01/meta_info": ObjectListMetaInfo,
    }


# a dataset generated from a synthetic recording, which the test writes itself, so that the
# round-trip of datasets generated from custom rosbags is tested without a mounted dataset
CUSTOM_ROSBAGS_ROUNDTRIP_CONFIG = """\
/**/*:
  ros__parameters:
    dataset: custom_rosbags
    dataset_split: test_drive
    sample_trigger: period
    sample_period_seconds: 0.1
    custom_rosbags_rosbag_duration_seconds: 1.0
    custom_rosbags_topic_remappings: ["/localization/ego_data:=ego_data"]
"""


# topic of the images of the synthetic recording, which are recorded compressed as JPEG by image_transport
CAMERA_TOPIC = "/sensors/camera/image"

# topic of the point clouds of the synthetic recording, which are recorded compressed by Cloudini at 20 Hz, so
# that a sample holds two of them, which are large enough for a publisher queueing only one to drop one
LIDAR_TOPIC = "/sensors/lidar_top/points"


class TestCustomRosbagsRosbagRoundtrip(RosbagRoundtripTestBase):
    """Record-then-replay round-trip test for a dataset generated from a custom rosbag."""

    __test__ = True
    DATASET = "custom_rosbags"
    ROUNDTRIP_CONFIG = CUSTOM_ROSBAGS_ROUNDTRIP_CONFIG
    # recorded topics of any message type are published with their recorded names, unless remapped
    ROUNDTRIP_TOPICS = {
        "/clock": Clock,
        "/tf": TFMessage,
        "/tf_static": TFMessage,
        "/robot_description": String,
        "/ego_data": EgoData,
        "/sensors/imu": Imu,
        "/sensors/lidar": PointCloud2,
        # images and point clouds are stored compressed as recorded, and are also published decompressed
        f"{CAMERA_TOPIC}/compressed": CompressedImage,
        CAMERA_TOPIC: Image,
        f"{LIDAR_TOPIC}/cloudini": CompressedPointCloud2,
        LIDAR_TOPIC: PointCloud2,
    }
    ROUNDTRIP_CAPTURED_TOPICS = (CAMERA_TOPIC, LIDAR_TOPIC)
    # a sample holds 20 IMU messages, more than a publisher queues
    ROUNDTRIP_COUNTED_TOPICS = {
        "/sensors/imu": Imu,
        f"{CAMERA_TOPIC}/compressed": CompressedImage,
        CAMERA_TOPIC: Image,
        f"{LIDAR_TOPIC}/cloudini": CompressedPointCloud2,
        LIDAR_TOPIC: PointCloud2,
    }

    def setUp(self):
        """Provide a datasets directory holding a synthetic recording instead of a mounted dataset."""
        datasets_path = tempfile.mkdtemp(prefix="custom_rosbags_datasets_")
        self.addCleanup(shutil.rmtree, datasets_path, ignore_errors=True)
        messages = recorded_messages()
        for receive_ns in range(START_NS, START_NS + DURATION_NS + 1, 100_000_000):
            compressed = compress_image(image(receive_ns), receive_ns, ".jpg")
            if receive_ns == START_NS:
                # an image that cannot be decompressed, which must not stop the others from being published decompressed
                compressed.data = b"corrupt"
            messages.append((f"{CAMERA_TOPIC}/compressed", compressed, receive_ns))
        for receive_ns in range(START_NS, START_NS + DURATION_NS + 1, 50_000_000):
            cloud = point_cloud(receive_ns, frame_id="lidar_top", num_points=131_072)
            messages.append((f"{LIDAR_TOPIC}/cloudini", compress_point_cloud(cloud, "cloudini"), receive_ns))
        write_recording(
            os.path.join(datasets_path, self.DATASET, "test_drive", "recording"),
            messages=sorted(messages, key=lambda message: message[2]),
            topics={
                **TOPICS,
                f"{CAMERA_TOPIC}/compressed": ("sensor_msgs/msg/CompressedImage", False),
                f"{LIDAR_TOPIC}/cloudini": ("point_cloud_interfaces/msg/CompressedPointCloud2", False),
            },
        )
        with mock.patch.dict(os.environ, {"DATASETS_PATH": datasets_path}):
            super().setUp()

    def _expected_message_count(self, topic, stored_counts):
        """Decompressed images and point clouds are published for every stored one, except for the corrupt image."""
        if topic == CAMERA_TOPIC:
            return stored_counts[f"{CAMERA_TOPIC}/compressed"] - 1
        if topic == LIDAR_TOPIC:
            return stored_counts[f"{LIDAR_TOPIC}/cloudini"]
        return super()._expected_message_count(topic, stored_counts)

    def _expected_listed_counts(self, stored_counts):
        """Samples are built at 10 Hz from the stored messages, and also list the messages published decompressed."""
        num_samples = DURATION_NS // 100_000_000 + 1
        return {
            **super()._expected_listed_counts(stored_counts),
            "/clock": num_samples,
            # every sample holds the static transforms, which are received after the first one
            "/tf_static": num_samples - 1,
            CAMERA_TOPIC: self._expected_message_count(CAMERA_TOPIC, stored_counts),
            LIDAR_TOPIC: self._expected_message_count(LIDAR_TOPIC, stored_counts),
        }

    def _expected_first_clock(self, bag_path):
        """The rosbags store no ``/clock`` message, as the first sample is only built on replay at the first received message."""
        self.assertIsNone(self._first_clock_in_bag(bag_path), msg="A recording provides no samples to store")
        return divmod(START_NS, 1_000_000_000)

    def _publish_all_samples(self, sample_info_topic=SAMPLE_INFO_TOPIC, param_overrides=None, **launch_arguments):
        """Run the node until it has published all samples, returning their sample infos and the output of the node."""
        subscriptions = [
            self.node.create_subscription(message_type, topic, lambda _: None, REPLAY_QOS)
            for topic, message_type in self.ROUNDTRIP_TOPICS.items()
        ]
        sample_infos = self._collect_sample_infos(sample_info_topic)
        log_path = self._temp_log()
        proc = self._launch(
            log_path=log_path, config=self._write_temp_config(), param_overrides=param_overrides, **launch_arguments
        )
        finished = self._spin_until(lambda: "Finished publishing all samples" in self._read(log_path), RECORD_TIMEOUT_S)
        self.assertTrue(finished, msg=f"Node did not finish in time:\n{self._read(log_path)}")
        # the callbacks of the messages received last may not have been called yet
        self._spin_until(lambda: False, 1.0)
        self._terminate_launch(proc)
        for subscription in subscriptions:
            self.node.destroy_subscription(subscription)
        # a copy, as the sample infos of later runs are received as well
        return list(sample_infos), self._read(log_path)

    def test_replays_other_samples_from_the_same_rosbags(self):
        """The samples are configured when replaying the rosbags, without generating them again."""
        self.addCleanup(self._remove_recorded_bags)
        generate = {"write_rosbag": "true", "overwrite_rosbag": "true"}
        replay = {"write_rosbag": "false", "overwrite_rosbag": "false"}

        # the run generating the rosbags publishes the same samples as the one replaying them
        generated_infos, generate_output = self._publish_all_samples(**generate)
        self.assertNotIn("replaying instead of generating", generate_output)
        # parameters the trigger 'period' does not require are not warned about
        self.assertNotIn("Missing parameter 'sample_", generate_output)
        replayed_infos, replay_output = self._publish_all_samples(**replay)
        self.assertIn("replaying instead of generating", replay_output)
        self.assertEqual(len(generated_infos), DURATION_NS // 100_000_000 + 1)
        self.assertEqual(replayed_infos, generated_infos)

        # one sample per lidar scan, holding the latest ego data only
        sampling = {
            "sample_trigger": "reference_topic",
            "sample_reference_topic": "/sensors/lidar",
            "sample_topic_policies": "/ego_data: {mode: latest}\n/ego_dta: {mode: latest}",
        }
        # the sample info is published next to the sample request service, also if that is remapped
        lidar_infos, lidar_output = self._publish_all_samples(
            sample_info_topic="/benchmark/sample_info",
            param_overrides=sampling,
            request_samples="/benchmark/request_samples",
            **replay,
        )
        self.assertIn("replaying instead of generating", lidar_output)
        self.assertNotIn("were generated with other parameters", lidar_output)
        self.assertIn("The policy of topic '/ego_dta' in 'sample_topic_policies' matches no published topic", lidar_output)
        self.assertEqual(len(lidar_infos), DURATION_NS // 100_000_000)
        for info in lidar_infos:
            self.assertEqual(info.topics.count("/sensors/lidar"), 1)
            self.assertEqual(info.topics.count("/ego_data"), 1)
            lidar_stamp_ns = stamp_ns(info.headers[info.topics.index("/sensors/lidar")].stamp)
            ego_stamp_ns = stamp_ns(info.headers[info.topics.index("/ego_data")].stamp)
            self.assertEqual(stamp_ns(info.header.stamp), lidar_stamp_ns)
            self.assertLess(lidar_stamp_ns - ego_stamp_ns, 20_000_000)

    def _assert_replayed(self, bag_path, first_messages):
        """The rosbags store the recorded images and point clouds compressed, which are replayed decompressed as well."""
        stored_types = {
            topic.topic_metadata.name: topic.topic_metadata.type
            for topic in rosbag2_py.MetadataIo().read_metadata(bag_path).topics_with_message_count
        }
        self.assertEqual(stored_types.get(f"{CAMERA_TOPIC}/compressed"), "sensor_msgs/msg/CompressedImage")
        self.assertEqual(stored_types.get(f"{LIDAR_TOPIC}/cloudini"), "point_cloud_interfaces/msg/CompressedPointCloud2")
        self.assertNotIn(CAMERA_TOPIC, stored_types, msg="Decompressed images must not be stored in the rosbags")
        self.assertNotIn(LIDAR_TOPIC, stored_types, msg="Decompressed point clouds must not be stored in the rosbags")
        cloud = first_messages.get(LIDAR_TOPIC)
        self.assertIsNotNone(cloud, msg="No decompressed point cloud received during replay")
        self.assertEqual((cloud.width, cloud.header.frame_id), (131_072, "lidar_top"))
        decompressed = first_messages.get(CAMERA_TOPIC)
        self.assertIsNotNone(decompressed, msg="No decompressed image received during replay")
        self.assertEqual(
            (decompressed.encoding, decompressed.width, decompressed.height, decompressed.header.frame_id),
            ("rgb8", 64, 48, "camera"),
        )
        self.assertGreater(stamp_ns(decompressed.header.stamp), START_NS, msg="The corrupt image must not be published")
