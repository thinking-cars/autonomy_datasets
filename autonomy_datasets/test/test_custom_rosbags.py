# Copyright Thinking Cars GmbH
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the dataset generated from custom rosbags, e.g. recorded with a vehicle or in simulation.

The recorded topics are converted with their names and message types into samples of a fixed
period, which are split into scenes and stored as rosbags like the samples of any other dataset,
so that replaying the stored rosbags publishes the same samples.
"""

import os
import shutil
import tempfile
import unittest
from collections import Counter

import numpy as np
from autonomy_datasets.autonomy_datasets import message_type_of_topic
from autonomy_datasets.datasets.custom_rosbags.custom_rosbags import (
    CustomRosbagsAdapter,
    find_input_rosbags,
    parse_topic_remappings,
)
from autonomy_datasets.datasets.custom_rosbags.point_cloud_decompression import (
    COMPRESSED_POINT_CLOUD_TYPE,
    point_cloud_decompressor,
    POINT_CLOUD_TYPE,
    split_transport_topic,
)
from autonomy_datasets.datasets.dataset import add_sample_message, sample_messages
from autonomy_datasets.datasets.rosbag.rosbag import create_rosbag_writer, RosbagReplayAdapter
from autonomy_datasets.datasets.topic_filter import TopicFilter
from autonomy_datasets.datasets.utils import message_class
from custom_rosbag_recordings import (
    CLOCK_OFFSET_NS,
    CLOCK_START_NS,
    compress_point_cloud,
    DURATION_NS,
    point_cloud,
    recorded_messages,
    stamp,
    stamp_ns,
    START_NS,
    STATIC_CHILD_FRAMES,
    write_recording,
    write_recording_file,
)
from point_cloud_interfaces.msg import CompressedPointCloud2
from rclpy.serialization import serialize_message
from std_msgs.msg import Header

SAMPLE_PERIOD_NS = 100_000_000
SCENE_DURATION_NS = 1_000_000_000

# recording of the tests below the dataset directory
SPLIT = "test_drive"
RECORDING = "recording"

# remaps the recorded ego data to the topic of the datasets' naming scheme
REMAPPINGS = ["/localization/ego_data:=ego_data"]

# topics converted from the recording, with their message types
CONVERTED_TOPIC_TYPES = {
    "/tf_static": "tf2_msgs/msg/TFMessage",
    "/robot_description": "std_msgs/msg/String",
    "/tf": "tf2_msgs/msg/TFMessage",
    "ego_data": "perception_msgs/msg/EgoData",
    "/sensors/imu": "sensor_msgs/msg/Imu",
    "/sensors/lidar": "sensor_msgs/msg/PointCloud2",
}

# topics stamped with the receive time of their messages, by the published topic
STAMPED_TOPICS = {
    "/tf": lambda message: message.transforms[0].header.stamp,
    "ego_data": lambda message: message.header.stamp,
    "/sensors/imu": lambda message: message.header.stamp,
    "/sensors/lidar": lambda message: message.header.stamp,
}


# point clouds recorded compressed by point_cloud_transport, by the transport that compressed them
COMPRESSED_POINT_CLOUDS = {"/sensors/lidar_top/points": "cloudini", "/sensors/radar_front/points": "zstd"}

# recorded point clouds compressed by a transport whose plugin is not installed
UNKNOWN_TRANSPORT_TOPIC = "/sensors/camera/points/unknown"

# period of the recorded point clouds
POINT_CLOUD_PERIOD_NS = 100_000_000

# largest deviation of the decompressed point coordinates by transport; cloudini quantizes them with a resolution of 1 mm
TRANSPORT_TOLERANCES = {"cloudini": 0.001, "zstd": 0.0}

# message types of custom rosbags whose packages are dependencies of the node
SUPPORTED_MESSAGE_TYPES = (
    "ackermann_msgs/msg/AckermannDriveStamped",
    "etsi_its_cam_msgs/msg/CAM",
    "etsi_its_cpm_ts_msgs/msg/CollectivePerceptionMessage",
    "point_cloud_interfaces/msg/CompressedPointCloud2",
    "route_planning_msgs/msg/Route",
    "trajectory_planning_msgs/msg/Trajectory",
    "vision_msgs/msg/Detection2DArray",
)


def clock_ns(sample) -> int:
    """Returns the timestamp of a sample in nanoseconds."""
    return stamp_ns(sample["/clock"].clock)


class CustomRosbagsTestBase(unittest.TestCase):
    """Creates a dataset directory holding a recording."""

    def setUp(self):
        """Create a dataset directory holding a recording of the split of the tests."""
        self.dataset_dir = tempfile.mkdtemp(prefix="custom_rosbags_")
        self.addCleanup(shutil.rmtree, self.dataset_dir)
        self.recording_path = os.path.join(self.dataset_dir, SPLIT, RECORDING)

    def _adapter(self, data_publishers=None, **kwargs) -> CustomRosbagsAdapter:
        """Returns an adapter converting the recordings of the split of the tests."""
        arguments = {
            "split": SPLIT,
            "sample_period_seconds": SAMPLE_PERIOD_NS / 1e9,
            "rosbag_duration_seconds": SCENE_DURATION_NS / 1e9,
            "topic_remappings": REMAPPINGS,
        }
        arguments.update(kwargs)
        # the node registers its own topics before the adapter
        data_publishers = {"/clock": None, "/tf_static": None, "/tf": None} if data_publishers is None else data_publishers
        return CustomRosbagsAdapter(data_publishers, self.dataset_dir, **arguments)

    @staticmethod
    def _samples(adapter: CustomRosbagsAdapter) -> list:
        """Returns all samples generated by an adapter."""
        return [sample for _, sample in adapter.generate_samples()]


class TestInputRosbags(unittest.TestCase):
    """The rosbags to convert are found in the dataset directory, except for the converted rosbags."""

    def setUp(self):
        """Create a dataset directory holding rosbag directories, a storage file and converted rosbags."""
        self.dataset_dir = tempfile.mkdtemp(prefix="custom_rosbags_")
        self.addCleanup(shutil.rmtree, self.dataset_dir)
        for rosbag_dir in ("drive_a/recording", "drive_b/nested/recording", "bags/1.0.0/custom_rosbags_all_00001_x", "single"):
            os.makedirs(os.path.join(self.dataset_dir, rosbag_dir))
            open(os.path.join(self.dataset_dir, rosbag_dir, "metadata.yaml"), "w").close()
            open(os.path.join(self.dataset_dir, rosbag_dir, "recording_0.mcap"), "w").close()
        open(os.path.join(self.dataset_dir, "drive_a", "interrupted.mcap"), "w").close()
        open(os.path.join(self.dataset_dir, "drive_a", "notes.txt"), "w").close()

    def _found(self, split):
        """Returns the found rosbags of a split by their paths relative to the dataset directory."""
        return [(os.path.relpath(path, self.dataset_dir), name) for path, name in find_input_rosbags(self.dataset_dir, split)]

    def test_finds_all_rosbags(self):
        """Rosbag directories and storage files are found below the dataset directory, except for the converted rosbags."""
        self.assertEqual(
            self._found("all"),
            [
                ("drive_a/interrupted.mcap", "drive_a_interrupted"),
                ("drive_a/recording", "drive_a_recording"),
                ("drive_b/nested/recording", "drive_b_nested_recording"),
                ("single", "single"),
            ],
        )

    def test_finds_rosbags_of_split(self):
        """A split selects the rosbags of a subdirectory, which are named relative to it."""
        self.assertEqual(
            self._found("drive_a"), [("drive_a/interrupted.mcap", "interrupted"), ("drive_a/recording", "recording")]
        )
        # a split may be a rosbag itself
        self.assertEqual(self._found("single"), [("single", "single")])

    def test_rejects_invalid_splits(self):
        """A split names a subdirectory of the dataset directory other than the one of the converted rosbags."""
        for split in ("", "..", "drive_a/recording", "bags"):
            with self.subTest(split=split):
                with self.assertRaises(ValueError):
                    find_input_rosbags(self.dataset_dir, split)
        with self.assertRaises(FileNotFoundError):
            find_input_rosbags(self.dataset_dir, "missing")


class TestTopicRemappings(unittest.TestCase):
    """Recorded topics are remapped by rules of the form '<recorded>:=<published>'."""

    def test_parses_remappings(self):
        """Recorded topics are absolute, published topics may be relative, and empty rules are ignored."""
        self.assertEqual(
            parse_topic_remappings(["/localization/ego_data:=ego_data", " sensors/imu := /imu ", ""]),
            {"/localization/ego_data": "ego_data", "/sensors/imu": "/imu"},
        )

    def test_rejects_invalid_remappings(self):
        """Malformed rules, rules remapping a topic twice and rules remapping to '/clock' are rejected."""
        for remappings in (["/a"], ["/a:="], [":=b"], ["/a:=b", "a:=c"], ["/a:=/clock"]):
            with self.subTest(remappings=remappings):
                with self.assertRaises(ValueError):
                    parse_topic_remappings(remappings)


class TestTopicTypes(unittest.TestCase):
    """The node derives the message type of a topic from its name, unless its adapter declares the type."""

    def test_message_type_of_topic(self):
        """Topics of the datasets' naming scheme have a message type derived from their name."""
        self.assertEqual(message_type_of_topic("camera_01/image_raw"), "sensor_msgs/msg/Image")
        self.assertEqual(message_type_of_topic("object_list/lidar_01/meta_info"), "autonomy_datasets_msgs/msg/ObjectListMetaInfo")
        with self.assertRaises(ValueError):
            message_type_of_topic("/sensors/imu")

    def test_sample_messages(self):
        """A sample holds several messages of a topic in a list, in the order they were added."""
        sample = {}
        add_sample_message(sample, "/imu", "first")
        self.assertEqual(sample, {"/imu": "first"})
        add_sample_message(sample, "/imu", "second")
        add_sample_message(sample, "/imu", "third")
        self.assertEqual(sample_messages(sample, "/imu"), ["first", "second", "third"])
        self.assertEqual(sample_messages(sample, "/tf"), [])


class TestCustomRosbagsAdapter(CustomRosbagsTestBase):
    """The recorded topics are converted into samples of a fixed period, split into scenes."""

    def setUp(self):
        """Write a recording of the split of the tests."""
        super().setUp()
        write_recording(self.recording_path)

    def test_registers_converted_topics(self):
        """Recorded topics are registered with their message types, except for unsupported and node topics."""
        data_publishers = {"/clock": None, "/tf_static": None, "/tf": None}
        adapter = self._adapter(data_publishers)
        self.assertEqual(set(data_publishers), {"/clock", *CONVERTED_TOPIC_TYPES})
        self.assertEqual(adapter.topic_types, CONVERTED_TOPIC_TYPES)
        (rosbag,) = adapter.input_rosbags
        self.assertEqual(rosbag.name, RECORDING)
        self.assertEqual(rosbag.latched_topics, {"/tf_static", "/robot_description"})
        self.assertEqual(rosbag.output_topics["/localization/ego_data"], "ego_data")

    def test_groups_messages_into_samples(self):
        """A sample holds all messages received within its period and is timestamped at the end of the period."""
        samples = self._samples(self._adapter())
        self.assertEqual(len(samples), DURATION_NS // SAMPLE_PERIOD_NS + 1)
        sample_clocks = list(range(START_NS, START_NS + DURATION_NS + 1, SAMPLE_PERIOD_NS))
        self.assertEqual([clock_ns(sample) for sample in samples], sample_clocks)
        for sample in samples:
            for topic, stamp_of in STAMPED_TOPICS.items():
                for message in sample_messages(sample, topic):
                    self.assertLessEqual(stamp_ns(stamp_of(message)), clock_ns(sample))
                    self.assertGreater(stamp_ns(stamp_of(message)), clock_ns(sample) - SAMPLE_PERIOD_NS)

        # no message of the converted topics is lost, even of topics recorded faster than the samples
        recorded_counts = Counter(topic for topic, _, _ in recorded_messages())
        published_counts = Counter()
        for sample in samples:
            for topic in STAMPED_TOPICS:
                published_counts[topic] += len(sample_messages(sample, topic))
        self.assertEqual(published_counts["/sensors/imu"], recorded_counts["/sensors/imu"])
        self.assertEqual(published_counts["ego_data"], recorded_counts["/localization/ego_data"])
        self.assertEqual(published_counts["/tf"], recorded_counts["/tf"])
        self.assertEqual(len(sample_messages(samples[1], "/sensors/imu")), SAMPLE_PERIOD_NS // 5_000_000)
        self.assertTrue(all("/rosout" not in sample and "/custom/status" not in sample for sample in samples))

    def test_merges_static_transforms_into_every_sample(self):
        """The static transforms recorded so far are merged into a single '/tf_static' message of every sample."""
        samples = self._samples(self._adapter())
        # the static transforms are received after the first sample
        self.assertNotIn("/tf_static", samples[0])
        for sample in samples[1:]:
            child_frames = {transform.child_frame_id for transform in sample["/tf_static"].transforms}
            self.assertEqual(child_frames, set(STATIC_CHILD_FRAMES))

    def test_splits_rosbag_into_scenes(self):
        """Each rosbag is split into scenes of a fixed duration, which repeat the latched topics at their start."""
        samples = self._samples(self._adapter())
        scene_ids = [sample["scene_id"] for sample in samples]
        self.assertEqual(
            scene_ids, [f"{RECORDING}-00001"] * 10 + [f"{RECORDING}-00002"] * 10 + [f"{RECORDING}-00003"] * 6, msg=scene_ids
        )
        # received in the second sample, and repeated in the first sample of every later scene
        with_robot_description = [index for index, sample in enumerate(samples) if "/robot_description" in sample]
        self.assertEqual(with_robot_description, [1, 10, 20])

    def test_converts_rosbag_into_single_scene(self):
        """Without a scene duration, each rosbag is converted into a single scene."""
        samples = self._samples(self._adapter(rosbag_duration_seconds=0.0))
        self.assertEqual({sample["scene_id"] for sample in samples}, {f"{RECORDING}-00001"})

    def test_skips_stored_scenes(self):
        """The scenes whose rosbags are stored are skipped, while the latched topics are kept for the later scenes."""
        samples = self._samples(self._adapter(stored_scene_ids={f"{RECORDING}-00001", f"{RECORDING}-00002"}))
        self.assertEqual({sample["scene_id"] for sample in samples}, {f"{RECORDING}-00003"})
        self.assertEqual(clock_ns(samples[0]), START_NS + 2 * SCENE_DURATION_NS)
        self.assertIn("/robot_description", samples[0])
        self.assertEqual(len(samples[0]["/tf_static"].transforms), len(STATIC_CHILD_FRAMES))

    def test_applies_topic_filter(self):
        """The topic filter selects the published topics by the names they are published on."""
        data_publishers = {"/clock": None}
        self._adapter(data_publishers, topic_filter=TopicFilter(exclude=["sensors", "localization"]))
        self.assertEqual(set(data_publishers), {"/clock", "/tf_static", "/robot_description", "/tf", "ego_data"})

    def test_skips_topics_of_conflicting_types(self):
        """A recorded topic remapped to a topic of another message type is not converted."""
        adapter = self._adapter(topic_remappings=["/sensors/imu:=/tf"])
        self.assertEqual(adapter.topic_types["/tf"], "tf2_msgs/msg/TFMessage")
        self.assertNotIn("/sensors/imu", adapter.input_rosbags[0].output_topics)

    def test_rejects_invalid_parameters(self):
        """The sample period must be positive and the scene duration must not be negative."""
        with self.assertRaises(ValueError):
            self._adapter(sample_period_seconds=0.0)
        with self.assertRaises(ValueError):
            self._adapter(rosbag_duration_seconds=-1.0)
        with self.assertRaises(ValueError):
            self._adapter(topic_filter=TopicFilter(include=["camera_*"]))


class TestRecordedClock(CustomRosbagsTestBase):
    """Samples of a rosbag recording the '/clock' topic, e.g. in simulation, are timed by the recorded clock."""

    def setUp(self):
        """Write a recording of a simulation, whose receive times differ from its simulation times."""
        super().setUp()
        write_recording(self.recording_path, messages=recorded_messages(with_clock=True))

    def test_times_samples_by_recorded_clock(self):
        """Samples are timed by the recorded clock, skipping the messages recorded before its first message."""
        adapter = self._adapter()
        # the recorded clock is not published, as the node publishes the clock of the samples
        self.assertNotIn("/clock", adapter.topic_types)
        samples = self._samples(adapter)
        clocks = [clock_ns(sample) for sample in samples]
        self.assertEqual(clocks, sorted(set(clocks)))
        self.assertTrue(all(clock % SAMPLE_PERIOD_NS == 0 for clock in clocks))
        self.assertGreaterEqual(clocks[0], CLOCK_START_NS)
        self.assertLessEqual(clocks[-1], CLOCK_START_NS + DURATION_NS)
        for sample in samples:
            for message in sample_messages(sample, "/sensors/imu"):
                self.assertGreaterEqual(stamp_ns(message.header.stamp), START_NS + CLOCK_OFFSET_NS)
        # the latched topics recorded before the first clock message are published in the first sample
        self.assertIn("/robot_description", samples[0])
        self.assertEqual(len(samples[0]["/tf_static"].transforms), len(STATIC_CHILD_FRAMES))

    def test_times_samples_by_receive_time(self):
        """Without using the recorded clock, samples are timed by the receive times of the messages."""
        samples = self._samples(self._adapter(use_recorded_clock=False))
        self.assertEqual(clock_ns(samples[0]), START_NS)


class TestIncompleteRecordings(CustomRosbagsTestBase):
    """Recordings that were interrupted or copied incompletely are converted as far as they can be read."""

    def test_converts_storage_file_without_metadata(self):
        """A storage file without metadata file, e.g. of an interrupted recording, is converted on its own."""
        write_recording_file(os.path.join(self.dataset_dir, SPLIT, f"{RECORDING}.mcap"))
        samples = self._samples(self._adapter())
        self.assertEqual(len(samples), DURATION_NS // SAMPLE_PERIOD_NS + 1)
        self.assertEqual(samples[0]["scene_id"], f"{RECORDING}-00001")

    def test_converts_truncated_rosbag(self):
        """A truncated rosbag is converted up to where it ends."""
        # every message is stored in a chunk of its own, so that the messages before the end can be read
        storage_config = os.path.join(self.dataset_dir, "mcap_storage_config.yaml")
        with open(storage_config, "w") as config_file:
            config_file.write("chunkSize: 1\n")
        write_recording(self.recording_path, storage_config_uri=storage_config)
        (storage_file,) = [name for name in os.listdir(self.recording_path) if name.endswith(".mcap")]
        storage_path = os.path.join(self.recording_path, storage_file)
        os.truncate(storage_path, os.path.getsize(storage_path) // 2)

        samples = self._samples(self._adapter())
        self.assertGreater(len(samples), 0)
        self.assertLess(len(samples), DURATION_NS // SAMPLE_PERIOD_NS + 1)


class TestSupportedMessageTypes(unittest.TestCase):
    """The message types of custom rosbags whose packages are dependencies of the node are installed."""

    def test_message_types_are_installed(self):
        """The message types are installed, and the point clouds compressed by cloudini can be decompressed."""
        for message_type in SUPPORTED_MESSAGE_TYPES:
            with self.subTest(message_type=message_type):
                self.assertIsNotNone(message_class(message_type))
        self.assertLessEqual({"cloudini", "draco", "zlib", "zstd"}, point_cloud_decompressor().transports)

    def test_splits_transport_topic(self):
        """A topic of compressed point clouds is named after the topic of the point clouds and the transport."""
        self.assertEqual(split_transport_topic("/lidar/points/cloudini"), ("/lidar/points", "cloudini"))


class TestCompressedPointClouds(CustomRosbagsTestBase):
    """Point clouds recorded compressed by point_cloud_transport are converted decompressed on the topic of the point clouds."""

    @staticmethod
    def _recording():
        """Returns the topics and messages of a recording of compressed point clouds, see :func:`write_recording`."""
        topics = {
            f"{topic}/{transport}": (COMPRESSED_POINT_CLOUD_TYPE, False) for topic, transport in COMPRESSED_POINT_CLOUDS.items()
        }
        topics[UNKNOWN_TRANSPORT_TOPIC] = (COMPRESSED_POINT_CLOUD_TYPE, False)
        messages = []
        for receive_ns in range(START_NS, START_NS + DURATION_NS + 1, POINT_CLOUD_PERIOD_NS):
            for topic, transport in COMPRESSED_POINT_CLOUDS.items():
                messages.append((f"{topic}/{transport}", compress_point_cloud(point_cloud(receive_ns), transport), receive_ns))
            messages.append((UNKNOWN_TRANSPORT_TOPIC, CompressedPointCloud2(format="unknown"), receive_ns))
        return topics, messages

    def _write_recording(self, topics=None, messages=None):
        """Writes a recording of compressed point clouds, or of the given topics and messages."""
        recorded_topics, recorded_messages = self._recording()
        write_recording(
            self.recording_path,
            messages=recorded_messages if messages is None else messages,
            topics=recorded_topics if topics is None else topics,
        )

    @staticmethod
    def _point_clouds(samples, topic) -> list:
        """Returns the point clouds of a topic of all samples."""
        return [cloud for sample in samples for cloud in sample_messages(sample, topic)]

    def test_registers_decompressed_topics(self):
        """Compressed point clouds are published as point clouds on the topic named without their transport."""
        self._write_recording()
        adapter = self._adapter()
        self.assertEqual(adapter.topic_types, {topic: POINT_CLOUD_TYPE for topic in COMPRESSED_POINT_CLOUDS})
        (rosbag,) = adapter.input_rosbags
        self.assertEqual(
            rosbag.point_cloud_transports,
            {f"{topic}/{transport}": transport for topic, transport in COMPRESSED_POINT_CLOUDS.items()},
        )
        # the topic filter selects the published topics by their names without the transport
        adapter = self._adapter(topic_filter=TopicFilter(exclude=["*/cloudini", "*/zstd"]))
        self.assertEqual(set(adapter.topic_types), set(COMPRESSED_POINT_CLOUDS))

    def test_decompresses_point_clouds(self):
        """Each recorded point cloud is published decompressed, with its header, fields and points."""
        self._write_recording()
        samples = self._samples(self._adapter())
        recorded_count = DURATION_NS // POINT_CLOUD_PERIOD_NS + 1
        for topic, transport in COMPRESSED_POINT_CLOUDS.items():
            with self.subTest(transport=transport):
                clouds = self._point_clouds(samples, topic)
                self.assertEqual(len(clouds), recorded_count)
                for cloud in clouds:
                    original = point_cloud(stamp_ns(cloud.header.stamp))
                    self.assertEqual(cloud.header, original.header)
                    self.assertEqual(cloud.fields, original.fields)
                    self.assertEqual(
                        (cloud.height, cloud.width, cloud.point_step, cloud.row_step, cloud.is_bigendian),
                        (original.height, original.width, original.point_step, original.row_step, original.is_bigendian),
                    )
                    np.testing.assert_allclose(
                        np.frombuffer(cloud.data, dtype=np.float32),
                        np.frombuffer(original.data, dtype=np.float32),
                        rtol=0,
                        atol=TRANSPORT_TOLERANCES[transport],
                    )
                self.assertFalse(any(f"{topic}/{transport}" in sample for sample in samples))
        self.assertFalse(any(UNKNOWN_TRANSPORT_TOPIC in sample or "/sensors/camera/points" in sample for sample in samples))

    def test_skips_corrupt_point_clouds(self):
        """A point cloud that cannot be decompressed is skipped, while the others are converted."""
        topics, messages = self._recording()
        lidar_topic = "/sensors/lidar_top/points/cloudini"
        corrupt_index = next(index for index, (topic, _, _) in enumerate(messages) if topic == lidar_topic)
        _, _, receive_ns = messages[corrupt_index]
        corrupt = CompressedPointCloud2(header=Header(stamp=stamp(receive_ns)), compressed_data=b"corrupt")
        messages[corrupt_index] = (lidar_topic, corrupt, receive_ns)
        self._write_recording(topics, messages)

        samples = self._samples(self._adapter())
        clouds = self._point_clouds(samples, "/sensors/lidar_top/points")
        self.assertEqual(len(clouds), DURATION_NS // POINT_CLOUD_PERIOD_NS)
        self.assertNotIn(receive_ns, [stamp_ns(cloud.header.stamp) for cloud in clouds])

    def test_prefers_uncompressed_point_clouds(self):
        """Point clouds also recorded uncompressed are converted once, unless their compressed topic is remapped."""
        topics, messages = self._recording()
        lidar_topic = "/sensors/lidar_top/points"
        topics[lidar_topic] = (POINT_CLOUD_TYPE, False)
        for receive_ns in range(START_NS, START_NS + DURATION_NS + 1, POINT_CLOUD_PERIOD_NS):
            messages.append((lidar_topic, point_cloud(receive_ns, frame_id="uncompressed"), receive_ns))
        self._write_recording(topics, sorted(messages, key=lambda message: message[2]))

        adapter = self._adapter()
        self.assertNotIn(f"{lidar_topic}/cloudini", adapter.input_rosbags[0].output_topics)
        clouds = self._point_clouds(self._samples(adapter), lidar_topic)
        self.assertEqual({cloud.header.frame_id for cloud in clouds}, {"uncompressed"})
        self.assertEqual(len(clouds), DURATION_NS // POINT_CLOUD_PERIOD_NS + 1)

        adapter = self._adapter(topic_remappings=[f"{lidar_topic}/cloudini:=lidar_top/decompressed"])
        self.assertEqual(adapter.topic_types["lidar_top/decompressed"], POINT_CLOUD_TYPE)
        self.assertEqual(adapter.topic_types[lidar_topic], POINT_CLOUD_TYPE)


class TestConvertedRosbagReplay(CustomRosbagsTestBase):
    """Replaying the rosbags of the converted scenes publishes the samples they were generated from."""

    def setUp(self):
        """Write a recording of the split of the tests."""
        super().setUp()
        write_recording(self.recording_path)

    def _write_scene_rosbags(self, samples, data_publishers, topic_types) -> list:
        """Writes the samples into a rosbag per scene, as the node does, and returns their paths."""
        rosbag_topics = {topic: topic_types.get(topic) or message_type_of_topic(topic) for topic in data_publishers}
        rosbag_paths = []
        writer = None
        scene_id = None
        for sample in samples:
            if sample["scene_id"] != scene_id:
                if writer is not None:
                    writer.close()
                scene_id = sample["scene_id"]
                rosbag_name = f"custom_rosbags_{SPLIT}_{len(rosbag_paths) + 1:05d}_{scene_id}"
                rosbag_paths.append(os.path.join(self.dataset_dir, "bags", rosbag_name))
                writer = create_rosbag_writer(rosbag_paths[-1], rosbag_topics, "", scene_id=scene_id)
            for topic in data_publishers:
                for message in sample_messages(sample, topic):
                    writer.write(topic, serialize_message(message), clock_ns(sample))
        writer.close()
        return rosbag_paths

    def test_replays_converted_samples(self):
        """The replayed samples hold the same messages, of any message type and several per topic, as the generated ones."""
        data_publishers = {"/clock": None, "/tf_static": None, "/tf": None}
        adapter = self._adapter(data_publishers)
        samples = self._samples(adapter)
        rosbag_paths = self._write_scene_rosbags(samples, data_publishers, adapter.topic_types)
        self.assertEqual(len(rosbag_paths), 3)

        replay_publishers = {"/clock": None}
        replay = RosbagReplayAdapter(rosbag_paths, replay_publishers, restore_map=False, request_stored_topics=True)
        self.assertEqual(set(replay_publishers), set(data_publishers))
        self.assertEqual({topic: replay.topic_types[topic] for topic in CONVERTED_TOPIC_TYPES}, CONVERTED_TOPIC_TYPES)

        replayed = [sample for _, sample in replay.generate_samples()]
        self.assertEqual(len(replayed), len(samples))
        for generated_sample, replayed_sample in zip(samples, replayed):
            self.assertEqual(set(replayed_sample), set(generated_sample))
            self.assertEqual(replayed_sample["scene_id"], generated_sample["scene_id"])
            for topic in data_publishers:
                self.assertEqual(
                    [serialize_message(message) for message in sample_messages(replayed_sample, topic)],
                    [serialize_message(message) for message in sample_messages(generated_sample, topic)],
                    msg=f"replayed messages of '{topic}' differ in sample at {clock_ns(generated_sample)}",
                )


if __name__ == "__main__":
    unittest.main()
