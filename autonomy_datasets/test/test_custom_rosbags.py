# Copyright Thinking Cars GmbH
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the dataset generated from custom rosbags, e.g. recorded with a vehicle or in simulation.

The recorded topics are converted with their names and message types at the times they were received,
split into scenes and stored as rosbags like the scenes of any other dataset. The samples are built
from the converted messages, see also test_sampling.py.
"""

import os
import shutil
import tempfile
import unittest
from collections import Counter

from autonomy_datasets.autonomy_datasets import message_type_of_topic
from autonomy_datasets.datasets.compression import COMPRESSED_IMAGE_TYPE, COMPRESSED_POINT_CLOUD_TYPE
from autonomy_datasets.datasets.custom_rosbags.custom_rosbags import (
    CustomRosbagsAdapter,
    find_input_rosbags,
    parse_topic_remappings,
)
from autonomy_datasets.datasets.dataset import add_sample_message, sample_messages
from autonomy_datasets.datasets.rosbag.rosbag import RosbagReplayAdapter
from autonomy_datasets.datasets.rosbag.sampling import build_samples, Sampling
from autonomy_datasets.datasets.topic_filter import TopicFilter
from autonomy_datasets.datasets.utils import message_class
from custom_rosbag_recordings import (
    CLOCK_OFFSET_NS,
    CLOCK_START_NS,
    compress_image,
    compress_point_cloud,
    DURATION_NS,
    image,
    point_cloud,
    recorded_messages,
    stamp,
    stamp_ns,
    START_NS,
    STATIC_CHILD_FRAMES,
    write_recording,
    write_recording_file,
    write_scene_rosbags,
)
from point_cloud_interfaces.msg import CompressedPointCloud2
from rclpy.serialization import deserialize_message, serialize_message
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import Header

SAMPLE_PERIOD_NS = 100_000_000
SCENE_DURATION_NS = 1_000_000_000

# builds the samples of the tests from the converted messages
SAMPLING = Sampling(trigger="period", period_seconds=SAMPLE_PERIOD_NS / 1e9)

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

# images recorded compressed, by the image format they are compressed as and their number of channels
COMPRESSED_IMAGES = {
    "/sensors/camera_front/image/compressed": (".jpg", 3),
    "/sensors/camera_mono/image/compressed": (".png", 1),
    # compressed by another publisher than image_transport, so that its topic is not named after a transport
    "/sensors/camera_left/jpeg": (".jpg", 3),
}

# recorded depth images compressed by image_transport's 'compressedDepth' transport
DEPTH_IMAGE_TOPIC = "/sensors/camera_depth/image/compressedDepth"

# period of the recorded images
IMAGE_PERIOD_NS = 100_000_000

# message types of custom rosbags whose packages are dependencies of the node
SUPPORTED_MESSAGE_TYPES = (
    "etsi_its_cam_msgs/msg/CAM",
    "etsi_its_cpm_ts_msgs/msg/CollectivePerceptionMessage",
    "point_cloud_interfaces/msg/CompressedPointCloud2",
    "route_planning_msgs/msg/Route",
    "trajectory_planning_msgs/msg/Trajectory",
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
            "rosbag_duration_seconds": SCENE_DURATION_NS / 1e9,
            "topic_remappings": REMAPPINGS,
        }
        arguments.update(kwargs)
        # the node registers its own topics before the adapter
        data_publishers = {"/clock": None, "/tf_static": None, "/tf": None} if data_publishers is None else data_publishers
        return CustomRosbagsAdapter(data_publishers, self.dataset_dir, **arguments)

    @staticmethod
    def _samples(adapter: CustomRosbagsAdapter) -> list:
        """Returns all samples built from the messages converted by an adapter."""
        samples = build_samples(adapter.generate_samples(), adapter.data_publishers, SAMPLING, adapter.latched_topics)
        return [sample for _, sample in samples]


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
    """The recorded topics are converted at the times they were received, split into scenes."""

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

    def test_converts_messages_at_their_receive_times(self):
        """Every message is converted once at the time it was received, without marking any sample."""
        converted = Counter()
        previous_ns = 0
        for _, recorded in self._adapter().generate_samples():
            self.assertNotIn("/clock", recorded)
            self.assertGreaterEqual(recorded["timestamp_ns"], previous_ns)
            previous_ns = recorded["timestamp_ns"]
            for topic, stamp_of in STAMPED_TOPICS.items():
                for message in sample_messages(recorded, topic):
                    self.assertEqual(stamp_ns(stamp_of(message)), recorded["timestamp_ns"])
                    converted[topic] += 1
        recorded_counts = Counter(topic for topic, _, _ in recorded_messages())
        self.assertEqual(converted["/sensors/imu"], recorded_counts["/sensors/imu"])
        self.assertEqual(converted["ego_data"], recorded_counts["/localization/ego_data"])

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
        # a scene includes its end, like the sample taken at its end, and the first one also includes its start
        self.assertEqual(
            scene_ids, [f"{RECORDING}-00001"] * 11 + [f"{RECORDING}-00002"] * 10 + [f"{RECORDING}-00003"] * 5, msg=scene_ids
        )
        # received in the second sample, and repeated in the first sample of every later scene
        with_robot_description = [index for index, sample in enumerate(samples) if "/robot_description" in sample]
        self.assertEqual(with_robot_description, [1, 11, 21])

    def test_converts_rosbag_into_single_scene(self):
        """Without a scene duration, each rosbag is converted into a single scene."""
        samples = self._samples(self._adapter(rosbag_duration_seconds=0.0))
        self.assertEqual({sample["scene_id"] for sample in samples}, {f"{RECORDING}-00001"})

    def test_skips_stored_scenes(self):
        """The scenes whose rosbags are stored are skipped, while the latched topics are kept for the later scenes."""
        samples = self._samples(self._adapter(stored_scene_ids={f"{RECORDING}-00001", f"{RECORDING}-00002"}))
        self.assertEqual({sample["scene_id"] for sample in samples}, {f"{RECORDING}-00003"})
        self.assertEqual(clock_ns(samples[0]), START_NS + 2 * SCENE_DURATION_NS + SAMPLE_PERIOD_NS)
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
        """The scene duration must not be negative, and a topic must be converted."""
        with self.assertRaises(ValueError):
            self._adapter(rosbag_duration_seconds=-1.0)
        with self.assertRaises(ValueError):
            self._adapter(topic_filter=TopicFilter(include=["camera_*"]))


class TestRecordedClock(CustomRosbagsTestBase):
    """Messages of a rosbag recording the '/clock' topic, e.g. in simulation, are timed by the recorded clock."""

    def setUp(self):
        """Write a recording of a simulation, whose receive times differ from its simulation times."""
        super().setUp()
        write_recording(self.recording_path, messages=recorded_messages(with_clock=True))

    def test_times_samples_by_recorded_clock(self):
        """Messages are timed by the recorded clock, skipping the ones recorded before its first message."""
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
        """Without using the recorded clock, messages are timed by their receive times."""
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
        """The message types are installed."""
        for message_type in SUPPORTED_MESSAGE_TYPES:
            with self.subTest(message_type=message_type):
                self.assertIsNotNone(message_class(message_type))


class TestCompressedMessages(CustomRosbagsTestBase):
    """Images and point clouds recorded compressed are converted as recorded, as they take a fraction of the size of raw ones."""

    def _write_recording(self) -> dict:
        """Writes a recording of compressed images and point clouds, returning the recorded messages by their topic."""
        point_cloud_topics = [f"{topic}/{transport}" for topic, transport in COMPRESSED_POINT_CLOUDS.items()]
        topics = {topic: (COMPRESSED_IMAGE_TYPE, False) for topic in [*COMPRESSED_IMAGES, DEPTH_IMAGE_TOPIC]}
        topics.update({topic: (COMPRESSED_POINT_CLOUD_TYPE, False) for topic in [*point_cloud_topics, UNKNOWN_TRANSPORT_TOPIC]})
        messages = []
        for receive_ns in range(START_NS, START_NS + DURATION_NS + 1, IMAGE_PERIOD_NS):
            for topic, (extension, channels) in COMPRESSED_IMAGES.items():
                messages.append((topic, compress_image(image(receive_ns, channels), receive_ns, extension), receive_ns))
            depth_image = CompressedImage(header=Header(stamp=stamp(receive_ns)), format="16UC1; compressedDepth png")
            messages.append((DEPTH_IMAGE_TOPIC, depth_image, receive_ns))
        for receive_ns in range(START_NS, START_NS + DURATION_NS + 1, POINT_CLOUD_PERIOD_NS):
            for topic, transport in COMPRESSED_POINT_CLOUDS.items():
                compressed = compress_point_cloud(point_cloud(receive_ns), transport)
                messages.append((f"{topic}/{transport}", deserialize_message(compressed, CompressedPointCloud2), receive_ns))
            messages.append((UNKNOWN_TRANSPORT_TOPIC, CompressedPointCloud2(format="unknown"), receive_ns))
        messages.sort(key=lambda message: message[2])
        write_recording(self.recording_path, messages=messages, topics=topics)
        recorded_messages: dict = {}
        for topic, message, _ in messages:
            recorded_messages.setdefault(topic, []).append(message)
        return recorded_messages

    def test_converts_compressed_messages_as_recorded(self):
        """Each recorded compressed image and point cloud is published unchanged on its recorded topic."""
        recorded_messages = self._write_recording()
        adapter = self._adapter()
        recorded_types = {
            topic: COMPRESSED_POINT_CLOUD_TYPE if isinstance(messages[0], CompressedPointCloud2) else COMPRESSED_IMAGE_TYPE
            for topic, messages in recorded_messages.items()
        }
        self.assertEqual(adapter.topic_types, recorded_types)
        samples = self._samples(adapter)
        for topic, messages in recorded_messages.items():
            with self.subTest(topic=topic):
                self.assertEqual([message for sample in samples for message in sample_messages(sample, topic)], messages)

    def test_filters_compressed_messages_by_their_raw_topic(self):
        """A pattern naming an image or point cloud topic also selects the topic of its compressed messages below it."""
        self._write_recording()
        adapter = self._adapter(topic_filter=TopicFilter(exclude=["sensors/camera_front/image", "sensors/lidar_top/points"]))
        self.assertNotIn("/sensors/camera_front/image/compressed", adapter.topic_types)
        self.assertNotIn("/sensors/lidar_top/points/cloudini", adapter.topic_types)
        self.assertIn("/sensors/camera_mono/image/compressed", adapter.topic_types)
        self.assertIn("/sensors/radar_front/points/zstd", adapter.topic_types)


class TestConvertedRosbagReplay(CustomRosbagsTestBase):
    """Replaying the rosbags of the converted scenes publishes the samples they were generated from."""

    def setUp(self):
        """Write a recording of the split of the tests."""
        super().setUp()
        write_recording(self.recording_path)

    def test_replays_converted_samples(self):
        """The replayed samples hold the same messages, of any message type and several per topic, as the generated ones."""
        data_publishers = {"/clock": None, "/tf_static": None, "/tf": None}
        adapter = self._adapter(data_publishers)
        samples = self._samples(adapter)
        topic_types = {topic: adapter.topic_types.get(topic) or message_type_of_topic(topic) for topic in data_publishers}
        rosbag_paths = write_scene_rosbags(
            os.path.join(self.dataset_dir, "bags"), adapter.generate_samples(), topic_types, adapter.latched_topics
        )
        self.assertEqual(len(rosbag_paths), 3)

        replay_publishers = {"/clock": None}
        replay = RosbagReplayAdapter(
            rosbag_paths, replay_publishers, restore_map=False, request_stored_topics=True, sampling=SAMPLING
        )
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
