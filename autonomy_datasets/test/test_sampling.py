# Copyright Thinking Cars GmbH
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for building samples from the messages stored in rosbags while replaying them.

The samples are built from small rosbags generated from recordings and from a dataset that provides
the ego data at a higher rate than its samples. The pass generating the rosbags must publish the
same samples as the ones replaying them, whatever the sampling is configured to.
"""

import pytest
import rosbag2_py
import rosbag2_py._storage as rosbag2_storage
from autonomy_datasets.datasets.custom_rosbags.custom_rosbags import CustomRosbagsAdapter
from autonomy_datasets.datasets.dataset import DatasetAdapter, sample_messages
from autonomy_datasets.datasets.rosbag.rosbag import IncompleteReplayError, RosbagReplayAdapter
from autonomy_datasets.datasets.rosbag.sampling import build_samples, parse_topic_policies, SampleBuilder, Sampling
from autonomy_datasets.datasets.utils import clock_to_timestamp_nanos, timestamp_nanos_to_clock
from custom_rosbag_recordings import write_scene_rosbags
from geometry_msgs.msg import PoseStamped, TransformStamped
from rclpy.serialization import serialize_message
from rosgraph_msgs.msg import Clock
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage

MS = 1_000_000
S = 1_000 * MS

MESSAGE_TYPES = {
    Clock: "rosgraph_msgs/msg/Clock",
    PoseStamped: "geometry_msgs/msg/PoseStamped",
    String: "std_msgs/msg/String",
    TFMessage: "tf2_msgs/msg/TFMessage",
}


def pose(label):
    """Create a message identified by its frame, whose header is stamped differently from its receive time."""
    message = PoseStamped()
    message.header.frame_id = label
    message.header.stamp.sec = 7
    return message


def transform(child_frame):
    """Create a transform message of a single frame."""
    return TFMessage(transforms=[TransformStamped(child_frame_id=child_frame)])


def labels(sample, topic):
    """Return the labels of the messages of a topic a sample holds."""
    messages = sample_messages(sample, topic)
    return [message.data if isinstance(message, String) else message.header.frame_id for message in messages]


def stamp_ns(sample):
    """Return the stamp of a sample in nanoseconds."""
    return clock_to_timestamp_nanos(sample["/clock"])


def build(entries, latched_topics=(), **sampling):
    """Build the samples of a scene from (topic, message, time) entries."""
    builder = SampleBuilder(Sampling(**sampling), latched_topics)
    samples = [sample for topic, message, time_ns in entries for sample in builder.add(topic, message, time_ns)]
    return samples + builder.finish()


# --- Topic policies ---


@pytest.mark.parametrize(
    "policy,expected",
    [
        ("{mode: all}", [["a", "b", "c"], [], ["d"]]),
        ("{mode: latest}", [["c"], ["c"], ["d"]]),
        ("{mode: last_n, n: 2}", [["b", "c"], ["b", "c"], ["c", "d"]]),
        ("{mode: latest, max_age: 0.1}", [["c"], [], ["d"]]),
        ("{mode: last_n, n: 9, max_age: 0.15}", [["a", "b", "c"], ["c"], ["d"]]),
    ],
)
def test_policy_selects_messages_of_a_sample(policy, expected):
    """A sample holds all new messages of a topic, its latest message or its last n messages, up to a maximum age."""
    entries = [("/ego", "a", 10 * MS), ("/ego", "b", 20 * MS), ("/ego", "c", 60 * MS), ("/ego", "d", 210 * MS)]
    # a second topic retaining its messages, so that every period has a sample
    samples = build(entries, trigger="period", topic_policies=f"/other: {{mode: latest}}\n/ego: {policy}")
    assert [sample_messages(sample, "/ego") for sample in samples] == expected


def test_max_age_is_inclusive():
    """A message is part of a sample if its age equals the maximum age."""
    builder = SampleBuilder(Sampling(trigger="reference_topic", reference_topic="/ref", topic_policies="/ego: {max_age: 0.1}"))
    builder.add("/ego", "old", 99 * MS - 1)
    builder.add("/ego", "valid", 99 * MS)
    builder.add("/ref", "ref", 199 * MS)
    (sample,) = builder.finish()
    assert sample_messages(sample, "/ego") == ["valid"]


def test_policies_inherit_from_default():
    """The policy of a topic inherits the fields it does not set, and names relative and absolute topics alike."""
    sampling = Sampling(topic_policies="default: {mode: latest, max_age: 0.5}\nego: {max_age: 0.1}\n/route: {max_age: null}")
    assert (sampling.policy("/ego").mode, sampling.policy("ego").max_age) == ("latest", 0.1)
    assert (sampling.policy("/route").mode, sampling.policy("/route").max_age) == ("latest", None)
    assert (sampling.policy("/other").mode, sampling.policy("/other").max_age) == ("latest", 0.5)


def test_default_policy_does_not_drop_transforms():
    """The default policy is not applied to '/tf', as it would drop the transforms of all broadcasters but the latest one."""
    entries = [("/tf", "map_to_base", 10 * MS), ("/tf", "base_to_wheel", 20 * MS), ("/ego", "ego", 30 * MS)]
    (sample,) = build(entries, trigger="period", topic_policies="default: {mode: latest, max_age: 0.01}")
    assert sample["/tf"] == ["map_to_base", "base_to_wheel"]
    # a policy of its own is applied, which does not inherit from the default policy either
    (sample,) = build(entries, trigger="period", topic_policies="default: {mode: latest}\n/tf: {max_age: 0.08}")
    assert sample["/tf"] == "base_to_wheel"


@pytest.mark.parametrize(
    "configuration",
    [
        "[]",
        "default: [",
        "default: {mode: nearest}",
        "default: {n: 0}",
        "default: {n: true}",
        "default: {max_age: -1}",
        "default: {max_age: .nan}",
        "/clock: {mode: all}",
        "/tf_static: {mode: latest}",
        "/ego: {unknown: 1}",
        "/ego: {mode: all}\nego: {mode: latest}",
    ],
)
def test_invalid_policies_are_rejected(configuration):
    """Malformed policies are rejected."""
    with pytest.raises(ValueError):
        parse_topic_policies(configuration)


@pytest.mark.parametrize(
    "sampling",
    [
        {"trigger": "header"},
        {"time_basis": "header"},
        {"period_seconds": 0.0},
        {"max_gap_seconds": -1.0},
        {"trigger": "reference_topic"},
        {"trigger": "reference_topic", "reference_topic": "/clock"},
    ],
)
def test_invalid_sampling_is_rejected(sampling):
    """Invalid parameters of the sampling are rejected, e.g. the header time basis, which is not implemented."""
    with pytest.raises(ValueError):
        Sampling(**sampling)


def test_topics_are_checked():
    """Policies matching no published topic are reported, and a reference topic must be published."""
    sampling = Sampling(
        trigger="reference_topic", reference_topic="lidar", topic_policies="/ego_dta: {mode: latest}\n/imu: {n: 2}"
    )
    assert sampling.check_topics(["/clock", "/lidar", "ego_data", "imu"]) == ["/ego_dta"]
    with pytest.raises(ValueError, match="reference topic '/lidar'"):
        sampling.check_topics(["/clock", "ego_data"])


# --- Triggers ---


def test_period_stamps_samples_at_the_end_of_their_period():
    """A message at the end of a period belongs to it, and periods without a message have no sample."""
    entries = [("/ego", "a", 1), ("/ego", "b", 100 * MS), ("/ego", "c", 100 * MS + 1), ("/ego", "d", 450 * MS)]
    samples = build(entries, trigger="period")
    assert [(stamp_ns(sample), sample_messages(sample, "/ego")) for sample in samples] == [
        (100 * MS, ["a", "b"]),
        (200 * MS, ["c"]),
        (500 * MS, ["d"]),
    ]


@pytest.mark.parametrize("max_gap_seconds,expected_count", [(1.0, 11), (0.5, 2)])
def test_period_fills_gaps_up_to_a_limit(max_gap_seconds, expected_count):
    """Periods without any message have a sample if messages are retained, unless the gap is longer than the limit."""
    entries = [("/ego", "a", 50 * MS), ("/ego", "b", 1_050 * MS)]
    samples = build(entries, trigger="period", topic_policies="default: {mode: latest}", max_gap_seconds=max_gap_seconds)
    assert len(samples) == expected_count
    assert (stamp_ns(samples[0]), stamp_ns(samples[-1])) == (100 * MS, 1_100 * MS)


def test_period_keeps_samples_without_messages():
    """A period whose messages have all expired still has a sample, so that missing data is noticed."""
    entries = [("/ego", "a", 50 * MS), ("/ego", "b", 350 * MS)]
    samples = build(entries, trigger="period", topic_policies="default: {mode: latest, max_age: 0.1}")
    assert [set(sample) for sample in samples] == [{"/clock", "/ego"}, {"/clock"}, {"/clock"}, {"/clock", "/ego"}]


def test_reference_topic_takes_a_sample_per_message():
    """A sample holds the messages up to its reference message, including the ones of the same time stored after it."""
    entries = [
        ("/objects", "before", 10 * MS),
        ("/ego", "ego_1", 20 * MS),
        ("/objects", "same time", 20 * MS),
        ("/objects", "after", 30 * MS),
        ("/ego", "ego_2", 40 * MS),
        ("/objects", "after the last sample", 50 * MS),
    ]
    samples = build(entries, trigger="reference_topic", reference_topic="ego")
    assert [(stamp_ns(sample), sample["/ego"], sample["/objects"]) for sample in samples] == [
        (20 * MS, "ego_1", ["before", "same time"]),
        (40 * MS, "ego_2", "after"),
    ]


def test_reference_messages_of_the_same_time_take_samples_of_their_own():
    """Reference messages timed alike, e.g. by a slower recorded clock, take a sample each, with increasing stamps."""
    entries = [("/ego", f"ego_{index}", index // 3 * 100 * MS) for index in range(6)]
    samples = build(entries, trigger="reference_topic", reference_topic="/ego")
    assert [sample["/ego"] for sample in samples] == [f"ego_{index}" for index in range(6)]
    assert [stamp_ns(sample) for sample in samples] == [0, 1, 2, 100 * MS, 100 * MS + 1, 100 * MS + 2]


@pytest.mark.parametrize("policy", ["{mode: all, max_age: 0.1}", "{mode: latest, max_age: 0.1}"])
def test_latched_messages_do_not_expire_before_they_are_part_of_a_sample(policy):
    """A latched message is part of the sample after it was received, however old it is, as it is valid until replaced."""
    entries = [("/map", "map", 0), ("/ego", "ego_1", 500 * MS), ("/ego", "ego_2", 600 * MS)]
    sampling = {"trigger": "reference_topic", "reference_topic": "/ego", "topic_policies": f"default: {policy}"}
    assert ["/map" in sample for sample in build(entries, latched_topics={"/map"}, **sampling)] == [True, False]
    assert ["/map" in sample for sample in build(entries, **sampling)] == [False, False]


# --- Rosbags of recordings ---


def write_recording(root, entries, name="recording", latched_topics=()):
    """Write a recording of (topic, message, receive time) entries, returning the dataset directory."""
    writer = rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=str(root / "drive" / name), storage_id="mcap"), rosbag2_py.ConverterOptions("", ""))
    for topic, message_type in {topic: MESSAGE_TYPES[type(message)] for topic, message, _ in entries}.items():
        qos = [rosbag2_storage.QoS(1).reliable().transient_local()] if topic in latched_topics else []
        writer.create_topic(
            rosbag2_py.TopicMetadata(id=0, name=topic, type=message_type, serialization_format="cdr", offered_qos_profiles=qos)
        )
    for topic, message, receive_ns in entries:
        writer.write(topic, serialize_message(message), receive_ns)
    writer.close()
    return root


def convert(root, sampling, bags_dir="bags", **kwargs):
    """Convert a recording as the node does, returning the published samples and the paths of the written rosbags."""
    adapter = CustomRosbagsAdapter({"/clock": None}, str(root), split="drive", **kwargs)
    topic_types = {"/clock": MESSAGE_TYPES[Clock], **adapter.topic_types}
    recorded = list(adapter.generate_samples())
    rosbag_paths = write_scene_rosbags(str(root / bags_dir), recorded, topic_types, adapter.latched_topics)
    published = [sample for _, sample in build_samples(recorded, topic_types, sampling, adapter.latched_topics)]
    return published, rosbag_paths


def replay(rosbag_paths, sampling, **kwargs):
    """Replay rosbags, returning the published samples."""
    adapter = RosbagReplayAdapter(
        rosbag_paths, {"/clock": None}, restore_map=False, request_stored_topics=True, sampling=sampling, **kwargs
    )
    return [sample for _, sample in adapter.generate_samples()]


def drive():
    """Return a recording of ego data at 50 Hz with a gap, objects at 10 Hz, a slower clock and latched topics."""
    entries = [("/map", String(data="map"), 5 * S + 1), ("/tf_static", transform("lidar"), 5 * S + 2)]
    for time_ns in range(5 * S + 10 * MS, 8 * S, 20 * MS):
        if not 6 * S <= time_ns < 6 * S + 500 * MS:
            entries.append(("/ego", pose(f"ego_{time_ns // MS}"), time_ns))
    for time_ns in range(5 * S + 5 * MS, 8 * S, 100 * MS):
        if not 6 * S <= time_ns < 6 * S + 500 * MS:
            entries.append(("/objects", pose(f"objects_{time_ns // MS}"), time_ns))
            entries.append(("/tf", transform("base_link"), time_ns))
        # the latched topics are recorded before the first clock message
        entries.append(("/clock", timestamp_nanos_to_clock(time_ns - 5 * S), time_ns - 1 * MS))
    entries.append(("/tf_static", transform("camera"), 5 * S + 333 * MS))
    return sorted(entries, key=lambda entry: entry[2])


@pytest.mark.parametrize("use_recorded_clock", [False, True])
@pytest.mark.parametrize(
    "sampling",
    [
        {"trigger": "period"},
        {"trigger": "period", "period_seconds": 0.02},
        {"trigger": "period", "period_seconds": 0.3},
        {"trigger": "period", "topic_policies": "default: {mode: latest}"},
        # all messages but the latched ones expire in the gap of the recording
        {"trigger": "period", "topic_policies": "default: {mode: latest, max_age: 0.1}"},
        {"trigger": "period", "topic_policies": "default: {mode: last_n, n: 3}", "max_gap_seconds": 0.2},
        # with the recorded clock, five reference messages share each time
        {"trigger": "reference_topic", "reference_topic": "/ego"},
        {"trigger": "reference_topic", "reference_topic": "/objects", "topic_policies": "/ego: {mode: latest, max_age: 0.1}"},
    ],
)
def test_replay_publishes_the_samples_of_the_generation(tmp_path, sampling, use_recorded_clock):
    """The pass generating the rosbags and the ones replaying all of them or a single scene publish the same samples."""
    root = write_recording(tmp_path, drive(), latched_topics={"/map", "/tf_static"})
    published, rosbag_paths = convert(
        root, Sampling(**sampling), rosbag_duration_seconds=1.0, use_recorded_clock=use_recorded_clock
    )
    replayed = replay(rosbag_paths, Sampling(**sampling))
    assert replayed == published
    assert len(rosbag_paths) == 3 and len(published) >= 9

    stamps = [stamp_ns(sample) for sample in published]
    assert stamps == sorted(set(stamps)) or sampling.get("period_seconds") == 0.3, "stamps are not unique"
    scene_ids = [sample["scene_id"] for sample in published]
    for scene_id, rosbag_path in zip(dict.fromkeys(scene_ids), rosbag_paths):
        scene_samples = [sample for sample in published if sample["scene_id"] == scene_id]
        assert replay([rosbag_path], Sampling(**sampling)) == scene_samples
        # latched topics are part of the first sample of every scene
        assert "/map" in scene_samples[0] and "/tf_static" in scene_samples[0]


def test_rosbags_store_all_messages_at_their_receive_times(tmp_path):
    """The rosbags are the same for every sampling, so that they are replayed at any rate without converting them again."""
    root = write_recording(tmp_path, drive(), latched_topics={"/map", "/tf_static"})
    slow, rosbag_paths = convert(root, Sampling(trigger="period", period_seconds=1.0), use_recorded_clock=False)
    recorded_labels = [message.header.frame_id for topic, message, _ in drive() if topic == "/ego"]
    assert len(slow) == 3
    assert [label for sample in slow for label in labels(sample, "/ego")] == recorded_labels

    fast = replay(rosbag_paths, Sampling(trigger="period", period_seconds=0.02))
    assert all(len(labels(sample, "/ego")) <= 1 for sample in fast)
    assert [label for sample in fast for label in labels(sample, "/ego")] == recorded_labels
    per_message = replay(rosbag_paths, Sampling(trigger="reference_topic", reference_topic="/ego"))
    assert [labels(sample, "/ego") for sample in per_message] == [[label] for label in recorded_labels]


def test_messages_keep_their_headers_and_static_transforms_are_merged(tmp_path):
    """The headers of the messages are not changed, and a sample holds the static transforms recorded until its stamp."""
    entries = [
        ("/tf_static", transform("a"), 1 * S),
        ("/ego", pose("ego_1"), 1 * S + 10 * MS),
        ("/tf_static", transform("b"), 1 * S + 110 * MS),
        ("/ego", pose("ego_2"), 1 * S + 210 * MS),
    ]
    _, rosbag_paths = convert(write_recording(tmp_path, entries), Sampling(trigger="period"))
    samples = replay(rosbag_paths, Sampling(trigger="period"))
    assert [message.header.stamp.sec for sample in samples for message in sample_messages(sample, "/ego")] == [7, 7]
    frames = [{transform.child_frame_id for transform in sample["/tf_static"].transforms} for sample in samples]
    assert frames == [{"a"}, {"a"}, {"a", "b"}, {"a", "b"}]


def test_scenes_do_not_share_messages(tmp_path):
    """Messages retained for later samples are not retained beyond their scene, except for latched ones."""
    write_recording(tmp_path, [("/objects", pose("objects"), 1 * S + 1), ("/ego", pose("ego_1"), 1 * S + 2)], name="a")
    root = write_recording(tmp_path, [("/ego", pose("ego_2"), 2 * S + 1)], name="b")
    sampling = Sampling(trigger="reference_topic", reference_topic="/ego", topic_policies="/objects: {mode: latest}")
    samples, _ = convert(root, sampling)
    assert ["/objects" in sample for sample in samples] == [True, False]


def test_scene_without_reference_message(tmp_path):
    """A scene without a message of the reference topic has no sample, which fails a replay that must be complete."""
    entries = [("/ego", pose("ego"), 1 * S + 1), ("/objects", pose("objects"), 1 * S + 2), ("/objects", pose("objects"), 3 * S)]
    sampling = Sampling(trigger="reference_topic", reference_topic="/ego")
    published, rosbag_paths = convert(write_recording(tmp_path, entries), sampling, rosbag_duration_seconds=1.0)
    assert len(rosbag_paths) == 2
    assert [sample["scene_id"] for sample in published] == ["recording-00001"]
    assert [sample["scene_id"] for sample in replay(rosbag_paths, sampling)] == ["recording-00001"]
    with pytest.raises(IncompleteReplayError, match="holds no message of '/ego'"):
        replay(rosbag_paths, sampling, require_complete_replay=True)


# --- Rosbags of datasets providing samples ---


class LidarDataset(DatasetAdapter):
    """Dataset providing a sample per lidar scan at 10 Hz, and the ego data at 50 Hz."""

    TOPIC_TYPES = {
        "/clock": MESSAGE_TYPES[Clock],
        "/tf_static": MESSAGE_TYPES[TFMessage],
        "lidar_01/point_cloud": MESSAGE_TYPES[PoseStamped],
        "ego_data": MESSAGE_TYPES[PoseStamped],
    }
    NUM_SCENES = 2
    SAMPLES_PER_SCENE = 5

    def generate_samples(self):
        """Yield the samples, and the ego data recorded between them at its own times."""
        index = 0
        for scene in range(self.NUM_SCENES):
            metadata = {"scene_id": f"scene-{scene}", "map_contents": "<osm/>", "map_origin_lat": 1.0, "map_origin_lon": 2.0}
            start_ns = (100 * scene + 1) * S + 37 * MS
            for ego_index in range(5 * self.SAMPLES_PER_SCENE):
                time_ns = start_ns + ego_index * 20 * MS
                recorded = {**metadata, "timestamp_ns": time_ns, "ego_data": pose(f"ego_{ego_index}")}
                if ego_index % 5 == 4:
                    del recorded["timestamp_ns"]
                    recorded["/clock"] = timestamp_nanos_to_clock(time_ns)
                    recorded["/tf_static"] = transform("lidar")
                    recorded["lidar_01/point_cloud"] = pose(f"lidar_{ego_index}")
                index += 1
                yield index, recorded


@pytest.mark.parametrize(
    "sampling,sample_count,lidar_counts,ego_counts",
    [
        # by default, the samples of the dataset hold the ego data recorded since the previous sample
        ({}, 10, {1}, {5}),
        ({"topic_policies": "/ego_data: {mode: latest}"}, 10, {1}, {1}),
        ({"trigger": "reference_topic", "reference_topic": "ego_data"}, 50, {0, 1}, {1}),
        ({"trigger": "reference_topic", "reference_topic": "/lidar_01/point_cloud"}, 10, {1}, {5}),
        ({"trigger": "period", "period_seconds": 0.02}, 50, {0, 1}, {1}),
        ({"trigger": "period", "period_seconds": 1.0}, 2, {5}, {25}),
    ],
)
def test_dataset_with_topics_of_a_higher_rate(tmp_path, sampling, sample_count, lidar_counts, ego_counts):
    """Data a dataset provides at a higher rate than its samples is stored, and other samples are built from it on replay."""
    adapter = LidarDataset(dict.fromkeys(LidarDataset.TOPIC_TYPES))
    recorded = list(adapter.generate_samples())
    rosbag_paths = write_scene_rosbags(str(tmp_path), recorded, LidarDataset.TOPIC_TYPES)
    samples = replay(rosbag_paths, Sampling(**sampling))
    assert len(samples) == sample_count
    assert {len(labels(sample, "lidar_01/point_cloud")) for sample in samples} == lidar_counts
    assert {len(labels(sample, "ego_data")) for sample in samples} == ego_counts
    # every sample holds the messages up to its latest ego data
    if sampling.get("period_seconds") != 1.0:
        lidar_samples = [sample for sample in samples if "lidar_01/point_cloud" in sample]
        assert all(
            labels(sample, "ego_data")[-1] == labels(sample, "lidar_01/point_cloud")[-1].replace("lidar", "ego")
            for sample in lidar_samples
        )

    published = [sample for _, sample in build_samples(recorded, LidarDataset.TOPIC_TYPES, Sampling(**sampling))]
    assert all(sample.pop("map_contents") == "<osm/>" and sample.pop("map_origin_lat") == 1.0 for sample in published)
    assert all(sample.pop("map_origin_lon") == 2.0 for sample in published)
    assert samples == published


def test_samples_of_the_dataset_are_published_as_generated(tmp_path):
    """By default, the samples of a dataset are published unchanged, including ones without any message."""
    clocks = [1 * S, 1 * S + 500 * MS, 2 * S]
    samples = [
        {"scene_id": "scene", "/clock": timestamp_nanos_to_clock(clock_ns), "/ego": pose(str(clock_ns))} for clock_ns in clocks
    ]
    del samples[1]["/ego"]
    generated = list(enumerate(samples, 1))
    topic_types = {"/clock": MESSAGE_TYPES[Clock], "/ego": MESSAGE_TYPES[PoseStamped]}
    assert list(build_samples(generated, topic_types, Sampling())) == generated
    rosbag_paths = write_scene_rosbags(str(tmp_path), generated, topic_types)
    assert replay(rosbag_paths, Sampling()) == samples


def test_samples_of_the_dataset_are_not_held_back():
    """A sample of the dataset is published once it is generated, without waiting for the next one."""

    def generate():
        yield 1, {"scene_id": "scene", "/clock": timestamp_nanos_to_clock(1 * S), "/ego": pose("ego")}
        raise AssertionError("The next sample was generated before the first one was published")

    assert next(build_samples(generate(), ["/clock", "/ego"], Sampling()))[0] == 1
