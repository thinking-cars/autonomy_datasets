# Copyright Thinking Cars GmbH
# SPDX-License-Identifier: Apache-2.0

"""Selection and trigger tests with real small MCAP recordings and deliberately different header times."""

import pytest
import rosbag2_py
from autonomy_datasets.datasets.custom_rosbags.custom_rosbags import CustomRosbagsAdapter
from autonomy_datasets.datasets.custom_rosbags.sampling import TopicPolicy, TopicSampler, topic_policies
from autonomy_datasets.datasets.dataset import sample_messages
from builtin_interfaces.msg import Time
from geometry_msgs.msg import PoseStamped, TransformStamped
from rclpy.serialization import serialize_message
from rosgraph_msgs.msg import Clock
from tf2_msgs.msg import TFMessage


@pytest.mark.parametrize("mode,n,expected", [("all", 1, [1, 2, 3]), ("latest", 1, [3]), ("last_n", 2, [2, 3])])
def test_topic_selection_and_cross_window_history(mode, n, expected):
    """Verify topic selection and cross window history."""
    sampler = TopicSampler(TopicPolicy(mode, n), {})
    for i in range(1, 4):
        sampler.add("/ego", i, i * 10)
    assert sampler.take(30)["/ego"] == expected
    assert sampler.take(40) == ({} if mode == "all" else {"/ego": expected})


@pytest.mark.parametrize("mode", ["all", "latest", "last_n"])
def test_age_boundary_and_expiration(mode):
    """Verify age boundary and expiration."""
    sampler = TopicSampler(TopicPolicy(mode, n=5, max_age=0.1), {})
    sampler.add("/ego", "old", 0)
    sampler.add("/ego", "valid", 100_000_000)
    assert sampler.take(200_000_000) == {"/ego": ["valid"]}
    assert sampler.take(200_000_001) == {}


def test_each_topic_has_its_own_policy_and_age():
    """Verify each topic has its own policy and age."""
    default, overrides = topic_policies("default: {mode: latest}\n/ego: {max_age: 0.1}\n/route: {max_age: 2}")
    sampler = TopicSampler(default, overrides)
    sampler.add("ego", "ego", 0)
    sampler.add("/route", "route", 0)
    assert sampler.take(200_000_000) == {"/route": ["route"]}


@pytest.mark.parametrize("mode,expected", [("latest", [3]), ("last_n", [2, 3]), ("all", [3, 2])])
def test_receive_timestamp_order_survives_file_order_fallback(mode, expected):
    """Use received timestamps for histories and ages even when storage delivers an older message later."""
    sampler = TopicSampler(TopicPolicy(mode, n=2, max_age=2e-8), {})
    for i in [3, 1, 2]:
        sampler.add("/ego", i, i * 10)
    assert sampler.take(40) == {"/ego": expected}


@pytest.mark.parametrize(
    "config",
    [
        "[]",
        "default: {mode: nearest}",
        "default: {n: 0}",
        "default: {n: true}",
        "default: {max_age: -1}",
        "default: {max_age: .nan}",
        "/clock: {mode: all}",
        "/tf_static: {mode: latest}",
        "/ego: {unknown: 1}",
    ],
)
def test_invalid_policies_are_rejected(config):
    """Verify invalid policies are rejected."""
    with pytest.raises(ValueError):
        topic_policies(config)


def recording(tmp_path, entries):
    """Create recording."""
    writer = rosbag2_py.SequentialWriter()
    writer.open(
        rosbag2_py.StorageOptions(uri=str(tmp_path / "drive" / "bag"), storage_id="mcap"), rosbag2_py.ConverterOptions("", "")
    )
    types = {topic: PoseStamped if isinstance(value, str) else type(value) for topic, _, value in entries}
    for topic, msg_type in sorted(types.items()):
        type_name = msg_type.__module__.split(".")[0] + "/msg/" + msg_type.__name__
        writer.create_topic(rosbag2_py.TopicMetadata(id=0, name=topic, type=type_name, serialization_format="cdr"))
    for topic, receive_ns, label in entries:
        message = label
        if isinstance(label, str):
            message = PoseStamped()
            message.header.frame_id = label
            message.header.stamp.sec, message.header.stamp.nanosec = divmod(receive_ns - 500_000_000, 1_000_000_000)
        writer.write(topic, serialize_message(message), receive_ns)
    del writer
    return tmp_path


def samples(root, **kwargs):
    """Create samples."""
    arguments = dict(split="drive", rosbag_duration_seconds=0.0, use_recorded_clock=False)
    arguments.update(kwargs)
    adapter = CustomRosbagsAdapter({}, str(root), **arguments)
    return [sample for _, sample in adapter.generate_samples()]


def test_default_all_preserves_sparse_windows_and_original_headers(tmp_path):
    """Verify default all preserves sparse windows and original headers."""
    root = recording(tmp_path, [("/ego", 1_010_000_000, "a"), ("/ego", 1_020_000_000, "b"), ("/ego", 1_310_000_000, "c")])
    result = samples(root)
    assert [len(sample_messages(s, "/ego")) for s in result] == [2, 1]
    assert result[0]["/ego"][0].header.stamp.nanosec == 510_000_000
    assert [s["/clock"].clock.nanosec for s in result] == [100_000_000, 400_000_000]


def test_latest_produces_periodic_snapshots_and_expires_through_gaps(tmp_path):
    """Verify latest produces periodic snapshots and expires through gaps."""
    root = recording(tmp_path, [("/ego", 1_010_000_000, "a"), ("/ego", 1_310_000_000, "b")])
    result = samples(root, topic_policy_config="default: {mode: latest, max_age: 0.25}")
    assert [len(sample_messages(s, "/ego")) for s in result] == [1, 1, 0, 1]


def test_reference_trigger_keeps_latest_context_without_future_messages(tmp_path):
    """Verify reference trigger keeps latest context without future messages."""
    root = recording(
        tmp_path,
        [
            ("/objects", 1_010_000_000, "before"),
            ("/ego", 1_020_000_000, "ego1"),
            ("/objects", 1_030_000_000, "after"),
            ("/ego", 1_040_000_000, "ego2"),
            ("/ego", 1_210_000_000, "ego3"),
        ],
    )
    result = samples(
        root,
        sample_trigger="reference_topic",
        reference_topic="/ego",
        topic_policy_config="/objects: {mode: latest, max_age: 0.1}",
    )
    assert [len(sample_messages(s, "/ego")) for s in result] == [1, 1, 1]
    assert [sample_messages(s, "/objects")[0].header.frame_id if "/objects" in s else None for s in result] == [
        "before",
        "after",
        None,
    ]
    assert [s["/clock"].clock.nanosec for s in result] == [20_000_000, 40_000_000, 210_000_000]


def test_header_time_is_explicitly_unimplemented(tmp_path):
    """Verify header time is explicitly unimplemented."""
    with pytest.raises(ValueError, match="Only time_basis='received'"):
        CustomRosbagsAdapter({}, str(tmp_path), time_basis="header")


def test_reference_topic_must_exist_after_remapping(tmp_path):
    """Verify reference topic must exist after remapping."""
    root = recording(tmp_path, [("/ego", 1_010_000_000, "a")])
    with pytest.raises(ValueError, match="Reference topic"):
        samples(root, sample_trigger="reference_topic", reference_topic="/missing")
    result = samples(root, sample_trigger="reference_topic", reference_topic="/renamed", topic_remappings=["/ego:=/renamed"])
    assert len(result) == 1 and "/renamed" in result[0]


def test_recorded_clock_still_controls_sample_age_when_enabled(tmp_path):
    """Keep the existing recorded-clock option while using the selected topic policy."""
    root = recording(
        tmp_path,
        [
            ("/clock", 1_000_000_000, Clock(clock=Time(sec=10))),
            ("/ego", 1_010_000_000, "a"),
            ("/clock", 1_020_000_000, Clock(clock=Time(sec=10, nanosec=350_000_000))),
            ("/ego", 1_030_000_000, "b"),
        ],
    )
    result = samples(root, use_recorded_clock=True, topic_policy_config="default: {mode: latest, max_age: 0.15}")
    assert [len(sample_messages(s, "/ego")) for s in result] == [1, 1, 0, 0, 1]
    assert all(s["/clock"].clock.sec == 10 for s in result)


def test_static_transforms_are_merged_without_adding_future_transforms(tmp_path):
    """Preserve static TF behavior when selecting the ordinary topic messages."""
    root = recording(
        tmp_path,
        [
            ("/tf_static", 1_000_000_000, TFMessage(transforms=[TransformStamped(child_frame_id="a")])),
            ("/ego", 1_010_000_000, "ego1"),
            ("/tf_static", 1_110_000_000, TFMessage(transforms=[TransformStamped(child_frame_id="b")])),
            ("/ego", 1_210_000_000, "ego2"),
        ],
    )
    result = samples(root)
    assert {t.child_frame_id for t in result[1]["/tf_static"].transforms} == {"a"}
    assert {t.child_frame_id for t in result[-1]["/tf_static"].transforms} == {"a", "b"}


def test_retained_context_does_not_leak_into_another_recording(tmp_path):
    """Reset latest histories at recording boundaries even when the topic exists in another bag."""
    root = recording(tmp_path, [("/objects", 1_010_000_000, "a"), ("/ego", 1_020_000_000, "ego1")])
    (root / "drive" / "bag").rename(root / "drive" / "a")
    recording(tmp_path, [("/ego", 2_010_000_000, "ego2")])
    result = samples(
        root, sample_trigger="reference_topic", reference_topic="/ego", topic_policy_config="/objects: {mode: latest}"
    )
    assert "/objects" in result[0] and "/objects" not in result[1]
