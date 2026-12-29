# Copyright Thinking Cars GmbH
# SPDX-License-Identifier: Apache-2.0

"""Synthetic recordings of a vehicle, as input of the tests of the dataset generated from custom rosbags.

A recording holds topics of various message types at different rates, latched topics published
once at its start, topics the node publishes itself, and a topic of a message type that is not
installed. Every message is stamped with its receive time, so that the tests can tell which sample
it is published in.
"""

import itertools
import os
import shutil
from typing import Any, Collection, Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
import rosbag2_py
import rosbag2_py._storage as rosbag2_storage
from autonomy_datasets.datasets.dataset import sample_messages, sample_timestamp_ns
from autonomy_datasets.datasets.rosbag.rosbag import create_rosbag_writer
from builtin_interfaces.msg import Time
from geometry_msgs.msg import TransformStamped
from perception_msgs.msg import EgoData
from point_cloud_transport_py import PointCloudCodec
from rcl_interfaces.msg import Log
from rclpy.serialization import serialize_message
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CompressedImage, Imu, PointCloud2, PointField
from std_msgs.msg import Header, String
from tf2_msgs.msg import TFMessage

NANOSECONDS_PER_SECOND = 1_000_000_000

#: Receive time of the first message of a recording, a multiple of the sample periods of the tests
START_NS = 1_700_000_000 * NANOSECONDS_PER_SECOND

#: Duration of a recording
DURATION_NS = 2_500_000_000

#: Message type of each recorded topic, and whether its publisher was latched
TOPICS = {
    "/tf_static": ("tf2_msgs/msg/TFMessage", True),
    "/robot_description": ("std_msgs/msg/String", True),
    "/tf": ("tf2_msgs/msg/TFMessage", False),
    "/localization/ego_data": ("perception_msgs/msg/EgoData", False),
    "/sensors/imu": ("sensor_msgs/msg/Imu", False),
    "/sensors/lidar": ("sensor_msgs/msg/PointCloud2", False),
    "/rosout": ("rcl_interfaces/msg/Log", True),
    "/custom/status": ("unknown_msgs/msg/Status", False),
}

#: Period and offset of each topic recorded periodically [ns]
PERIODIC_TOPICS = {
    "/tf": (10_000_000, 0),
    "/localization/ego_data": (20_000_000, 0),
    "/sensors/imu": (5_000_000, 0),
    "/sensors/lidar": (100_000_000, 50_000_000),
    "/rosout": (500_000_000, 3_000_000),
    "/custom/status": (100_000_000, 10_000_000),
}

#: Child frames of the static transforms, each published by a broadcaster of its own
STATIC_CHILD_FRAMES = ("lidar", "imu")

#: Simulation time of the first recorded clock message
CLOCK_START_NS = 100 * NANOSECONDS_PER_SECOND

#: Receive time of the first recorded clock message relative to the start of a recording
CLOCK_OFFSET_NS = 50_000_000

#: Period of the recorded clock messages
CLOCK_PERIOD_NS = 10_000_000


def stamp(timestamp_ns: int) -> Time:
    """Returns the stamp of a timestamp in nanoseconds."""
    return Time(sec=timestamp_ns // NANOSECONDS_PER_SECOND, nanosec=timestamp_ns % NANOSECONDS_PER_SECOND)


def stamp_ns(time: Time) -> int:
    """Returns the timestamp of a stamp in nanoseconds."""
    return time.sec * NANOSECONDS_PER_SECOND + time.nanosec


def _transform(parent: str, child: str, timestamp_ns: int) -> TransformStamped:
    """Returns a transform stamped with a timestamp."""
    transform = TransformStamped()
    transform.header = Header(frame_id=parent, stamp=stamp(timestamp_ns))
    transform.child_frame_id = child
    return transform


def _message(topic: str, timestamp_ns: int) -> Any:
    """Returns a message of a periodically recorded topic stamped with its receive time."""
    header = Header(frame_id="base_link", stamp=stamp(timestamp_ns))
    if topic == "/tf":
        return TFMessage(transforms=[_transform("map", "base_link", timestamp_ns)])
    if topic == "/localization/ego_data":
        return EgoData(header=Header(frame_id="map", stamp=stamp(timestamp_ns)))
    if topic == "/sensors/imu":
        return Imu(header=header)
    if topic == "/sensors/lidar":
        return PointCloud2(header=header, height=1, width=3, data=bytes(range(12)))
    if topic == "/rosout":
        return Log(stamp=stamp(timestamp_ns), msg="recorded log")
    # a message of a type that is not installed, which is never deserialized
    return b"\x00\x01\x00\x00" + timestamp_ns.to_bytes(8, "little")


def point_cloud(timestamp_ns: int, frame_id: str = "lidar", num_points: int = 64) -> PointCloud2:
    """Returns a point cloud of x, y, z and intensity, stamped with its receive time and varying with it."""
    offset = (timestamp_ns // 1_000_000) % 1000 / 10
    points = np.linspace(-50.0, 50.0, num_points * 4, dtype=np.float32) + np.float32(offset)
    fields = [PointField(name=name, offset=4 * index, datatype=PointField.FLOAT32, count=1) for index, name in enumerate("xyzi")]
    return PointCloud2(
        header=Header(frame_id=frame_id, stamp=stamp(timestamp_ns)),
        height=1,
        width=num_points,
        fields=fields,
        point_step=16,
        row_step=16 * num_points,
        data=points.tobytes(),
        is_dense=True,
    )


_POINT_CLOUD_CODEC = None


def compress_point_cloud(cloud: PointCloud2, transport: str) -> bytes:
    """Returns a point cloud compressed by a transport of point_cloud_transport, e.g. 'cloudini', serialized as recorded."""
    global _POINT_CLOUD_CODEC
    if _POINT_CLOUD_CODEC is None:
        _POINT_CLOUD_CODEC = PointCloudCodec()
    return _POINT_CLOUD_CODEC.encode(transport, serialize_message(cloud))


def image(timestamp_ns: int, channels: int = 3, width: int = 64, height: int = 48) -> np.ndarray:
    """Returns an RGB image, or a grayscale one of a single channel, of gradients varying with its receive time."""
    offset = (timestamp_ns // 1_000_000) % 64
    rows, columns = np.mgrid[0:height, 0:width]
    rgb = np.stack([columns * 2 + offset, rows * 3 + offset, columns + rows], axis=-1).astype(np.uint8)
    return rgb if channels == 3 else np.ascontiguousarray(rgb[..., 0])


def compress_image(pixels: np.ndarray, timestamp_ns: int, extension: str, frame_id: str = "camera") -> CompressedImage:
    """Returns an RGB or grayscale image compressed like by the 'compressed' transport of image_transport.

    Args:
        pixels: RGB image, or grayscale image of a single channel.
        timestamp_ns: Timestamp the image is stamped with.
        extension: Extension of the image format the image is compressed as, '.jpg' or '.png'.
        frame_id: Frame the image is recorded in.
    """
    encoding = "rgb8" if pixels.ndim == 3 else "mono8"
    # image_transport compresses color images in the channel order of OpenCV
    compressed_encoding = "bgr8" if pixels.ndim == 3 else "mono8"
    ok, data = cv2.imencode(extension, cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR) if pixels.ndim == 3 else pixels)
    assert ok, f"Encoding an image as '{extension}' failed"
    image_format = {".jpg": "jpeg", ".png": "png"}[extension]
    return CompressedImage(
        header=Header(frame_id=frame_id, stamp=stamp(timestamp_ns)),
        format=f"{encoding}; {image_format} compressed {compressed_encoding}",
        data=data.tobytes(),
    )


def recorded_messages(with_clock: bool = False) -> List[Tuple[str, Any, int]]:
    """Returns (topic, message, receive time) of the messages of a recording, ordered by their receive time.

    Args:
        with_clock: Whether the recording holds a '/clock' topic, e.g. of a simulation, whose time
            is the simulation time instead of the receive time.
    """
    messages: List[Tuple[str, Any, int]] = [
        ("/robot_description", String(data="<robot name='vehicle'/>"), START_NS + 1_000_000),
    ]
    for index, child_frame in enumerate(STATIC_CHILD_FRAMES):
        receive_ns = START_NS + 5_000_000 + index * 2_000_000
        messages.append(("/tf_static", TFMessage(transforms=[_transform("base_link", child_frame, receive_ns)]), receive_ns))
    for topic, (period_ns, offset_ns) in PERIODIC_TOPICS.items():
        for receive_ns in range(START_NS + offset_ns, START_NS + DURATION_NS + 1, period_ns):
            messages.append((topic, _message(topic, receive_ns), receive_ns))
    if with_clock:
        for receive_ns in range(START_NS + CLOCK_OFFSET_NS, START_NS + DURATION_NS + 1, CLOCK_PERIOD_NS):
            clock_ns = CLOCK_START_NS + receive_ns - START_NS - CLOCK_OFFSET_NS
            messages.append(("/clock", Clock(clock=stamp(clock_ns)), receive_ns))
    # messages received at the same time keep the order they were added in
    return sorted(messages, key=lambda message: message[2])


def write_recording(
    path: str,
    messages: Optional[List[Tuple[str, Any, int]]] = None,
    topics: Optional[Dict[str, Tuple[str, bool]]] = None,
    storage_config_uri: str = "",
) -> str:
    """Writes a recording to a rosbag directory, as recorded by 'ros2 bag record'.

    Args:
        path: Path of the rosbag directory.
        messages: Messages of the recording, see :func:`recorded_messages`.
        topics: Message type of each recorded topic and whether its publisher was latched, see :data:`TOPICS`.
        storage_config_uri: Path of a configuration of the MCAP storage.

    Returns:
        Path of the rosbag directory.
    """
    messages = recorded_messages() if messages is None else messages
    topics = dict(TOPICS if topics is None else topics)
    if any(topic == "/clock" for topic, _, _ in messages):
        topics.setdefault("/clock", ("rosgraph_msgs/msg/Clock", False))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    writer = rosbag2_py.SequentialWriter()
    writer.open(
        rosbag2_py.StorageOptions(uri=path, storage_id="mcap", storage_config_uri=storage_config_uri),
        rosbag2_py.ConverterOptions(input_serialization_format="", output_serialization_format=""),
    )
    for topic_id, (topic, (message_type, latched)) in enumerate(topics.items()):
        qos = rosbag2_storage.QoS(1).reliable().transient_local() if latched else rosbag2_storage.QoS(10).reliable()
        writer.create_topic(
            rosbag2_py.TopicMetadata(
                id=topic_id, name=topic, type=message_type, serialization_format="cdr", offered_qos_profiles=[qos]
            )
        )
    for topic, message, receive_ns in messages:
        writer.write(topic, message if isinstance(message, bytes) else serialize_message(message), receive_ns)
    writer.close()
    return path


def write_recording_file(path: str, **kwargs) -> str:
    """Writes a recording to a single MCAP file without metadata file, e.g. of an interrupted recording.

    Args:
        path: Path of the MCAP file.
        kwargs: Arguments of :func:`write_recording`.

    Returns:
        Path of the MCAP file.
    """
    rosbag_dir = write_recording(f"{path}.rosbag", **kwargs)
    (storage_file,) = rosbag2_py.MetadataIo().read_metadata(rosbag_dir).relative_file_paths
    os.rename(os.path.join(rosbag_dir, storage_file), path)
    shutil.rmtree(rosbag_dir)
    return path


def write_scene_rosbags(
    bags_dir: str,
    recorded_samples: Iterable[Tuple[int, Dict[str, Any]]],
    topic_types: Dict[str, str],
    latched_topics: Collection[str] = (),
) -> List[str]:
    """Writes the data generated by a dataset adapter to a rosbag per scene, as the node does.

    Args:
        bags_dir: Directory of the rosbags.
        recorded_samples: Data generated by the dataset adapter.
        topic_types: Message type of each published topic, in the order the topics are published.
        latched_topics: Topics recorded from latched publishers.

    Returns:
        Paths of the rosbags in the order of their scenes.
    """
    rosbag_paths = []
    for scene_id, scene in itertools.groupby(recorded_samples, key=lambda recorded_sample: recorded_sample[1]["scene_id"]):
        rosbag_paths.append(os.path.join(bags_dir, f"dataset_split_{len(rosbag_paths) + 1:05d}_{scene_id}"))
        writer = create_rosbag_writer(rosbag_paths[-1], topic_types, "", scene_id=scene_id, latched_topics=latched_topics)
        for _, sample in scene:
            for topic in topic_types:
                for message in sample_messages(sample, topic):
                    writer.write(topic, serialize_message(message), sample_timestamp_ns(sample))
        writer.close()
    return rosbag_paths
