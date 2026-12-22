# Copyright Thinking Cars GmbH
# SPDX-License-Identifier: Apache-2.0

"""Compressed images and point clouds, which are stored compressed in the rosbags and published decompressed as well.

Rosbags store camera images and point clouds as compressed as their source provides them, as
compressing them again losslessly hardly reduces their size below the compression of the rosbags'
storage: a JPEG image takes about a twentieth of the size of the raw image, and a point cloud
compressed by Cloudini about a third of the size of the raw point cloud compressed by the storage.
So that subscribers of raw images and point clouds receive them, the node publishes the messages of
a topic of compressed images or point clouds decompressed on the topic of the raw messages as well,
see :func:`decompression`:

- An image_transport publisher publishes an image topic, e.g. '/camera/image', compressed as JPEG or
  PNG by its 'compressed' transport on the topic '/camera/image/compressed', as
  'sensor_msgs/msg/CompressedImage' messages. The images are decoded by OpenCV, which recognizes
  their format by their data: color images as 'rgb8', with an alpha channel as 'rgba8', and grayscale
  images as 'mono8', or with 16 bits per channel as 'rgb16', 'rgba16' and 'mono16'.
- A point_cloud_transport publisher publishes a point cloud topic, e.g. '/lidar/points', compressed
  by each of its transports on a topic named after the transport, e.g. '/lidar/points/cloudini', as
  'point_cloud_interfaces/msg/CompressedPointCloud2' messages. The point clouds are decompressed by
  the plugin of their transport, so that every transport whose plugin is installed is supported.
"""

import sys
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Callable, FrozenSet, Optional, Tuple

import cv2
import numpy as np
from rclpy.serialization import serialize_message
from sensor_msgs.msg import CompressedImage, Image, PointCloud2

#: Message type of compressed images
COMPRESSED_IMAGE_TYPE = "sensor_msgs/msg/CompressedImage"

#: Message type of compressed point clouds
COMPRESSED_POINT_CLOUD_TYPE = "point_cloud_interfaces/msg/CompressedPointCloud2"

#: Transport of image_transport compressing images as JPEG or PNG, which names the topic of the compressed images
IMAGE_TRANSPORT = "compressed"

#: Transport of image_transport compressing depth images, prefixing their data with quantization parameters,
#: whose images are not decompressed
DEPTH_IMAGE_TRANSPORT = "compressedDepth"

# transport of point_cloud_transport publishing point clouds uncompressed, which publishes no compressed point clouds
_RAW_POINT_CLOUD_TRANSPORT = "raw"

# encoding of the decoded images by their number of channels, with the conversion from the channel order of OpenCV
_COLOR_CONVERSIONS = {3: ("rgb", cv2.COLOR_BGR2RGB), 4: ("rgba", cv2.COLOR_BGRA2RGBA)}

# number of bits per channel of the decoded images by their data type
_BIT_DEPTHS = {np.dtype(np.uint8): 8, np.dtype(np.uint16): 16}


@dataclass(frozen=True)
class Decompression:
    """How the messages of a topic of compressed images or point clouds are published decompressed."""

    #: Topic the decompressed messages are published on, e.g. '/camera/image' for '/camera/image/compressed'
    topic: str
    #: Message class of the decompressed messages
    message_class: type
    #: Decompresses a message of the topic, returning the decompressed message or its serialization, which is
    #: published as it is; raises a ValueError if the message cannot be decompressed
    decompress: Callable[[Any], Any]


def decompression(topic: str, message_type: str) -> Optional[Decompression]:
    """Returns how the messages of a topic are published decompressed.

    Compressed images and point clouds are published decompressed on the topic named without their
    transport, e.g. on '/camera/image' for '/camera/image/compressed' and on '/lidar/points' for
    '/lidar/points/cloudini'.

    Args:
        topic: Topic of the messages.
        message_type: Message type of the topic, e.g. 'sensor_msgs/msg/CompressedImage'.

    Returns:
        How the messages are decompressed, or None if they are not compressed images or point clouds.

    Raises:
        ValueError: If the messages are compressed images or point clouds that cannot be decompressed,
            e.g. as the topic is not named after a transport, or the transport is not supported.
    """
    base_topic, transport = split_transport_topic(topic)
    if message_type == COMPRESSED_IMAGE_TYPE:
        if transport == DEPTH_IMAGE_TRANSPORT:
            raise ValueError(f"depth images compressed by image_transport's '{DEPTH_IMAGE_TRANSPORT}' are not supported")
        if transport != IMAGE_TRANSPORT or not base_topic.strip("/"):
            raise ValueError(f"the topic is not named after image_transport's '{IMAGE_TRANSPORT}' transport")
        return Decompression(base_topic, Image, decompress_image)
    if message_type == COMPRESSED_POINT_CLOUD_TYPE:
        if not base_topic.strip("/"):
            raise ValueError("the topic is not named after a transport of point_cloud_transport")
        if transport not in point_cloud_decompressor().transports:
            raise ValueError(f"no point_cloud_transport plugin of the transport '{transport}' is installed")
        return Decompression(base_topic, PointCloud2, lambda compressed: decompress_point_cloud(transport, compressed))
    return None


def split_transport_topic(topic: str) -> Tuple[str, str]:
    """Splits the topic of compressed messages into the topic of the raw messages and the transport.

    Example:
        ``/lidar/points/cloudini`` is split into ``/lidar/points`` and ``cloudini``.
    """
    base_topic, _, transport = topic.rpartition("/")
    return base_topic, transport


def decompress_image(compressed: CompressedImage) -> Image:
    """Decompresses a compressed image.

    Args:
        compressed: Image compressed as JPEG or PNG.

    Returns:
        The decompressed image, with the header of the compressed one.

    Raises:
        ValueError: If the image cannot be decompressed, e.g. as its data is corrupt or its format is not supported.
    """
    if DEPTH_IMAGE_TRANSPORT in compressed.format:
        raise ValueError(f"Depth images compressed by '{DEPTH_IMAGE_TRANSPORT}' are not supported")
    try:
        image = cv2.imdecode(np.frombuffer(compressed.data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    except cv2.error as error:
        raise ValueError(f"Decoding an image of format '{compressed.format}' failed: {error}") from error
    if image is None:
        raise ValueError(f"Decoding an image of format '{compressed.format}' failed")
    bit_depth = _BIT_DEPTHS.get(image.dtype)
    channels = 1 if image.ndim == 2 else image.shape[2]
    if bit_depth is None or (channels != 1 and channels not in _COLOR_CONVERSIONS):
        raise ValueError(
            f"Images of format '{compressed.format}' with {channels} channel(s) of type '{image.dtype}' are not supported"
        )
    if channels == 1:
        encoding = f"mono{bit_depth}"
    else:
        color_model, conversion = _COLOR_CONVERSIONS[channels]
        encoding = f"{color_model}{bit_depth}"
        image = cv2.cvtColor(image, conversion)
    image = np.ascontiguousarray(image)
    return Image(
        header=compressed.header,
        height=image.shape[0],
        width=image.shape[1],
        encoding=encoding,
        is_bigendian=sys.byteorder == "big",
        step=image.strides[0],
        data=image.tobytes(),
    )


def decompress_point_cloud(transport: str, compressed: Any) -> bytes:
    """Decompresses a compressed point cloud.

    Args:
        transport: Transport that compressed the point cloud, e.g. 'cloudini'; the 'format' field
            of the compressed point cloud is not used, as some transports leave it empty.
        compressed: 'point_cloud_interfaces/msg/CompressedPointCloud2' message, or its serialization.

    Returns:
        The serialization of the decompressed point cloud, with the header of the compressed one,
        which is published without deserializing it, as deserializing and serializing a point cloud
        of millions of bytes again takes about as long as decompressing it.

    Raises:
        ValueError: If the point cloud cannot be decompressed, e.g. as its data is corrupt.
    """
    data = compressed if isinstance(compressed, bytes) else serialize_message(compressed)
    return point_cloud_decompressor().decompress(transport, data)


class PointCloudDecompressor:
    """Decompresses point clouds by the point_cloud_transport plugins that are installed."""

    def __init__(self) -> None:
        """Load the point_cloud_transport codec and find the transports whose plugins are installed."""
        try:
            from point_cloud_transport_py import PointCloudCodec, VectorString
        except ImportError:
            self._codec = None
            #: Transports whose point clouds can be decompressed, e.g. 'cloudini' or 'zstd'
            self.transports: FrozenSet[str] = frozenset()
            return
        self._codec = PointCloudCodec()
        lookup_names, transport_names = VectorString(), VectorString()
        self._codec.getLoadableTransports(lookup_names, transport_names)
        self.transports = frozenset(transport_names) - {_RAW_POINT_CLOUD_TRANSPORT}

    def decompress(self, transport: str, data: bytes) -> bytes:
        """Decompresses a serialized compressed point cloud.

        Args:
            transport: Transport that compressed the point cloud, e.g. 'cloudini'.
            data: Serialized 'point_cloud_interfaces/msg/CompressedPointCloud2' message.

        Returns:
            The serialized 'sensor_msgs/msg/PointCloud2' message of the decompressed point cloud.

        Raises:
            ValueError: If the point cloud cannot be decompressed, e.g. as its data is corrupt.
        """
        if transport not in self.transports:
            raise ValueError(f"No point_cloud_transport plugin of transport '{transport}' is installed")
        try:
            decompressed = self._codec.decode(transport, data)
        except Exception as error:
            # the plugins report corrupt data by various errors, e.g. ValueError or UnicodeDecodeError
            raise ValueError(f"Decompressing a point cloud of transport '{transport}' failed: {error}") from error
        # the codec returns no data if the plugin fails without an error
        if not decompressed:
            raise ValueError(f"Decompressing a point cloud of transport '{transport}' failed")
        return decompressed


@lru_cache(maxsize=None)
def point_cloud_decompressor() -> PointCloudDecompressor:
    """Returns the decompressor of point clouds, which loads the transport plugins once."""
    return PointCloudDecompressor()
