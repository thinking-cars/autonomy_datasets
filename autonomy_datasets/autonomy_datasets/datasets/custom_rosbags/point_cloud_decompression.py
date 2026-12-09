# Copyright Thinking Cars GmbH
# SPDX-License-Identifier: Apache-2.0

"""Decompression of point clouds recorded in a compressed format of point_cloud_transport.

A point_cloud_transport publisher publishes a point cloud topic, e.g. '/lidar/points', compressed by
each of its transports on a topic named after the transport, e.g. '/lidar/points/cloudini', as
'point_cloud_interfaces/msg/CompressedPointCloud2' messages. The point clouds are decompressed by the
plugin of their transport, so that every transport whose plugin is installed is supported.
"""

from functools import lru_cache
from typing import FrozenSet, Tuple

from rclpy.serialization import deserialize_message
from sensor_msgs.msg import PointCloud2

#: Message type of compressed point clouds
COMPRESSED_POINT_CLOUD_TYPE = "point_cloud_interfaces/msg/CompressedPointCloud2"

#: Message type of decompressed point clouds
POINT_CLOUD_TYPE = "sensor_msgs/msg/PointCloud2"

# transport publishing point clouds uncompressed, which publishes no compressed point clouds
_RAW_TRANSPORT = "raw"


def split_transport_topic(topic: str) -> Tuple[str, str]:
    """Splits the topic of compressed point clouds into the topic of the point clouds and the transport.

    Example:
        ``/lidar/points/cloudini`` is split into ``/lidar/points`` and ``cloudini``.
    """
    base_topic, _, transport = topic.rpartition("/")
    return base_topic, transport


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
        self.transports = frozenset(transport_names) - {_RAW_TRANSPORT}

    def decompress(self, transport: str, data: bytes) -> PointCloud2:
        """Decompresses a serialized compressed point cloud.

        Args:
            transport: Transport that compressed the point cloud, e.g. 'cloudini'; the 'format' field
                of the compressed point cloud is not used, as some transports leave it empty.
            data: Serialized 'point_cloud_interfaces/msg/CompressedPointCloud2' message.

        Returns:
            The decompressed point cloud, with the header of the compressed one.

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
        return deserialize_message(decompressed, PointCloud2)


@lru_cache(maxsize=None)
def point_cloud_decompressor() -> PointCloudDecompressor:
    """Returns the decompressor of point clouds, which loads the transport plugins once."""
    return PointCloudDecompressor()
