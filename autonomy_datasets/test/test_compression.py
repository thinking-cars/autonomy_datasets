# Copyright Thinking Cars GmbH
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the decompression of compressed images and point clouds, which the node publishes decompressed as well."""

import unittest

import cv2
import numpy as np
from autonomy_datasets.datasets.compression import (
    COMPRESSED_IMAGE_TYPE,
    COMPRESSED_POINT_CLOUD_TYPE,
    decompress_image,
    decompression,
    point_cloud_decompressor,
)
from custom_rosbag_recordings import compress_image, compress_point_cloud, image, point_cloud, START_NS
from point_cloud_interfaces.msg import CompressedPointCloud2
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import CompressedImage, Image, PointCloud2

# largest mean deviation of the decompressed pixel values by image format; JPEG is lossy, PNG lossless
IMAGE_FORMAT_TOLERANCES = {".jpg": 3.0, ".png": 0.0}

# largest deviation of the decompressed point coordinates by transport; cloudini quantizes them with a resolution of 1 mm
TRANSPORT_TOLERANCES = {"cloudini": 0.001, "zstd": 0.0}


class TestDecompression(unittest.TestCase):
    """Compressed images and point clouds are published decompressed on the topic named without their transport."""

    def test_names_topic_without_transport(self):
        """The decompressed messages are published on the topic of the compressed ones without the transport."""
        cases = {
            ("/camera/image/compressed", COMPRESSED_IMAGE_TYPE): ("/camera/image", Image),
            ("camera_01/image_raw/compressed", COMPRESSED_IMAGE_TYPE): ("camera_01/image_raw", Image),
            ("/lidar/points/cloudini", COMPRESSED_POINT_CLOUD_TYPE): ("/lidar/points", PointCloud2),
            ("lidar_01/point_cloud/zstd", COMPRESSED_POINT_CLOUD_TYPE): ("lidar_01/point_cloud", PointCloud2),
        }
        for (topic, message_type), (decompressed_topic, message_class) in cases.items():
            with self.subTest(topic=topic):
                topic_decompression = decompression(topic, message_type)
                self.assertEqual(
                    (topic_decompression.topic, topic_decompression.message_class), (decompressed_topic, message_class)
                )

    def test_rejects_topics_that_cannot_be_decompressed(self):
        """Topics not named after a supported transport, or of depth images, are not decompressed."""
        cases = [
            ("/camera/image/compressedDepth", COMPRESSED_IMAGE_TYPE),
            ("/camera/jpeg", COMPRESSED_IMAGE_TYPE),
            ("/compressed", COMPRESSED_IMAGE_TYPE),
            ("/lidar/points/unknown", COMPRESSED_POINT_CLOUD_TYPE),
            ("/cloudini", COMPRESSED_POINT_CLOUD_TYPE),
        ]
        for topic, message_type in cases:
            with self.subTest(topic=topic):
                with self.assertRaises(ValueError):
                    decompression(topic, message_type)

    def test_ignores_uncompressed_messages(self):
        """Topics of other message types are not decompressed, whatever their name."""
        self.assertIsNone(decompression("/camera/image/compressed", "sensor_msgs/msg/Image"))
        self.assertIsNone(decompression("/lidar/points/cloudini", "sensor_msgs/msg/PointCloud2"))

    def test_installs_point_cloud_transports(self):
        """The point_cloud_transport plugins installed with the node are available."""
        self.assertLessEqual({"cloudini", "draco", "zlib", "zstd"}, point_cloud_decompressor().transports)


class TestDecompressImage(unittest.TestCase):
    """Compressed images are decompressed as RGB or grayscale images with the header of the compressed image."""

    def test_decompresses_rgb_and_grayscale_images(self):
        """JPEG and PNG images are decompressed as 'rgb8' or 'mono8' images."""
        for extension in IMAGE_FORMAT_TOLERANCES:
            for channels in (3, 1):
                with self.subTest(extension=extension, channels=channels):
                    original = image(START_NS, channels)
                    compressed = compress_image(original, START_NS, extension)
                    decompressed = decompression("/camera/image/compressed", COMPRESSED_IMAGE_TYPE).decompress(compressed)
                    height, width = original.shape[:2]
                    self.assertEqual(decompressed.header, compressed.header)
                    self.assertEqual(
                        (decompressed.height, decompressed.width, decompressed.encoding, decompressed.step),
                        (height, width, "rgb8" if channels == 3 else "mono8", width * channels),
                    )
                    pixels = np.frombuffer(decompressed.data, dtype=np.uint8).reshape(original.shape)
                    deviation = np.abs(pixels.astype(np.int16) - original.astype(np.int16)).mean()
                    self.assertLessEqual(deviation, IMAGE_FORMAT_TOLERANCES[extension])

    def test_decompresses_images_of_16_bits_and_alpha(self):
        """Images of 16 bits per channel keep their depth, and images with an alpha channel keep it."""
        rgb = image(START_NS)
        cases = {
            "mono16": rgb[..., 0].astype(np.uint16) * 257,
            "rgb16": rgb.astype(np.uint16) * 257,
            "rgba8": np.dstack([rgb, np.full(rgb.shape[:2], 128, dtype=np.uint8)]),
        }
        for encoding, pixels in cases.items():
            with self.subTest(encoding=encoding):
                # OpenCV encodes color images in the order blue, green, red, alpha
                bgr = pixels if pixels.ndim == 2 else pixels[..., [2, 1, 0, *range(3, pixels.shape[2])]]
                ok, data = cv2.imencode(".png", np.ascontiguousarray(bgr))
                self.assertTrue(ok)
                decompressed = decompress_image(CompressedImage(format="png", data=data.tobytes()))
                channels = 1 if pixels.ndim == 2 else pixels.shape[2]
                self.assertEqual(decompressed.encoding, encoding)
                self.assertEqual(decompressed.step, pixels.shape[1] * pixels.itemsize * channels)
                np.testing.assert_array_equal(np.frombuffer(decompressed.data, dtype=pixels.dtype).reshape(pixels.shape), pixels)

    def test_rejects_corrupt_and_depth_images(self):
        """Images whose data is corrupt, or depth images compressed by 'compressedDepth', are not decompressed."""
        for compressed in (
            CompressedImage(format="jpeg", data=b"corrupt"),
            CompressedImage(format="jpeg"),
            CompressedImage(format="16UC1; compressedDepth png", data=b"\x00" * 12),
        ):
            with self.subTest(format=compressed.format, size=len(compressed.data)):
                with self.assertRaises(ValueError):
                    decompress_image(compressed)


class TestDecompressPointCloud(unittest.TestCase):
    """Compressed point clouds are decompressed by the plugin of their transport, with their header, fields and points."""

    def test_decompresses_point_clouds(self):
        """Point clouds are restored as compressed, within the resolution of a lossy transport."""
        for transport, tolerance in TRANSPORT_TOLERANCES.items():
            with self.subTest(transport=transport):
                original = point_cloud(START_NS)
                compressed = deserialize_message(compress_point_cloud(original, transport), CompressedPointCloud2)
                serialized = decompression(f"/lidar/points/{transport}", COMPRESSED_POINT_CLOUD_TYPE).decompress(compressed)
                cloud = deserialize_message(serialized, PointCloud2)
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
                    atol=tolerance,
                )

    def test_rejects_corrupt_point_clouds(self):
        """Point clouds whose data is corrupt are not decompressed."""
        decompress = decompression("/lidar/points/cloudini", COMPRESSED_POINT_CLOUD_TYPE).decompress
        for compressed in (CompressedPointCloud2(compressed_data=b"corrupt"), CompressedPointCloud2()):
            with self.subTest(size=len(compressed.compressed_data)):
                with self.assertRaises(ValueError):
                    decompress(compressed)
