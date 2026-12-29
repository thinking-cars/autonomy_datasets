# Copyright Thinking Cars GmbH
# Copyright Institute for Automotive Engineering (ika), RWTH Aachen University
# SPDX-License-Identifier: Apache-2.0

import os
import shutil
import threading
import time
from typing import Any, Callable, cast, Iterable, Iterator, Optional, Union

import rclpy
import rclpy.exceptions
from ament_index_python import get_package_share_directory
from autonomy_datasets_msgs.msg import SampleInfo
from autonomy_datasets_msgs.srv import RequestSamples
from rcl_interfaces.msg import FloatingPointRange, IntegerRange, ParameterDescriptor, SetParametersResult
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.publisher import Publisher
from rclpy.qos import DurabilityPolicy, Duration, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.serialization import serialize_message
from std_msgs.msg import Header
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

from .datasets.compression import decompression
from .datasets.custom_rosbags.custom_rosbags import CustomRosbagsAdapter
from .datasets.dataset import DatasetAdapter, sample_messages, sample_timestamp_ns
from .datasets.driving.driving import (
    DrivIngAdapter,
)
from .datasets.fzi_aura.fzi_aura import FziAuraAdapter
from .datasets.meta_info import is_meta_info_topic
from .datasets.nuscenes.nuscenes import NuscenesAdapter
from .datasets.nvidia_physicalai_av_dataset.nvidia_physicalai_av_dataset import NvidiaPhysicalAiAvDatasetAdapter
from .datasets.rosbag.rosbag import (
    create_rosbag_writer,
    find_existing_rosbags,
    generation_parameter_warnings,
    get_latest_stored_scene_index,
    get_rosbag_root_dir,
    get_stored_scene_ids,
    list_rosbag_versions,
    parse_scene_ids,
    PARTIAL_ROSBAGS_DIRNAME,
    PartialRosbagsDir,
    read_complete_rosbag_metadata,
    RosbagReplayAdapter,
    select_rosbags,
    write_rosbag_map,
)
from .datasets.rosbag.s3 import join_s3_uri, S3Storage, split_s3_uri
from .datasets.rosbag.sampling import build_samples, Sampling, TRIGGER_DATASET, TRIGGER_PERIOD, TRIGGER_REFERENCE_TOPIC
from .datasets.topic_filter import TopicFilter
from .datasets.truckscenes.truckscenes import TruckScenesAdapter
from .datasets.tum_traffic.tum_traffic import TumTrafficAdapter
from .datasets.utils import clock_to_timestamp_nanos, DatasetLogger, message_class
from .datasets.waymo_open_dataset.waymo_open_dataset import WaymoOpenDatasetAdapter
from .datasets.zenseact_open_dataset.zenseact_open_dataset import ZenseactOpenDatasetAdapter
from .playback_control import format_sample_ids, PlaybackController
from .scene_progress import SceneProgress

# Messages a publisher queues for its subscribers until they have received them. A sample holding more
# messages of a topic waits for the queued ones to be received before publishing further ones, see
# AutonomyDatasets._publish(), so that the depth only bounds the messages in flight, not those of a sample.
PUBLISHER_QUEUE_DEPTH = 10

# Lanelet2 map without any primitive, published while the map origin is switched between scenes.
BLANK_MAP_CONTENTS = '<?xml version="1.0" encoding="UTF-8"?>\n<osm version="0.6" generator="autonomy_datasets"/>\n'

# Adapter class per supported dataset, used to resolve the adapter version before instantiation
DATASET_ADAPTERS = {
    "waymo_open_dataset": WaymoOpenDatasetAdapter,
    "nuscenes": NuscenesAdapter,
    "nvidia_physicalai_av_dataset": NvidiaPhysicalAiAvDatasetAdapter,
    "driving": DrivIngAdapter,
    "truckscenes": TruckScenesAdapter,
    "tum_traffic": TumTrafficAdapter,
    "zenseact_open_dataset": ZenseactOpenDatasetAdapter,
    "fzi_aura": FziAuraAdapter,
    "custom_rosbags": CustomRosbagsAdapter,
}

# Parameters that do not change the messages stored in the rosbags, which are therefore not stored with
# the generation parameters in the rosbags' metadata. The samples are only built from the stored messages
# when these are published, so that the parameters of the sampling are among them.
PARAMETERS_NOT_CHANGING_SAMPLES = frozenset(
    {
        "datasets_path",
        "rosbag_s3_url",
        "s3_endpoint_url",
        "start_paused",
        "target_frame_rate",
        "sample_trigger",
        "sample_period_seconds",
        "sample_reference_topic",
        "sample_topic_policies",
        "sample_max_gap_seconds",
        "sample_time_basis",
        "publish_samples",
        "write_rosbag",
        "overwrite_rosbag",
        "continue",
        "replay_only",
        "wait_for_ack",
        "loop",
        "truckscenes_auto_download",
        "truckscenes_download_workers",
        "driving_auto_download",
        "driving_download_workers",
        "tum_traffic_extract_archives",
        "zod_auto_download",
        "zod_download_url",
        "fzi_aura_auto_download",
        "map_contents",
    }
)


def message_type_of_topic(topic: str) -> str:
    """Returns the message type of a topic named by the naming scheme of the datasets.

    Args:
        topic: Name of the topic, e.g. 'camera_01/image_raw'.

    Returns:
        Message type of the topic, e.g. 'sensor_msgs/msg/Image'.

    Raises:
        ValueError: If the topic's name does not follow the naming scheme.
    """
    if topic == "/clock":
        return "rosgraph_msgs/msg/Clock"
    if topic == "ego_data":
        return "perception_msgs/msg/EgoData"
    if topic in ("/tf_static", "/tf"):
        return "tf2_msgs/msg/TFMessage"
    # checked before "object_list", as meta info topics are nested below them
    if is_meta_info_topic(topic):
        return "autonomy_datasets_msgs/msg/ObjectListMetaInfo"
    if "object_list" in topic:
        return "perception_msgs/msg/ObjectList"
    if "image_raw" in topic:
        return "sensor_msgs/msg/Image"
    if "camera_info" in topic:
        return "sensor_msgs/msg/CameraInfo"
    if "lidar" in topic or "radar" in topic:
        return "sensor_msgs/msg/PointCloud2"
    raise ValueError(
        f"Topic '{topic}' does not match expected patterns for object lists, camera data, or point clouds, "
        "and its dataset adapter declares no message type for it"
    )


class AutonomyDatasets(Node):
    """ROS node for publishing autonomy datasets to ROS topics and optionally writing to rosbag files.

    Supports multiple dataset formats including Waymo Open Dataset, nuScenes, DrivIng, NVIDIA PhysicalAI AV Dataset,
    datasets generated from custom rosbags, and rosbag replay. Publishing of samples is controlled by other nodes via
    the 'request_samples' service.
    """

    def __init__(self):
        """Constructor"""
        super().__init__("autonomy_datasets")
        # loggers of the dataset modules are named as children of the node's logger, e.g. 'datasets.rosbag'
        DatasetLogger.parent_name = self.get_logger().name

        # Common parameters
        self.auto_reconfigurable_params: list[str] = []
        # values of the parameters the rosbags are generated with
        self.generation_parameters: dict[str, Any] = {}
        datasets_path = self.declare_and_load_parameter(
            name="datasets_path",
            param_type=rclpy.Parameter.Type.STRING,
            description="path to datasets directory",
            default="/datasets",
        )
        self.dataset = self.declare_and_load_parameter(
            name="dataset",
            param_type=rclpy.Parameter.Type.STRING,
            description="name of the dataset to use",
            default="waymo_open_dataset",
        )
        self.dataset_path = os.path.join(datasets_path, self.dataset)
        if self.dataset not in DATASET_ADAPTERS:
            self.get_logger().fatal(f"Unsupported dataset: {self.dataset}")
            raise SystemExit(1)
        include_topics = self.declare_and_load_parameter(
            name="include_topics",
            param_type=rclpy.Parameter.Type.STRING_ARRAY,
            description="patterns of the topics of the dataset to publish, e.g. 'camera_*' or 'object_list/lidar_01'; "
            "'*' matches any characters, including '/', and a pattern also matches the topics below the namespace "
            "it names; '/clock' is always published",
            default=["*"],
            add_to_auto_reconfigurable_params=False,
            read_only=True,
        )
        exclude_topics = self.declare_and_load_parameter(
            name="exclude_topics",
            param_type=rclpy.Parameter.Type.STRING_ARRAY,
            description="patterns of the topics of the dataset not to publish, even if they match 'include_topics', "
            "e.g. 'radar_*' or 'object_list/*/meta_info'",
            default=[],
            add_to_auto_reconfigurable_params=False,
            read_only=True,
        )
        # selects the topics the dataset adapter registers, or the topics replayed from rosbags
        self.topic_filter = TopicFilter(include_topics, exclude_topics)
        self.rosbag_s3_url = self.declare_and_load_parameter(
            name="rosbag_s3_url",
            param_type=rclpy.Parameter.Type.STRING,
            description="S3 URI of a datasets directory to stream existing rosbags from instead of reading them "
            "from 'datasets_path', e.g. 's3://bucket/datasets'; credentials are read from the environment "
            "variables 'AWS_ACCESS_KEY_ID' and 'AWS_SECRET_ACCESS_KEY'; implies 'replay_only:=true'",
            default="",
            add_to_auto_reconfigurable_params=False,
            read_only=True,
        )
        self.s3_endpoint_url = self.declare_and_load_parameter(
            name="s3_endpoint_url",
            param_type=rclpy.Parameter.Type.STRING,
            description="URL of the S3 server to stream rosbags from, e.g. 'https://minio.example.com:9000'; "
            "taken from the environment variable 'AWS_ENDPOINT_URL' if empty",
            default="",
            add_to_auto_reconfigurable_params=False,
            read_only=True,
        )
        self.replay_scenes = parse_scene_ids(
            self.declare_and_load_parameter(
                name="replay_scenes",
                param_type=rclpy.Parameter.Type.STRING,
                description="comma-separated IDs of the scenes of the split to replay from existing rosbags, as "
                "'published_scene_ids' returns them, e.g. nuScenes scene tokens; a rosbag is selected by the scene ID "
                "it is named after, i.e. its name after '<dataset>_<split>_<index>_'; all rosbags of the split if "
                "empty; implies 'replay_only:=true'",
                default="",
                add_to_auto_reconfigurable_params=False,
                read_only=True,
            )
        )
        self.s3_verify_tls = self.declare_and_load_parameter(
            name="s3_verify_tls",
            param_type=rclpy.Parameter.Type.BOOL,
            description="whether to verify the TLS certificate of the S3 server to stream rosbags from; disable "
            "only for a server whose certificate does not verify, e.g. a self-signed one",
            default=True,
            add_to_auto_reconfigurable_params=False,
            read_only=True,
        )
        # Rosbags are read from the dataset directory, unless they are streamed from S3
        self.s3_storage: Optional[S3Storage] = None
        self.rosbag_dataset_path = self.dataset_path
        if self.rosbag_s3_url:
            try:
                split_s3_uri(self.rosbag_s3_url)
            except ValueError as error:
                self.get_logger().fatal(f"Invalid parameter 'rosbag_s3_url': {error}")
                raise SystemExit(1)
            if not self.s3_verify_tls:
                self.get_logger().warn("Not verifying the TLS certificate of the S3 server, as 's3_verify_tls' is disabled")
            self.s3_storage = S3Storage(endpoint_url=self.s3_endpoint_url, verify_tls=self.s3_verify_tls)
            self.rosbag_dataset_path = join_s3_uri(self.rosbag_s3_url, self.dataset)
        # Rosbags are stored in a subfolder per adapter version, so that rosbags generated by an
        # older conversion are neither replayed nor extended by a newer one
        self.dataset_version = DATASET_ADAPTERS[self.dataset].VERSION
        self.bag_root_dir = get_rosbag_root_dir(self.rosbag_dataset_path, self.dataset_version)
        self.get_logger().info(f"Using rosbags of dataset version {self.dataset_version} in '{self.bag_root_dir}'")
        self.dataset_split = self.declare_and_load_parameter(
            name="dataset_split",
            param_type=rclpy.Parameter.Type.STRING,
            description="split of the dataset to use",
            default="validation_mini",
        )
        self.start_paused = self.declare_and_load_parameter(
            name="start_paused",
            param_type=rclpy.Parameter.Type.BOOL,
            description="whether to start playback paused, publishing samples only when they are "
            "requested via the 'request_samples' service",
            default=False,
            add_to_auto_reconfigurable_params=False,
            read_only=True,
        )
        self.target_frame_rate = self.declare_and_load_parameter(
            name="target_frame_rate",
            param_type=rclpy.Parameter.Type.DOUBLE,
            description="playback speed multiplier based on recorded timestamps "
            "(1.0 = real-time, 2.0 = double speed, 0.0 = unlimited)",
            default=0.0,
            from_value=0.0,
            to_value=1000.0,
        )
        self.publish_samples = self.declare_and_load_parameter(
            name="publish_samples",
            param_type=rclpy.Parameter.Type.BOOL,
            description="whether to publish samples to ROS topics",
            default=True,
        )
        self.write_rosbag = self.declare_and_load_parameter(
            name="write_rosbag",
            param_type=rclpy.Parameter.Type.BOOL,
            description="whether to write samples to rosbag",
            default=True,
        )
        self.overwrite_rosbag = self.declare_and_load_parameter(
            name="overwrite_rosbag",
            param_type=rclpy.Parameter.Type.BOOL,
            description="whether to overwrite existing rosbags instead of replaying them",
            default=False,
            add_to_auto_reconfigurable_params=False,
            read_only=True,
        )
        self.continue_from_latest = self.declare_and_load_parameter(
            name="continue",
            param_type=rclpy.Parameter.Type.BOOL,
            description="whether to continue writing rosbags of the scenes not stored yet, skipping the stored ones",
            default=False,
            add_to_auto_reconfigurable_params=False,
            read_only=True,
        )
        self.replay_only = self.declare_and_load_parameter(
            name="replay_only",
            param_type=rclpy.Parameter.Type.BOOL,
            description="whether to only replay existing rosbags, which does not require the raw data of the dataset",
            default=False,
            add_to_auto_reconfigurable_params=False,
            read_only=True,
        )
        if self.replay_only and (self.overwrite_rosbag or self.continue_from_latest):
            self.get_logger().fatal("replay_only:=true is not supported with overwrite_rosbag:=true or continue:=true")
            raise SystemExit(1)
        if self.s3_storage is not None and (self.overwrite_rosbag or self.continue_from_latest):
            # rosbags in S3 are only replayed, never written
            self.get_logger().fatal("rosbag_s3_url is not supported with overwrite_rosbag:=true or continue:=true")
            raise SystemExit(1)
        if self.s3_storage is not None and not self.replay_only:
            # the adapter of the raw dataset is not created, which fails without the raw data or
            # starts downloading the whole dataset, only to select the topics to replay
            self.get_logger().info("Only replaying the rosbags in S3, as 'rosbag_s3_url' implies 'replay_only:=true'")
            self.replay_only = True
        if self.replay_scenes and (self.overwrite_rosbag or self.continue_from_latest):
            # a selection of the existing rosbags is only replayed, never written
            self.get_logger().fatal("replay_scenes is not supported with overwrite_rosbag:=true or continue:=true")
            raise SystemExit(1)
        if self.replay_scenes and not self.replay_only:
            # without, the scenes of the rosbags not selected would be generated from the raw data
            self.get_logger().info("Only replaying the selected scenes, as 'replay_scenes' implies 'replay_only:=true'")
            self.replay_only = True
        self.wait_for_ack = self.declare_and_load_parameter(
            name="wait_for_ack",
            param_type=rclpy.Parameter.Type.BOOL,
            description="whether to wait for subscriber acknowledgement after publishing",
            default=True,
        )
        self.loop = self.declare_and_load_parameter(
            name="loop",
            param_type=rclpy.Parameter.Type.BOOL,
            description="restart from the beginning after publishing all samples",
            default=False,
        )
        if self.loop and self.continue_from_latest:
            self.get_logger().error("loop mode is not supported with continue:=true")
            rclpy.shutdown()
        self.sampling = self.declare_and_load_sampling()

        # Overwritten by datasets that expose the 'publish_lanelet2_map' parameter.
        self.publish_lanelet2_map = False

        # Waymo Open Dataset parameters
        if self.dataset == "waymo_open_dataset":
            self.waymo_lidar_object_list_filter_cam_front = self.declare_and_load_parameter(
                name="waymo_lidar_object_list_filter_cam_front",
                param_type=rclpy.Parameter.Type.BOOL,
                description="use only objects covered by front camera",
                default=False,
            )
            self.waymo_min_lidar_points_in_bbox = self.declare_and_load_parameter(
                name="waymo_min_lidar_points_in_bbox",
                param_type=rclpy.Parameter.Type.INTEGER,
                description="minimum number of lidar points required in a bounding box",
                default=1,
            )
        elif self.dataset == "nuscenes":
            # not auto-reconfigurable, since it decides at startup whether the dataset adapter
            # converts the map data of a scene at all
            self.publish_lanelet2_map = self.declare_and_load_parameter(
                name="publish_lanelet2_map",
                param_type=rclpy.Parameter.Type.BOOL,
                description="whether to publish each scene's map as a Lanelet2 map " "via the 'map_contents' parameter",
                default=True,
                add_to_auto_reconfigurable_params=False,
            )
            self.nuscenes_lanelet2_lane_width = self.declare_and_load_parameter(
                name="nuscenes_lanelet2_lane_width",
                param_type=rclpy.Parameter.Type.DOUBLE,
                description="assumed lane width in meters used to synthesize lane boundaries during Lanelet2 conversion",
                default=3.0,
                from_value=0.5,
                to_value=10.0,
            )
        elif self.dataset == "truckscenes":
            self.truckscenes_auto_download = self.declare_and_load_parameter(
                name="truckscenes_auto_download",
                param_type=rclpy.Parameter.Type.BOOL,
                description="whether to download and extract TruckScenes when it is not available locally",
                default=True,
            )
            self.truckscenes_download_workers = self.declare_and_load_parameter(
                name="truckscenes_download_workers",
                param_type=rclpy.Parameter.Type.INTEGER,
                description="number of TruckScenes release archives to download concurrently",
                default=8,
                from_value=1,
                to_value=32,
            )
        elif self.dataset == "nvidia_physicalai_av_dataset":
            self.nvidia_filter_countries = self.declare_and_load_parameter(
                name="nvidia_filter_countries",
                param_type=rclpy.Parameter.Type.STRING,
                description="comma-separated list of countries to include (e.g. 'Germany,France'); "
                "if empty, includes all countries",
                default=None,
            )
            if self.nvidia_filter_countries:
                self.nvidia_filter_countries = self.nvidia_filter_countries.split(",")
        elif self.dataset == "driving":
            self.driving_auto_download = self.declare_and_load_parameter(
                name="driving_auto_download",
                param_type=rclpy.Parameter.Type.BOOL,
                description="whether to download and extract DrivIng when it is not available locally",
                default=True,
            )
            self.driving_download_workers = self.declare_and_load_parameter(
                name="driving_download_workers",
                param_type=rclpy.Parameter.Type.INTEGER,
                description="number of DrivIng archive chunks to download concurrently",
                default=8,
                from_value=1,
                to_value=32,
            )
            self.driving_rosbag_duration_seconds = self.declare_and_load_parameter(
                name="driving_rosbag_duration_seconds",
                param_type=rclpy.Parameter.Type.DOUBLE,
                description="duration of each DrivIng rosbag scene in seconds",
                default=20.0,
                from_value=1.0,
                to_value=3600.0,
            )
        elif self.dataset == "tum_traffic":
            self.tum_traffic_extract_archives = self.declare_and_load_parameter(
                name="tum_traffic_extract_archives",
                param_type=rclpy.Parameter.Type.BOOL,
                description="whether to extract manually downloaded TUM Traffic archives " "found in the dataset directory",
                default=True,
            )
            self.tum_traffic_sync_tolerance_seconds = self.declare_and_load_parameter(
                name="tum_traffic_sync_tolerance_seconds",
                param_type=rclpy.Parameter.Type.DOUBLE,
                description="maximum time difference for matching a TUM Traffic sensor to a frame in seconds",
                default=0.1,
                from_value=0.001,
                to_value=10.0,
            )
            self.tum_traffic_rosbag_duration_seconds = self.declare_and_load_parameter(
                name="tum_traffic_rosbag_duration_seconds",
                param_type=rclpy.Parameter.Type.DOUBLE,
                description="duration of each TUM Traffic rosbag scene in seconds",
                default=20.0,
                from_value=1.0,
                to_value=3600.0,
            )
            self.tum_traffic_labels_in_base_frame = self.declare_and_load_parameter(
                name="tum_traffic_labels_in_base_frame",
                param_type=rclpy.Parameter.Type.BOOL,
                description="whether TUM Traffic 3D labels are annotated in the station base frame "
                "instead of the frame of the sensor they are stored for",
                default=False,
            )
        elif self.dataset == "zenseact_open_dataset":
            self.zod_anonymization = self.declare_and_load_parameter(
                name="zod_anonymization",
                param_type=rclpy.Parameter.Type.STRING,
                description="anonymization of the published Zenseact Open Dataset camera images (blur, dnat)",
                default="blur",
                additional_constraints="blur, dnat",
            )
            self.zod_image_scale = self.declare_and_load_parameter(
                name="zod_image_scale",
                param_type=rclpy.Parameter.Type.DOUBLE,
                description="factor the native 3848x2168 Zenseact Open Dataset camera images are scaled by",
                default=1.0,
                from_value=0.01,
                to_value=1.0,
            )
            self.zod_sync_tolerance_seconds = self.declare_and_load_parameter(
                name="zod_sync_tolerance_seconds",
                param_type=rclpy.Parameter.Type.DOUBLE,
                description="maximum time difference for matching a Zenseact Open Dataset sensor to a frame in seconds",
                default=0.1,
                from_value=0.001,
                to_value=10.0,
            )
            self.zod_rosbag_duration_seconds = self.declare_and_load_parameter(
                name="zod_rosbag_duration_seconds",
                param_type=rclpy.Parameter.Type.DOUBLE,
                description="duration of each rosbag scene of a Zenseact Open Dataset sequence or drive in seconds",
                default=20.0,
                from_value=1.0,
                to_value=3600.0,
            )
            self.zod_motion_compensate_lidar = self.declare_and_load_parameter(
                name="zod_motion_compensate_lidar",
                param_type=rclpy.Parameter.Type.BOOL,
                description="whether to motion-compensate Zenseact Open Dataset point clouds onto "
                "the timestamp of the sample they are published in",
                default=True,
            )
            self.zod_auto_download = self.declare_and_load_parameter(
                name="zod_auto_download",
                param_type=rclpy.Parameter.Type.BOOL,
                description="whether to download the Zenseact Open Dataset when it is not available locally",
                default=True,
            )
            self.zod_download_url = self.declare_and_load_parameter(
                name="zod_download_url",
                param_type=rclpy.Parameter.Type.STRING,
                description="personal Zenseact Open Dataset download link; "
                "read from the ZOD_DOWNLOAD_URL environment variable if empty",
                default="",
            )
        elif self.dataset == "fzi_aura":
            self.fzi_aura_scenes = self.declare_and_load_parameter(
                name="fzi_aura_scenes",
                param_type=rclpy.Parameter.Type.STRING,
                description="comma-separated FZI-AURA scene IDs to publish; " "all scenes of the selected split if empty",
                default="",
            )
            self.fzi_aura_samples = self.declare_and_load_parameter(
                name="fzi_aura_samples",
                param_type=rclpy.Parameter.Type.STRING,
                description="FZI-AURA sample stream to publish (keyframes, all)",
                default="keyframes",
                additional_constraints="keyframes, all",
            )
            self.fzi_aura_lidar_stage = self.declare_and_load_parameter(
                name="fzi_aura_lidar_stage",
                param_type=rclpy.Parameter.Type.STRING,
                description="processing stage of the published FZI-AURA lidar point clouds " "(motion_compensated, raw)",
                default="motion_compensated",
                additional_constraints="motion_compensated, raw",
            )
            self.fzi_aura_publish_semantic_labels = self.declare_and_load_parameter(
                name="fzi_aura_publish_semantic_labels",
                param_type=rclpy.Parameter.Type.BOOL,
                description="whether to publish the semantic FZI-AURA lidar labels as point fields",
                default=True,
            )
            self.fzi_aura_image_scale = self.declare_and_load_parameter(
                name="fzi_aura_image_scale",
                param_type=rclpy.Parameter.Type.DOUBLE,
                description="factor the native FZI-AURA camera images are scaled by",
                default=1.0,
                from_value=0.01,
                to_value=1.0,
            )
            self.fzi_aura_auto_download = self.declare_and_load_parameter(
                name="fzi_aura_auto_download",
                param_type=rclpy.Parameter.Type.BOOL,
                description="whether to download FZI-AURA when it is not available locally",
                default=True,
            )
            self.fzi_aura_download_layers = self.declare_and_load_parameter(
                name="fzi_aura_download_layers",
                param_type=rclpy.Parameter.Type.STRING,
                description="comma-separated FZI-AURA data layers to download; "
                "the default selection of the FZI-AURA SDK downloader if empty",
                default="",
            )
            # not auto-reconfigurable, since it decides at startup whether the dataset adapter
            # generates the map of a scene at all
            self.publish_lanelet2_map = self.declare_and_load_parameter(
                name="publish_lanelet2_map",
                param_type=rclpy.Parameter.Type.BOOL,
                description="whether to publish each scene's map as a Lanelet2 map " "via the 'map_contents' parameter",
                default=True,
                add_to_auto_reconfigurable_params=False,
            )
            self.fzi_aura_lanelet2_lane_width = self.declare_and_load_parameter(
                name="fzi_aura_lanelet2_lane_width",
                param_type=rclpy.Parameter.Type.DOUBLE,
                description="assumed lane width in meters used to synthesize the lane boundaries of OpenStreetMap roads",
                default=3.5,
                from_value=0.5,
                to_value=10.0,
            )
            self.fzi_aura_overpass_url = self.declare_and_load_parameter(
                name="fzi_aura_overpass_url",
                param_type=rclpy.Parameter.Type.STRING,
                description="Overpass API endpoint the OpenStreetMap roads of the FZI-AURA Lanelet2 maps are fetched from",
                default="https://overpass-api.de/api/interpreter",
            )
        elif self.dataset == "custom_rosbags":
            self.custom_rosbags_rosbag_duration_seconds = self.declare_and_load_parameter(
                name="custom_rosbags_rosbag_duration_seconds",
                param_type=rclpy.Parameter.Type.DOUBLE,
                description="duration of each rosbag scene a custom rosbag is split into in seconds; "
                "0.0 converts each custom rosbag into a single scene",
                default=20.0,
                from_value=0.0,
                to_value=3600.0,
            )
            self.custom_rosbags_use_recorded_clock = self.declare_and_load_parameter(
                name="custom_rosbags_use_recorded_clock",
                param_type=rclpy.Parameter.Type.BOOL,
                description="whether to time the messages of a custom rosbag recording the '/clock' topic, e.g. "
                "in simulation, by the recorded clock instead of by their receive timestamps",
                default=True,
            )
            self.custom_rosbags_topic_remappings = self.declare_and_load_parameter(
                name="custom_rosbags_topic_remappings",
                param_type=rclpy.Parameter.Type.STRING_ARRAY,
                description="remappings of recorded topics of the custom rosbags to the topics they are published on, "
                "e.g. '/localization/ego_data:=ego_data'",
                default=[],
            )
        else:
            pass

        self.declare_map_parameters()

        self.setup()

    def declare_and_load_parameter(
        self,
        name: str,
        param_type: rclpy.Parameter.Type,
        description: str,
        default: Optional[Any] = None,
        add_to_auto_reconfigurable_params: bool = True,
        is_required: bool = False,
        read_only: bool = False,
        from_value: Optional[Union[int, float]] = None,
        to_value: Optional[Union[int, float]] = None,
        step_value: Optional[Union[int, float]] = None,
        additional_constraints: str = "",
    ) -> Any:
        """Declares and loads a ROS parameter

        Args:
            name (str): name
            param_type (rclpy.Parameter.Type): parameter type
            description (str): description
            default (Optional[Any], optional): default value
            add_to_auto_reconfigurable_params (bool, optional): enable reconfiguration of parameter
            is_required (bool, optional): whether failure to load parameter will stop node
            read_only (bool, optional): set parameter to read-only
            from_value (Optional[Union[int, float]], optional): parameter range minimum
            to_value (Optional[Union[int, float]], optional): parameter range maximum
            step_value (Optional[Union[int, float]], optional): parameter range step
            additional_constraints (str, optional): additional constraints description

        Returns:
            Any: parameter value
        """

        # declare parameter
        param_desc = ParameterDescriptor()
        param_desc.description = description
        param_desc.additional_constraints = additional_constraints
        param_desc.read_only = read_only
        if from_value is not None and to_value is not None:
            if param_type == rclpy.Parameter.Type.INTEGER:
                value_range = IntegerRange(from_value=from_value, to_value=to_value)
                if step_value is not None:
                    value_range.step = step_value
                param_desc.integer_range = [value_range]
            elif param_type == rclpy.Parameter.Type.DOUBLE:
                value_range = FloatingPointRange(from_value=from_value, to_value=to_value)
                if step_value is not None:
                    value_range.step = step_value
                param_desc.floating_point_range = [value_range]
            else:
                self.get_logger().warn(f"Parameter type of parameter '{name}' does not support specifying a range")
        self.declare_parameter(name, param_type, param_desc)

        # load parameter
        try:
            param = self.get_parameter(name).value
            self.get_logger().info(f"Loaded parameter '{name}': {param}")
        except rclpy.exceptions.ParameterUninitializedException:
            if is_required:
                self.get_logger().fatal(f"Missing required parameter '{name}', exiting")
                raise SystemExit(1)
            else:
                self.get_logger().warn(f"Missing parameter '{name}', using default value: {default}")
                param = default
                if isinstance(param, list):
                    # the type of an empty list cannot be inferred from its value
                    self.set_parameters([rclpy.Parameter(name=name, type_=param_type, value=param)])
                else:
                    self.set_parameters([rclpy.Parameter(name=name, value=param)])

        # add parameter to auto-reconfigurable parameters
        if add_to_auto_reconfigurable_params:
            self.auto_reconfigurable_params.append(name)

        if name not in PARAMETERS_NOT_CHANGING_SAMPLES:
            self.generation_parameters[name] = param

        return param

    def is_parameter_set(self, name: str) -> bool:
        """Returns whether a value is set for a parameter that is not declared yet, e.g. by a parameter file.

        Args:
            name (str): name

        Returns:
            bool: whether a value is set
        """
        parameter = self.declare_parameter(name, None, ParameterDescriptor(dynamic_typing=True))
        self.undeclare_parameter(name)
        return parameter.type_ != rclpy.Parameter.Type.NOT_SET

    def declare_and_load_sampling(self) -> Sampling:
        """Declares and loads the parameters of the samples that are built from the messages of the dataset.

        Parameters the selected trigger does not use, and optional ones that are not set, are not declared, as
        loading them would warn about them missing. The defaults of :class:`Sampling` apply to them.

        Returns:
            Sampling: configuration of the samples
        """
        trigger = self.declare_and_load_parameter(
            name="sample_trigger",
            param_type=rclpy.Parameter.Type.STRING,
            description="what triggers a sample: 'dataset' for the samples the dataset provides, 'period' for samples at "
            "a fixed period, or 'reference_topic' for a sample per message of a topic; if empty, 'dataset', or 'period' "
            "for 'custom_rosbags', which provides no samples",
            default="",
            add_to_auto_reconfigurable_params=False,
            read_only=True,
            additional_constraints="dataset, period, reference_topic",
        )
        provides_samples = DATASET_ADAPTERS[self.dataset].PROVIDES_SAMPLES
        if trigger == TRIGGER_DATASET and not provides_samples:
            self.get_logger().fatal(
                f"sample_trigger:={TRIGGER_DATASET} is not supported for dataset '{self.dataset}', which provides no samples"
            )
            raise SystemExit(1)
        trigger = trigger or (TRIGGER_DATASET if provides_samples else TRIGGER_PERIOD)
        configuration: dict[str, Any] = {"trigger": trigger}
        if trigger == TRIGGER_PERIOD:
            configuration["period_seconds"] = self.declare_and_load_parameter(
                name="sample_period_seconds",
                param_type=rclpy.Parameter.Type.DOUBLE,
                description="period in seconds of the samples of the trigger 'period', each of which is timestamped at the "
                "end of its period",
                default=0.1,
                add_to_auto_reconfigurable_params=False,
                read_only=True,
                from_value=0.001,
                to_value=60.0,
            )
        if trigger == TRIGGER_REFERENCE_TOPIC:
            configuration["reference_topic"] = self.declare_and_load_parameter(
                name="sample_reference_topic",
                param_type=rclpy.Parameter.Type.STRING,
                description="published topic each message of which triggers a sample with the trigger 'reference_topic', e.g. "
                "'lidar_01/point_cloud'",
                default="",
                add_to_auto_reconfigurable_params=False,
                read_only=True,
            )
        if self.is_parameter_set("sample_topic_policies"):
            configuration["topic_policies"] = self.declare_and_load_parameter(
                name="sample_topic_policies",
                param_type=rclpy.Parameter.Type.STRING,
                description="YAML mapping of published topics, and of 'default' for all others, to the policy selecting the "
                "messages of a sample: 'mode' ('all' since the previous sample, 'latest' or 'last_n'), 'n' of 'last_n' and "
                "optional 'max_age' in seconds; all messages since the previous sample if empty",
                default="",
                add_to_auto_reconfigurable_params=False,
                read_only=True,
            )
        if trigger == TRIGGER_PERIOD and self.is_parameter_set("sample_max_gap_seconds"):
            configuration["max_gap_seconds"] = self.declare_and_load_parameter(
                name="sample_max_gap_seconds",
                param_type=rclpy.Parameter.Type.DOUBLE,
                description="longest time in seconds without any message in which the trigger 'period' takes samples of the "
                "messages retained by 'latest' or 'last_n'; no samples are taken in longer gaps, e.g. of a paused recording",
                default=10.0,
                add_to_auto_reconfigurable_params=False,
                read_only=True,
                from_value=0.0,
                to_value=3600.0,
            )
        if self.is_parameter_set("sample_time_basis"):
            configuration["time_basis"] = self.declare_and_load_parameter(
                name="sample_time_basis",
                param_type=rclpy.Parameter.Type.STRING,
                description="time basis of the samples and message ages; only 'received', the times the messages are stored "
                "at, is implemented, as header time requires reordering",
                default="received",
                add_to_auto_reconfigurable_params=False,
                read_only=True,
            )
        try:
            return Sampling(**configuration)
        except ValueError as error:
            self.get_logger().fatal(f"Invalid sampling parameters: {error}")
            raise SystemExit(1)

    def declare_map_parameters(self):
        """Declares the parameters through which map clients read the current scene's Lanelet2 map.

        Declared for every dataset and independent of 'publish_lanelet2_map': map clients request
        all four parameters at once as soon as they connect and fail on undeclared ones. Without
        map data or with map publishing disabled they are declared but never changed, so clients
        read a blank map instead of an error.
        """
        self.map_frame_id = self.declare_and_load_parameter(
            name="map_frame_id",
            param_type=rclpy.Parameter.Type.STRING,
            description="TF frame the Lanelet2 map is anchored to",
            default="map",
        )
        self.declare_and_load_parameter(
            name="map_contents",
            param_type=rclpy.Parameter.Type.STRING,
            description="Lanelet2 map (OSM XML) of the current scene",
            default=BLANK_MAP_CONTENTS,
            add_to_auto_reconfigurable_params=False,
        )
        self.declare_and_load_parameter(
            name="origin_lat",
            param_type=rclpy.Parameter.Type.DOUBLE,
            description="WGS84 latitude of the current scene's map origin",
            default=0.0,
            add_to_auto_reconfigurable_params=False,
        )
        self.declare_and_load_parameter(
            name="origin_lon",
            param_type=rclpy.Parameter.Type.DOUBLE,
            description="WGS84 longitude of the current scene's map origin",
            default=0.0,
            add_to_auto_reconfigurable_params=False,
        )
        # Mirrors the declared parameter values, so that only actual changes are published
        self._current_map_contents = BLANK_MAP_CONTENTS
        self._current_map_origin: tuple[float, float] = (0.0, 0.0)

    def parameters_callback(self, parameters: list[rclpy.Parameter]) -> SetParametersResult:
        """Handles reconfiguration when a parameter value is changed

        Args:
            parameters (list[rclpy.Parameter]): parameters

        Returns:
            SetParametersResult: parameter change result
        """

        for param in parameters:
            if param.name in self.auto_reconfigurable_params:
                setattr(self, param.name, param.value)
                self.get_logger().info(f"Reconfigured parameter '{param.name}' to: {param.value}")

        result = SetParametersResult()
        result.successful = True

        return result

    def request_samples_callback(
        self, request: RequestSamples.Request, response: RequestSamples.Response
    ) -> RequestSamples.Response:
        """Publishes the requested samples and responds once they have been published

        Args:
            request (RequestSamples.Request): samples to publish
            response (RequestSamples.Response): response

        Returns:
            RequestSamples.Response: samples that have been published
        """
        sample_ids = [int(sample_id) for sample_id in request.sample_ids]
        if request.mode == RequestSamples.Request.MODE_ALL_SAMPLES:
            requested_samples = "all remaining samples"
        elif request.mode == RequestSamples.Request.MODE_NEXT_SAMPLES:
            requested_samples = f"the next {request.num_samples} sample(s)"
        elif request.mode == RequestSamples.Request.MODE_SAMPLE_IDS:
            requested_samples = f"the samples {format_sample_ids(sample_ids)}"
        else:
            requested_samples = f"samples in unknown mode '{request.mode}'"
        # requests are reported at debug level, as the published samples are reported per scene in publish_data()
        self.get_logger().debug(f"Received request to publish {requested_samples}")

        result = self.playback.request_samples(
            mode=request.mode,
            num_samples=request.num_samples,
            sample_ids=sample_ids,
        )
        # a logger raises if the severity of a call site changes, so both outcomes are logged separately
        if result.success:
            self.get_logger().debug(f"Request to publish {requested_samples} finished: {result.message}")
        else:
            self.get_logger().warn(f"Request to publish {requested_samples} failed: {result.message}")

        response.success = result.success
        response.message = result.message
        response.published_sample_ids = result.published_sample_ids
        response.published_scene_ids = result.published_scene_ids
        response.end_of_dataset = result.end_of_dataset

        return response

    def setup(self):
        """Set up subscribers, publishers, etc. to configure the node."""
        # callback for dynamic parameter configuration
        self.add_on_set_parameters_callback(self.parameters_callback)

        # dictionary of topic name to publisher function, initialized with tf_static broadcaster
        # and populated with dataset-specific publishers in publish_data()
        self.tf_static_broadcaster = StaticTransformBroadcaster(self)
        self.tf_broadcaster = TransformBroadcaster(self)
        self.sample_info_publisher = self.create_publisher(SampleInfo, "~/sample_info", 10)
        # '/clock' is always published, as samples are identified by its timestamp
        self.data_publishers: dict[str, Optional[Publisher]] = {"/clock": None}
        for topic in ("/tf_static", "/tf"):
            if self.topic_filter(topic):
                self.data_publishers[topic] = None
        # publisher of the decompressed messages of each topic of compressed images or point clouds, which
        # are stored compressed, with the function decompressing them, by the topic of the compressed messages
        self.decompressed_publishers: dict[str, tuple[Publisher, Callable[[Any], Any]]] = {}
        # topics of compressed messages that could not be decompressed, which is reported once per topic
        self._undecompressable_topics: set[str] = set()

        # rosbag writer will be initalized in publish_data()
        self.rosbag_writer = None
        self.rosbag_topics = {}
        # topics recorded from latched publishers, which are stored as such in the rosbags
        self.latched_topics: set[str] = set()
        # rosbag being written, which is moved from its partial location to its final location once complete
        self.partial_rosbag_uri: Optional[str] = None
        # directory of the rosbags this process is writing, set while a pass writes rosbags
        self.partial_rosbags_dir: Optional[PartialRosbagsDir] = None
        self.rosbag_uri: Optional[str] = None

        # playback control, driven by the requests received on the sample request service
        self.playback = PlaybackController(logger=self.get_logger(), start_paused=self.start_paused)
        # the callback of the service blocks until the requested samples have been published by
        # publish_data(), so it is served in its own callback group by a multi-threaded executor,
        # which keeps the remaining callbacks of the node responsive while a request is processed
        self.request_samples_service = self.create_service(
            RequestSamples,
            "~/request_samples",
            self.request_samples_callback,
            callback_group=ReentrantCallbackGroup(),
        )
        self.get_logger().info(f"Publishing of samples can be controlled via '{self.request_samples_service.srv_name}'")

        self._playback_executor = MultiThreadedExecutor(num_threads=4)
        self._playback_executor.add_node(self)
        self._playback_spin_thread = threading.Thread(target=self._playback_executor.spin, daemon=True)
        self._playback_spin_thread.start()

        # start publishing samples form dataset
        try:
            self.publish_data()
        except BaseException as error:
            # a request being processed blocks the executor's shutdown below until it is answered, and
            # without the publish loop nothing answers it: it is answered as failed, so that the client
            # learns why and the error is raised rather than the node hanging
            if isinstance(error, SystemExit):
                failure = "the node stopped with a fatal error, see its log"
            elif isinstance(error, KeyboardInterrupt):
                failure = "the node was interrupted"
            else:
                failure = f"{type(error).__name__}: {error}"
            self.playback.stop(failure=failure)
            raise
        finally:
            self._playback_executor.shutdown()
            self._playback_spin_thread.join()
            self._playback_executor.remove_node(self)

    def initialize_rosbag(self, scene_index: int, scene_id: str, dataset_split: Optional[str] = None) -> str:
        """Initialize a rosbag writer for the given scene, completing the rosbag of the previous scene.

        The rosbag is written to the partial rosbags directory of this process and only moved next to
        the other rosbags once its scene is complete, see :meth:`_close_rosbag_writer`.

        Args:
            scene_index (int): 1-based index of the scene among the stored scenes
            scene_id (str): ID of the scene, which is stored in the rosbag's metadata
            dataset_split (Optional[str]): split the rosbag is named after (defaults to the split in use)

        Returns:
            str: path of the rosbag directory being written
        """
        # the rosbag of the previous scene is complete once the next scene starts
        self._close_rosbag_writer(complete=True)
        storage_split = dataset_split or self.dataset_split
        bag_name = f"{self.dataset}_{storage_split}_{scene_index:05d}_{scene_id}"
        self.rosbag_uri = os.path.join(self.bag_root_dir, bag_name)
        assert self.partial_rosbags_dir is not None, "rosbags are written in passes writing rosbags only"
        self.partial_rosbag_uri = os.path.join(self.partial_rosbags_dir.claim(), bag_name)
        self.rosbag_writer = create_rosbag_writer(
            self.partial_rosbag_uri,
            self.rosbag_topics,
            os.path.join(
                get_package_share_directory("autonomy_datasets"),
                "config",
                "mcap_storage_config.yaml",
            ),
            scene_id=scene_id,
            generation_parameters=self.generation_parameters,
            latched_topics=self.latched_topics,
        )
        return self.partial_rosbag_uri

    def _record_samples(
        self, recorded_samples: Iterable[tuple[int, dict[str, Any]]], stored_scene_count: int
    ) -> Iterator[tuple[int, dict[str, Any]]]:
        """Write the data a dataset adapter generates to a rosbag per scene while passing it on.

        All messages are stored at the times the dataset provides them at, regardless of the samples
        that are built from them.

        Args:
            recorded_samples (Iterable[tuple[int, dict[str, Any]]]): data generated by the dataset adapter
            stored_scene_count (int): index of the latest scene that is already stored

        Yields:
            tuple[int, dict[str, Any]]: the data generated by the dataset adapter
        """
        scene_index = stored_scene_count
        scene_id = None
        for index, sample in recorded_samples:
            if sample["scene_id"] != scene_id:
                scene_id = sample["scene_id"]
                scene_index += 1
                bag_uri = self.initialize_rosbag(scene_index, scene_id)
                # store the map next to the rosbag so that replaying it restores the map parameters
                # without re-generating them from the original dataset
                if self.publish_lanelet2_map and sample.get("map_contents"):
                    write_rosbag_map(
                        bag_uri, sample["map_contents"], sample.get("map_origin_lat", 0.0), sample.get("map_origin_lon", 0.0)
                    )
                    self.get_logger().info(f"Stored map of scene alongside rosbag '{self.rosbag_uri}'")
            assert self.rosbag_writer is not None
            timestamp_ns = sample_timestamp_ns(sample)
            for topic in self.data_publishers:
                for msg in sample_messages(sample, topic):
                    self.rosbag_writer.write(topic, cast(Any, serialize_message(msg)), timestamp_ns)
            yield index, sample
        # the last scene is complete once all data of the dataset has been written
        self._close_rosbag_writer(complete=True)

    def _update_map(self, map_contents: str, origin_lat: float, origin_lon: float):
        """Update the map parameters read by lanelet2_map_interface.

        Sets ``map_contents`` together with the scene's ``origin_lat`` and ``origin_lon`` so the
        map server receives a consistent set when it calls the get_parameters service.

        Map clients reload the map on every single parameter change, and parameter changes are
        published one parameter at a time. A scene's map and origin can therefore not be handed
        over in one step: clients would load the new map while the origin of the previous scene is
        still set and fail to project it. Whenever the origin changes, the map is blanked first,
        so that every intermediate state a client observes remains projectable, and only the last
        step publishes the new map together with the origin it belongs to.

        Args:
            map_contents: Lanelet2 map of the current scene as an OSM XML string.
            origin_lat: WGS84 latitude of the map origin.
            origin_lon: WGS84 longitude of the map origin.
        """
        map_contents = map_contents or BLANK_MAP_CONTENTS
        origin = (origin_lat, origin_lon)
        if map_contents == self._current_map_contents and origin == self._current_map_origin:
            return

        if origin != self._current_map_origin:
            if self._current_map_contents != BLANK_MAP_CONTENTS:
                self.set_parameters([rclpy.Parameter("map_contents", rclpy.Parameter.Type.STRING, BLANK_MAP_CONTENTS)])
            self.set_parameters_atomically(
                [
                    rclpy.Parameter("origin_lat", rclpy.Parameter.Type.DOUBLE, origin_lat),
                    rclpy.Parameter("origin_lon", rclpy.Parameter.Type.DOUBLE, origin_lon),
                ]
            )
        self.set_parameters([rclpy.Parameter("map_contents", rclpy.Parameter.Type.STRING, map_contents)])

        self._current_map_contents = map_contents
        self._current_map_origin = origin
        self.get_logger().info(
            f"Updated map parameters (map_contents size={len(map_contents)}, "
            f"origin_lat={origin_lat}, origin_lon={origin_lon})"
        )

    def _close_rosbag_writer(self, complete: bool = False):
        """Close the current rosbag writer if one is open.

        A complete rosbag is moved from its partial location next to the other rosbags. An
        incomplete one, i.e. one whose scene has been interrupted, is deleted instead, so that it is
        neither replayed nor skipped when continuing the rosbag generation.

        Args:
            complete (bool, optional): whether all samples of the rosbag's scene have been written
        """
        if self.rosbag_writer is None:
            return
        self.rosbag_writer.close()
        self.rosbag_writer = None
        assert self.partial_rosbag_uri is not None and self.rosbag_uri is not None
        if complete:
            try:
                read_complete_rosbag_metadata(self.partial_rosbag_uri)
            except ValueError as error:
                self.get_logger().error(f"Rosbag '{self.partial_rosbag_uri}' was not written completely: {error}")
                complete = False
        if complete:
            if os.path.exists(self.rosbag_uri):
                shutil.rmtree(self.rosbag_uri)
            os.rename(self.partial_rosbag_uri, self.rosbag_uri)
        else:
            shutil.rmtree(self.partial_rosbag_uri, ignore_errors=True)
            self.get_logger().warn(
                f"Discarded incomplete rosbag of scene '{os.path.basename(self.rosbag_uri)}'; "
                "run with 'continue:=true' to generate the scenes that are not stored"
            )

    def _warn_about_other_version_rosbags(self):
        """Report rosbags of other dataset versions, which are not replayed for the current version."""
        outdated_bags: dict[str, list[str]] = {}
        legacy_bags = find_existing_rosbags(self.rosbag_dataset_path, self.dataset, self.dataset_split, storage=self.s3_storage)
        if legacy_bags:
            outdated_bags["without version subfolder"] = legacy_bags
        for version in list_rosbag_versions(self.rosbag_dataset_path, self.s3_storage):
            if version == self.dataset_version:
                continue
            version_bags = find_existing_rosbags(
                self.rosbag_dataset_path, self.dataset, self.dataset_split, version, storage=self.s3_storage
            )
            if version_bags:
                outdated_bags[f"of version {version}"] = version_bags

        for description, bags in outdated_bags.items():
            self.get_logger().warn(
                f"Ignoring {len(bags)} existing rosbag(s) {description}; "
                f"rosbags for version {self.dataset_version} are generated in '{self.bag_root_dir}'"
            )

    def destroy_node(self):
        """Ensure playback resources are released when the node stops."""
        if getattr(self, "playback", None) is not None:
            self.playback.stop()
        self._close_rosbag_writer()
        super().destroy_node()

    def _publishers_of(self, topic: str) -> list[Publisher]:
        """Return the publishers of a topic of the dataset, including the one of its decompressed messages, if any."""
        publisher = self.data_publishers[topic]
        assert publisher is not None
        if topic in self.decompressed_publishers:
            return [publisher, self.decompressed_publishers[topic][0]]
        return [publisher]

    def _get_connected_subscriber_names(self, topic: str) -> list[str]:
        """Return connected subscriber node names for a topic."""
        subscriber_names = []
        for endpoint in self.get_subscriptions_info_by_topic(topic):
            node_namespace = endpoint.node_namespace.rstrip("/")
            if node_namespace:
                subscriber_names.append(f"{node_namespace}/{endpoint.node_name}")
            else:
                subscriber_names.append(endpoint.node_name)
        return sorted(set(subscriber_names))

    def _log_publisher_connection_overview(self):
        """Log published topics and currently connected subscriber nodes."""
        self.get_logger().info("Published topic connection overview:")
        for topic in self.data_publishers:
            for publisher in self._publishers_of(topic):
                resolved_topic = publisher.topic_name
                subscriber_names = self._get_connected_subscriber_names(resolved_topic)
                if subscriber_names:
                    subscribers = ", ".join(f"✓ {name}" for name in subscriber_names)
                    self.get_logger().info(f"  {resolved_topic}: {subscribers}")
                else:
                    self.get_logger().info(f"  {resolved_topic}: waiting for subscribers")

    def _create_decompressed_publisher(self, topic: str, message_type: str, qos_profile: QoSProfile):
        """Create the publisher of the decompressed messages of a topic of compressed images or point clouds.

        The messages are published decompressed on the topic named without the transport, e.g. on
        '/camera/image' for '/camera/image/compressed' or on '/lidar/points' for '/lidar/points/cloudini',
        unless that topic is published itself, see :func:`decompression`.
        """
        try:
            topic_decompression = decompression(topic, message_type)
        except ValueError as error:
            self.get_logger().warn(f"Publishing '{topic}' only compressed, as {error}")
            return
        if topic_decompression is None:
            return
        published_topics = {self.resolve_topic_name(published_topic) for published_topic in self.data_publishers}
        if self.resolve_topic_name(topic_decompression.topic) in published_topics:
            return
        publisher = self.create_publisher(topic_decompression.message_class, topic_decompression.topic, qos_profile=qos_profile)
        self.decompressed_publishers[topic] = (publisher, topic_decompression.decompress)
        self.get_logger().info(f"Publishing '{topic}' also decompressed on '{publisher.topic_name}' while it has subscribers")

    def _publish(self, topic: str, message: Any, index: int) -> list[tuple[str, Any]]:
        """Publish a message of a topic of a sample, and its decompressed message, if any.

        A publisher queues only the latest messages its subscribers have not received yet, so that
        publishing more messages than its queue holds, e.g. the messages a sample holds of an IMU,
        would drop the earlier ones. Before publishing more of them, the queued messages are waited
        for to be received, for at most a second, so that no message of a sample is dropped.

        Args:
            topic: Topic of the message.
            message: Message to publish.
            index: Index of the message among the messages of the topic the sample holds.

        Returns:
            The published messages with the resolved names of their topics.
        """
        publishers = self._publishers_of(topic)
        for publisher in publishers:
            qos_profile = publisher.qos_profile
            queue_full = qos_profile.history == HistoryPolicy.KEEP_LAST and index > 0 and index % qos_profile.depth == 0
            if queue_full and publisher.get_subscription_count() > 0:
                publisher.wait_for_all_acked(Duration(seconds=1.0))
        publishers[0].publish(message)
        published = [(publishers[0].topic_name, message)]
        if topic in self.decompressed_publishers:
            published += self._publish_decompressed(topic, message)
        return published

    def _publish_decompressed(self, topic: str, message: Any) -> list[tuple[str, Any]]:
        """Publish a message of a topic of compressed images or point clouds decompressed, if its topic has subscribers.

        Args:
            topic: Topic of the compressed messages.
            message: Compressed message.

        Returns:
            The decompressed message with the resolved name of its topic, if it is published.
        """
        publisher, decompress = self.decompressed_publishers[topic]
        # messages are only decompressed for subscribers, as decompressing a message takes milliseconds
        if publisher.get_subscription_count() == 0:
            return []
        try:
            decompressed = decompress(message)
        except ValueError as error:
            if topic not in self._undecompressable_topics:
                self._undecompressable_topics.add(topic)
                self.get_logger().warn(
                    f"Messages of '{topic}' that cannot be decompressed, e.g. as their data is corrupt, are not "
                    f"published on '{publisher.topic_name}': {error}"
                )
            return []
        publisher.publish(decompressed)
        return [(publisher.topic_name, decompressed)]

    def create_dataset_adapter(self, stored_scene_ids: set[str]) -> DatasetAdapter:
        """Create the adapter generating the samples of the dataset from its raw data.

        Args:
            stored_scene_ids (set[str]): IDs of the scenes whose rosbags are stored, which are skipped

        Returns:
            DatasetAdapter: adapter of the dataset in use
        """
        if self.dataset == "waymo_open_dataset":
            return WaymoOpenDatasetAdapter(
                data_publishers=self.data_publishers,
                topic_filter=self.topic_filter,
                dataset_path=self.dataset_path,
                split=self.dataset_split,
                lidar_min_points_in_bbox=self.waymo_min_lidar_points_in_bbox,
                stored_scene_ids=stored_scene_ids,
            )
        elif self.dataset == "nuscenes":
            return NuscenesAdapter(
                data_publishers=self.data_publishers,
                topic_filter=self.topic_filter,
                split=self.dataset_split,
                dataset_root_dir=self.dataset_path,
                stored_scene_ids=stored_scene_ids,
                generate_lanelet2_map=self.publish_lanelet2_map,
                lanelet2_lane_width=self.nuscenes_lanelet2_lane_width,
            )
        elif self.dataset == "truckscenes":
            return TruckScenesAdapter(
                data_publishers=self.data_publishers,
                topic_filter=self.topic_filter,
                split=self.dataset_split,
                dataset_root_dir=self.dataset_path,
                auto_download=self.truckscenes_auto_download,
                download_workers=self.truckscenes_download_workers,
                stored_scene_ids=stored_scene_ids,
            )
        elif self.dataset == "nvidia_physicalai_av_dataset":
            return NvidiaPhysicalAiAvDatasetAdapter(
                data_publishers=self.data_publishers,
                topic_filter=self.topic_filter,
                split=self.dataset_split,
                dataset_root_dir=self.dataset_path,
                filter_countries=self.nvidia_filter_countries,
                stored_scene_ids=stored_scene_ids,
            )
        elif self.dataset == "driving":
            return DrivIngAdapter(
                data_publishers=self.data_publishers,
                topic_filter=self.topic_filter,
                dataset_root_dir=self.dataset_path,
                split=self.dataset_split,
                auto_download=self.driving_auto_download,
                download_workers=self.driving_download_workers,
                rosbag_duration_seconds=self.driving_rosbag_duration_seconds,
                stored_scene_ids=stored_scene_ids,
            )
        elif self.dataset == "tum_traffic":
            return TumTrafficAdapter(
                data_publishers=self.data_publishers,
                topic_filter=self.topic_filter,
                dataset_root_dir=self.dataset_path,
                split=self.dataset_split,
                extract_archives=self.tum_traffic_extract_archives,
                sync_tolerance_seconds=self.tum_traffic_sync_tolerance_seconds,
                rosbag_duration_seconds=self.tum_traffic_rosbag_duration_seconds,
                labels_in_base_frame=self.tum_traffic_labels_in_base_frame,
                stored_scene_ids=stored_scene_ids,
            )
        elif self.dataset == "zenseact_open_dataset":
            return ZenseactOpenDatasetAdapter(
                data_publishers=self.data_publishers,
                topic_filter=self.topic_filter,
                dataset_root_dir=self.dataset_path,
                split=self.dataset_split,
                anonymization=self.zod_anonymization,
                image_scale=self.zod_image_scale,
                sync_tolerance_seconds=self.zod_sync_tolerance_seconds,
                rosbag_duration_seconds=self.zod_rosbag_duration_seconds,
                motion_compensate_lidar=self.zod_motion_compensate_lidar,
                auto_download=self.zod_auto_download,
                download_url=self.zod_download_url,
                stored_scene_ids=stored_scene_ids,
            )
        elif self.dataset == "fzi_aura":
            return FziAuraAdapter(
                data_publishers=self.data_publishers,
                topic_filter=self.topic_filter,
                dataset_root_dir=self.dataset_path,
                split=self.dataset_split,
                scenes=self.fzi_aura_scenes,
                samples=self.fzi_aura_samples,
                lidar_stage=self.fzi_aura_lidar_stage,
                publish_semantic_labels=self.fzi_aura_publish_semantic_labels,
                image_scale=self.fzi_aura_image_scale,
                auto_download=self.fzi_aura_auto_download,
                download_layers=self.fzi_aura_download_layers,
                stored_scene_ids=stored_scene_ids,
                generate_lanelet2_map=self.publish_lanelet2_map,
                lanelet2_lane_width=self.fzi_aura_lanelet2_lane_width,
                overpass_url=self.fzi_aura_overpass_url,
            )
        elif self.dataset == "custom_rosbags":
            return CustomRosbagsAdapter(
                data_publishers=self.data_publishers,
                topic_filter=self.topic_filter,
                dataset_root_dir=self.dataset_path,
                split=self.dataset_split,
                rosbag_duration_seconds=self.custom_rosbags_rosbag_duration_seconds,
                use_recorded_clock=self.custom_rosbags_use_recorded_clock,
                topic_remappings=self.custom_rosbags_topic_remappings,
                stored_scene_ids=stored_scene_ids,
            )
        else:
            self.get_logger().fatal(f"Unsupported dataset: {self.dataset}")
            raise SystemExit(1)

    def publish_data(self):
        """Publish data from the dataset."""

        publishing = True
        while publishing:
            # Check for existing rosbags of the current dataset version
            existing_bags = find_existing_rosbags(
                self.rosbag_dataset_path,
                self.dataset,
                self.dataset_split,
                self.dataset_version,
                storage=self.s3_storage,
            )
            if self.replay_scenes:
                found_count = len(existing_bags)
                existing_bags, missing = select_rosbags(existing_bags, self.replay_scenes, self.dataset, self.dataset_split)
                if missing:
                    # replaying the other scenes only would run a benchmark on a subset of the scenes it
                    # selected, while a request for all samples would still succeed
                    if not found_count:
                        self._warn_about_other_version_rosbags()
                    self.get_logger().fatal(
                        f"No rosbag of {len(missing)} of the {len(self.replay_scenes)} scene(s) of 'replay_scenes' "
                        f"among the {found_count} rosbag(s) of split '{self.dataset_split}' in '{self.bag_root_dir}': "
                        + ", ".join(missing)
                    )
                    raise SystemExit(1)
                self.get_logger().info(f"Replaying {len(existing_bags)} of {found_count} rosbag(s) of the split")
            if not existing_bags:
                self._warn_about_other_version_rosbags()
                if self.s3_storage is not None:
                    # rosbags in S3 are only replayed, never generated
                    self.get_logger().fatal(
                        f"No rosbags of split '{self.dataset_split}' to replay found in '{self.bag_root_dir}'"
                    )
                    raise SystemExit(1)
            latest_stored_scene_index = get_latest_stored_scene_index(
                existing_bags,
                self.dataset,
                self.dataset_split,
            )

            # Scenes are skipped by their ID rather than by their position, as the scenes an adapter
            # selects depend on its configuration; the new rosbags are numbered after the stored ones
            resume_from_scene_index = 0
            stored_scene_ids: set[str] = set()
            continuing = False
            if self.continue_from_latest:
                if self.write_rosbag:
                    # overwritten rosbags are deleted below, so that their scenes are generated again
                    continuing = bool(existing_bags) and not self.overwrite_rosbag
                    if continuing:
                        resume_from_scene_index = latest_stored_scene_index
                        stored_scene_ids = get_stored_scene_ids(existing_bags, self.dataset, self.dataset_split)
                        self.get_logger().info(
                            "Found %d existing rosbag(s) of %d scene(s); continuing rosbag generation with the "
                            "scenes not stored yet, numbered from scene %d"
                            % (len(existing_bags), len(stored_scene_ids), resume_from_scene_index + 1)
                        )
                        for warning in generation_parameter_warnings(existing_bags, self.generation_parameters):
                            self.get_logger().warn(warning)
                elif existing_bags:
                    self.get_logger().warn(
                        "Parameter 'continue' is ignored because 'write_rosbag' is disabled; replaying existing rosbags"
                    )

            if self.replay_only:
                if not existing_bags:
                    self.get_logger().fatal(
                        f"No rosbags of split '{self.dataset_split}' to replay found in '{self.bag_root_dir}'"
                    )
                    raise SystemExit(1)
                # the raw data of the dataset is not required, as only the rosbags are replayed
                dataset_handler = None
            else:
                dataset_handler = self.create_dataset_adapter(stored_scene_ids)

            if existing_bags and self.overwrite_rosbag:
                for bag_path in existing_bags:
                    self.get_logger().info(f"Overwriting existing rosbag: {bag_path}")
                    shutil.rmtree(bag_path)
                existing_bags = []
                latest_stored_scene_index = 0

            replaying_existing_bags = bool(existing_bags) and not continuing
            if replaying_existing_bags:
                self.get_logger().info(
                    f"Found {len(existing_bags)} existing rosbag(s), replaying instead of generating new samples"
                )
                # the stored rosbags are replayed as they are, also if the generation parameters changed since
                if not self.replay_only:
                    for warning in generation_parameter_warnings(existing_bags, self.generation_parameters):
                        self.get_logger().warn(warning)
                self.write_rosbag = False
                dataset_handler = RosbagReplayAdapter(
                    rosbag_paths=existing_bags,
                    data_publishers=self.data_publishers,
                    restore_map=self.publish_lanelet2_map,
                    # without an adapter of the dataset, the topics to publish are those stored in
                    # the rosbags that are selected by 'include_topics' and 'exclude_topics'
                    request_stored_topics=self.replay_only,
                    topic_filter=self.topic_filter,
                    storage=self.s3_storage,
                    # the selected scenes are replayed completely or not at all, rather than skipping
                    # the rosbags or samples that cannot be replayed, see the check of 'replay_scenes'
                    require_complete_replay=bool(self.replay_scenes),
                    sampling=self.sampling,
                )
            assert dataset_handler is not None
            try:
                unmatched_topics = self.sampling.check_topics(self.data_publishers)
            except ValueError as error:
                self.get_logger().fatal(f"Invalid sampling parameters: {error}")
                raise SystemExit(1)
            for topic in unmatched_topics:
                self.get_logger().warn(f"The policy of topic '{topic}' in 'sample_topic_policies' matches no published topic")
            write_rosbag_this_pass = self.write_rosbag and not replaying_existing_bags
            # the rosbags are written to a directory of this process, so that the processes sharing the
            # dataset directory keep each other's rosbags in progress; the rosbags left behind incomplete
            # by processes that could not discard them, e.g. ones that were killed, are removed
            self.partial_rosbags_dir = None
            if write_rosbag_this_pass:
                assert self.s3_storage is None, "rosbags in S3 are never written"
                self.partial_rosbags_dir = PartialRosbagsDir(os.path.join(self.bag_root_dir, PARTIAL_ROSBAGS_DIRNAME))
                self.partial_rosbags_dir.remove_abandoned()

            sample_generator = dataset_handler.generate_samples()
            if isinstance(dataset_handler, DatasetAdapter):
                # the messages are stored as the dataset provides them, while the samples are built from them as they are
                # when replaying the rosbags, so that this pass publishes the same samples as the ones replaying them
                self.latched_topics = dataset_handler.latched_topics
                if write_rosbag_this_pass:
                    sample_generator = self._record_samples(sample_generator, resume_from_scene_index)
                sample_generator = build_samples(sample_generator, self.data_publishers, self.sampling, self.latched_topics)

            # create ros publishers for all topic keys in self.data_publishers
            for topic, publisher in self.data_publishers.items():
                if publisher is None:
                    # the type of a topic is declared by the adapter, e.g. of a topic converted from a
                    # recorded rosbag, or else derived from the topic's name
                    msg_type_str = dataset_handler.topic_types.get(topic) or message_type_of_topic(topic)
                    msg_type = message_class(msg_type_str)
                    if msg_type is None:
                        raise RuntimeError(f"Message type '{msg_type_str}' of topic '{topic}' is not installed")

                    # create topic in rosbag
                    self.rosbag_topics[topic] = msg_type_str
                    # create publisher for all topics except /tf_static published by tf_static_broadcaster
                    if topic == "/tf_static":
                        self.data_publishers[topic] = self.tf_static_broadcaster.pub_tf
                    elif topic == "/tf":
                        self.data_publishers[topic] = self.tf_broadcaster.pub_tf
                    else:
                        qos_profile = QoSProfile(
                            reliability=ReliabilityPolicy.RELIABLE,
                            durability=DurabilityPolicy.VOLATILE,
                            history=HistoryPolicy.KEEP_LAST,
                            depth=PUBLISHER_QUEUE_DEPTH,
                        )
                        self.data_publishers[topic] = self.create_publisher(msg_type, topic, qos_profile=qos_profile)
                        self._create_decompressed_publisher(topic, msg_type_str, qos_profile)
                    publisher = self.data_publishers[topic]
                    if publisher is None:
                        raise RuntimeError(f"Failed to create publisher for topic '{topic}'")
                    else:
                        self.get_logger().debug(f"Publishing '{topic}' to '{publisher.topic_name}'")

            if self.wait_for_ack and self.publish_samples:
                self.get_logger().info("Waiting for subscribers to connect to publishers...")
                last_connection_snapshot = None
                while True:
                    all_connected = True
                    connection_snapshot = []
                    for topic, publisher in self.data_publishers.items():
                        assert publisher is not None
                        resolved_topic = publisher.topic_name
                        # compressed messages are also received by the subscribers of their decompressed messages
                        subscriber_names = sorted(
                            {
                                name
                                for topic_publisher in self._publishers_of(topic)
                                for name in self._get_connected_subscriber_names(topic_publisher.topic_name)
                            }
                        )
                        connection_snapshot.append((resolved_topic, tuple(subscriber_names)))
                        if not subscriber_names:
                            all_connected = False
                            self.get_logger().debug(
                                f"Waiting for subscribers to connect to '{resolved_topic}' (0 subscribers connected)"
                            )
                        else:
                            subscribers = ", ".join(f"✓ {name}" for name in subscriber_names)
                            self.get_logger().debug(f"Publisher '{resolved_topic}' connected to: {subscribers}")
                    connection_snapshot_key = tuple(connection_snapshot)
                    if connection_snapshot_key != last_connection_snapshot:
                        self._log_publisher_connection_overview()
                        last_connection_snapshot = connection_snapshot_key
                    if all_connected:
                        break
                    time.sleep(1.0)

            last_scene_id = -1
            scene_count = 0
            prev_clock_ns = None
            # ID of the sample within the playback pass, as used by the request_samples service
            sample_id = -1
            scene_progress = SceneProgress(self.get_logger())

            try:
                for sample_idx, sample in sample_generator:
                    sample_id += 1
                    # blocks while playback waits for a request; samples that are not requested
                    # are not published, but their messages are still written to the rosbag
                    publish_sample = self.playback.await_sample(sample_id)
                    frame_start = time.monotonic()

                    current_clock_ns = clock_to_timestamp_nanos(sample["/clock"])

                    action = "Publishing" if publish_sample else "Skipping"
                    self.get_logger().debug(f"{action} sample {sample_id} (sample {sample_idx} of the dataset)")

                    if sample["scene_id"] != last_scene_id:
                        scene_count += 1
                        # completes the report of the previous scene before the next one is logged
                        scene_progress.finish_scene()
                        self.get_logger().info(f"Processing scene {resume_from_scene_index + scene_count}: {sample['scene_id']}")
                        if self.publish_lanelet2_map and "map_contents" in sample:
                            self._update_map(
                                sample["map_contents"], sample.get("map_origin_lat", 0.0), sample.get("map_origin_lon", 0.0)
                            )

                    if self.publish_samples and publish_sample:
                        # lists the messages of the sample after publishing them, so that subscribers can assign the
                        # messages they receive to the sample by their topic and header
                        sample_info = SampleInfo(sample_id=sample_id, scene_id=sample["scene_id"])
                        sample_info.header.stamp = sample["/clock"].clock
                        # a sample may hold several messages of a topic, which are published in their order
                        for topic in self.data_publishers:
                            for index, msg in enumerate(sample_messages(sample, topic)):
                                for topic_name, published_msg in self._publish(topic, msg, index):
                                    sample_info.topics.append(topic_name)
                                    sample_info.headers.append(getattr(published_msg, "header", Header()))
                        self.sample_info_publisher.publish(sample_info)

                    if self.wait_for_ack and self.publish_samples and publish_sample:
                        self.get_logger().debug("Waiting for all subscribers to acknowledge receipt of message...")
                        publishers = [publisher for topic in self.data_publishers for publisher in self._publishers_of(topic)]
                        all_acknowledged = False
                        while not all_acknowledged:
                            all_acknowledged = True
                            for publisher in [*publishers, self.sample_info_publisher]:
                                if publisher.get_subscription_count() > 0:
                                    all_acknowledged = all_acknowledged and publisher.wait_for_all_acked(Duration(seconds=1.0))
                        self.get_logger().debug("All subscribers acknowledged receipt of message")

                    # reported after the acknowledgement, so that a request is only answered once
                    # its samples have reached all subscribers
                    if publish_sample:
                        self.playback.sample_published(sample_id, sample["scene_id"])
                    if self.publish_samples and publish_sample:
                        scene_progress.sample_published(resume_from_scene_index + scene_count, sample["scene_id"])

                    frame_rate_limited = publish_sample and self.target_frame_rate > 0
                    if frame_rate_limited and prev_clock_ns is not None and last_scene_id == sample["scene_id"]:
                        frame_duration = (current_clock_ns - prev_clock_ns) / 1e9 / self.target_frame_rate
                        elapsed = time.monotonic() - frame_start
                        remaining = frame_duration - elapsed
                        if remaining > 0:
                            time.sleep(remaining)

                    prev_clock_ns = current_clock_ns
                    last_scene_id = sample["scene_id"]
            finally:
                scene_progress.close()
                # discards the rosbag of a scene interrupted by an exception, e.g. by stopping the node
                self._close_rosbag_writer()
                if self.partial_rosbags_dir is not None:
                    self.partial_rosbags_dir.release()
                    self.partial_rosbags_dir = None
            # only a pass that reached the end of the dataset completes a request for all samples; the
            # request of a pass that raised is answered as failed when the error stops the playback
            self.playback.pass_finished()

            # restart from the beginning if loop enabled
            if self.loop:
                self.get_logger().info("Loop mode: Restart publishing from the beginning")
                publishing = True
            else:
                publishing = False

        self.playback.stop()
        self.get_logger().info("Finished publishing all samples")


def main():
    """Main entry point for the autonomy datasets ROS node."""
    rclpy.init()
    node = None
    try:
        node = AutonomyDatasets()
        node.get_logger().info("Shutting down node")
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
