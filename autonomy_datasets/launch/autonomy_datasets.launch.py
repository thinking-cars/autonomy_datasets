#!/usr/bin/env python3

# Copyright Thinking Cars GmbH
# Copyright Institute for Automotive Engineering (ika), RWTH Aachen University
# SPDX-License-Identifier: Apache-2.0

import os

from ament_index_python import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, SetEnvironmentVariable, TimerAction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node, SetParameter


def generate_launch_description():
    """Generate and return the launch description for autonomy_datasets and optional RViz."""

    # 'sample_info' next to the 'request_samples' service, also if the service is remapped
    default_sample_info_topic = PythonExpression(
        ["''.join('", LaunchConfiguration("request_samples"), "'.rpartition('/')[:2]) + 'sample_info'"]
    )
    remappable_topics = [
        DeclareLaunchArgument(
            "request_samples",
            default_value="~/request_samples",
            description="service to request samples to be published",
        ),
        DeclareLaunchArgument(
            "sample_info",
            default_value=default_sample_info_topic,
            description="topic listing the messages of each published sample (next to 'request_samples' by default)",
        ),
    ]
    args = [
        DeclareLaunchArgument(
            "dataset",
            default_value="fzi_aura",
            description="dataset name",
            choices=[
                "custom_rosbags",
                "driving",
                "fzi_aura",
                "nuscenes",
                "nvidia_physicalai_av_dataset",
                "truckscenes",
                "tum_traffic",
                "waymo_open_dataset",
                "zenseact_open_dataset",
            ],
        ),
        DeclareLaunchArgument(
            "config",
            default_value="",
            description="path to a parameter file (inferred from 'dataset' if empty)",
        ),
        DeclareLaunchArgument("name", default_value="datasets", description="node name"),
        DeclareLaunchArgument("namespace", default_value="", description="node namespace"),
        DeclareLaunchArgument(
            "log_level",
            default_value="info",
            description="ROS logging level (debug, info, warn, error, fatal)",
        ),
        DeclareLaunchArgument("use_sim_time", default_value="true", description="use simulation clock"),
        DeclareLaunchArgument("datasets_path", default_value="/datasets"),
        DeclareLaunchArgument(
            "start_paused",
            default_value="false",
            description="start playback paused, publishing samples only when they are requested via the request_samples service",
        ),
        DeclareLaunchArgument(
            "target_frame_rate",
            default_value="1.0",
            description="target frame rate for publishing samples in Hz (0.0 = unlimited)",
        ),
        DeclareLaunchArgument(
            "publish_samples",
            default_value="true",
            description="publish samples to ROS topics",
        ),
        DeclareLaunchArgument("write_rosbag", default_value="true", description="write samples to rosbag"),
        DeclareLaunchArgument(
            "continue",
            default_value="false",
            description="continue writing rosbags of the scenes not stored yet without replaying existing rosbags",
        ),
        DeclareLaunchArgument(
            "overwrite_rosbag",
            default_value="false",
            description="overwrite existing rosbags instead of replaying them",
        ),
        DeclareLaunchArgument(
            "replay_only",
            default_value="false",
            description="only replay existing rosbags, which does not require the raw data of the dataset",
        ),
        DeclareLaunchArgument(
            "replay_scenes",
            default_value="",
            description="comma-separated IDs of the scenes of the split to replay from existing rosbags; all if empty; "
            "implies replay_only:=true",
        ),
        DeclareLaunchArgument(
            "rosbag_s3_url",
            default_value="",
            description="S3 URI of a datasets directory to stream existing rosbags from, e.g. 's3://bucket/datasets'; "
            "implies replay_only:=true",
        ),
        DeclareLaunchArgument(
            "s3_endpoint_url",
            default_value="",
            description="URL of the S3 server to stream rosbags from (environment variable 'AWS_ENDPOINT_URL' if empty)",
        ),
        DeclareLaunchArgument(
            "s3_verify_tls",
            default_value="true",
            description="verify the TLS certificate of the S3 server; 'false' only for one whose certificate "
            "does not verify, e.g. a self-signed one",
        ),
        DeclareLaunchArgument(
            "wait_for_ack",
            default_value="false",
            description="wait for subscriber acknowledgement after publishing",
        ),
        DeclareLaunchArgument(
            "loop",
            default_value="false",
            description="restart from the beginning after publishing all samples",
        ),
        DeclareLaunchArgument(
            "rviz",
            default_value="yes",
            choices=["no", "yes", "only"],
            description="launch rviz for visualization",
        ),
        DeclareLaunchArgument(
            "rviz_config",
            default_value="",
            description="path to an rviz configuration file (inferred from 'dataset' if empty)",
        ),
        DeclareLaunchArgument(
            "rviz_start_delay",
            default_value="2.0",
            description="delay in seconds before starting rviz to let parameter services come up",
        ),
        *remappable_topics,
    ]

    config_dir = os.path.join(get_package_share_directory("autonomy_datasets"), "config")
    params_file = PythonExpression(
        [
            '"',
            LaunchConfiguration("config"),
            '" if "',
            LaunchConfiguration("config"),
            '" else "',
            config_dir,
            "/params_",
            LaunchConfiguration("dataset"),
            '.yml"',
        ]
    )
    rviz_config_file = PythonExpression(
        [
            '"',
            LaunchConfiguration("rviz_config"),
            '" if "',
            LaunchConfiguration("rviz_config"),
            '" else "',
            config_dir,
            "/rviz_",
            LaunchConfiguration("dataset"),
            '.rviz"',
        ]
    )

    nodes = [
        Node(
            package="autonomy_datasets",
            executable="autonomy_datasets",
            namespace=LaunchConfiguration("namespace"),
            name=LaunchConfiguration("name"),
            parameters=[
                params_file,
                {"datasets_path": LaunchConfiguration("datasets_path")},
                {"start_paused": LaunchConfiguration("start_paused")},
                {"target_frame_rate": LaunchConfiguration("target_frame_rate")},
                {"publish_samples": LaunchConfiguration("publish_samples")},
                {"write_rosbag": LaunchConfiguration("write_rosbag")},
                {"continue": LaunchConfiguration("continue")},
                {"overwrite_rosbag": LaunchConfiguration("overwrite_rosbag")},
                {"replay_only": LaunchConfiguration("replay_only")},
                {"replay_scenes": LaunchConfiguration("replay_scenes")},
                {"rosbag_s3_url": LaunchConfiguration("rosbag_s3_url")},
                {"s3_endpoint_url": LaunchConfiguration("s3_endpoint_url")},
                {"s3_verify_tls": LaunchConfiguration("s3_verify_tls")},
                {"wait_for_ack": LaunchConfiguration("wait_for_ack")},
                {"loop": LaunchConfiguration("loop")},
            ],
            arguments=["--ros-args", "--log-level", LaunchConfiguration("log_level")],
            remappings=[(f"~/{la.name}", LaunchConfiguration(la.name)) for la in remappable_topics],
            output="screen",
            condition=IfCondition(PythonExpression(["'", LaunchConfiguration("rviz"), "' != 'only'"])),
        ),
        TimerAction(
            period=LaunchConfiguration("rviz_start_delay"),
            actions=[
                ExecuteProcess(
                    cmd=[
                        "rviz2",
                        "--display-config",
                        rviz_config_file,
                        "--ros-args",
                        "--log-level",
                        LaunchConfiguration("log_level"),
                        "-p",
                        "use_sim_time:=" + str(bool(LaunchConfiguration("use_sim_time"))),
                    ],
                    output={"both": "log"},
                )
            ],
            condition=IfCondition(
                PythonExpression(
                    [
                        "'",
                        LaunchConfiguration("rviz"),
                        "' == 'yes' or '",
                        LaunchConfiguration("rviz"),
                        "' == 'only'",
                    ]
                )
            ),
        ),
    ]

    return LaunchDescription(
        [
            *args,
            SetParameter("use_sim_time", LaunchConfiguration("use_sim_time")),
            # disable xet [https://github.com/huggingface/hf_transfer/issues/30#issuecomment-2878604131]
            SetEnvironmentVariable(name="HF_HUB_DISABLE_XET", value="1"),
            *nodes,
        ]
    )
