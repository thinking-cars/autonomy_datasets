# Copyright Thinking Cars GmbH
# SPDX-License-Identifier: Apache-2.0

from functools import lru_cache
from typing import Optional

from builtin_interfaces.msg import Time
from rclpy.impl.rcutils_logger import RcutilsLogger
from rclpy.logging import get_logger
from rosgraph_msgs.msg import Clock
from rosidl_runtime_py.utilities import get_message


class DatasetLogger:
    """Logger of a dataset module, named as a child of the node's logger, e.g. 'datasets.rosbag'.

    Dataset modules create their logger at import time, before the node and therefore the name of
    its logger are known, so the name is resolved whenever a message is logged.
    """

    #: Name of the parent logger, set to the name of the node's logger once the node is created
    parent_name = "autonomy_datasets"

    def __init__(self, name: str):
        """Constructor

        Args:
            name (str): name of the logger below the parent logger
        """
        self._name = name
        # one logger per resolved name, as rclpy rejects a call site whose logger name changes
        self._loggers: dict[str, RcutilsLogger] = {}

    def __getattr__(self, attribute: str):
        """Forward attribute access, e.g. the logging methods, to the logger of the resolved name."""
        name = f"{DatasetLogger.parent_name}.{self._name}"
        if name not in self._loggers:
            self._loggers[name] = get_logger(name)
        return getattr(self._loggers[name], attribute)


@lru_cache(maxsize=None)
def message_class(message_type: str) -> Optional[type]:
    """Returns the Python class of a ROS message type, e.g. of 'sensor_msgs/msg/Image'.

    Args:
        message_type: Name of the message type as stored in rosbags, i.e. '<package>/msg/<type>'.

    Returns:
        The class of the message type, or None if its package is not installed, e.g. the package of
        a custom message type recorded in a rosbag.
    """
    try:
        return get_message(message_type)
    except (AttributeError, ImportError, ValueError):
        return None


def timestamp_micros_to_clock(timestamp_micros: int) -> Clock:
    """Convert microsecond timestamp to ROS Clock message."""
    timestamp_micros = max(0, timestamp_micros)
    sec = int(timestamp_micros // 1_000_000)
    nanosec = int((timestamp_micros % 1_000_000) * 1_000)
    return Clock(clock=Time(sec=sec, nanosec=nanosec))


def timestamp_nanos_to_clock(timestamp_nanos: int) -> Clock:
    """Convert nanosecond timestamp to ROS Clock message."""
    return Clock(clock=Time(sec=timestamp_nanos // 1_000_000_000, nanosec=timestamp_nanos % 1_000_000_000))


def clock_to_timestamp_nanos(clock: Clock) -> int:
    """Convert ROS Clock message to nanosecond timestamp."""
    return clock.clock.sec * 1_000_000_000 + clock.clock.nanosec
