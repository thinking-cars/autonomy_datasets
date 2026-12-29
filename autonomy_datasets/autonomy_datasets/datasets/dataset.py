# Copyright Thinking Cars GmbH
# SPDX-License-Identifier: Apache-2.0

from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Set, Tuple

from autonomy_datasets.datasets.meta_info import meta_info_topic
from autonomy_datasets.datasets.utils import clock_to_timestamp_nanos

#: Fields of a sample that hold metadata of its scene instead of messages of a topic
SCENE_METADATA_FIELDS = ("scene_id", "map_contents", "map_origin_lat", "map_origin_lon")

#: Field holding the time in nanoseconds of data recorded between the samples of a dataset
TIMESTAMP_FIELD = "timestamp_ns"


def add_sample_message(sample: Dict[str, Any], topic: str, message: Any) -> None:
    """Adds a message of a topic to a sample, collecting several messages of the same topic in a list.

    A sample usually holds one message per topic. It holds several if a topic is published faster
    than samples are taken, e.g. an IMU recorded in a rosbag, which are published in the order
    they were added.
    """
    if topic not in sample:
        sample[topic] = message
    elif isinstance(sample[topic], list):
        sample[topic].append(message)
    else:
        sample[topic] = [sample[topic], message]


def sample_messages(sample: Dict[str, Any], topic: str) -> List[Any]:
    """Returns the messages of a topic held by a sample in the order they are published, see :func:`add_sample_message`."""
    if topic not in sample:
        return []
    messages = sample[topic]
    return messages if isinstance(messages, list) else [messages]


def sample_metadata(sample: Dict[str, Any]) -> Dict[str, Any]:
    """Returns the fields of a sample that hold metadata of its scene, e.g. the scene ID."""
    return {field: sample[field] for field in SCENE_METADATA_FIELDS if field in sample}


def sample_timestamp_ns(sample: Dict[str, Any]) -> int:
    """Returns the time in nanoseconds of the messages held by a sample, or by data recorded between samples.

    This is the time the messages are stored at in a rosbag, see :meth:`DatasetAdapter.generate_samples`.
    """
    return clock_to_timestamp_nanos(sample["/clock"]) if "/clock" in sample else sample[TIMESTAMP_FIELD]


class DatasetAdapter(ABC):
    """Abstract base class for dataset adapters that convert datasets to ROS 2 messages.

    Subclasses declare the version of their ROS conversion via the class attributes
    :attr:`VERSION` and :attr:`RELEASE_NOTES`. They are class attributes so that the version
    can be resolved before an adapter is instantiated, which is required to locate the
    version-specific rosbag directory of a dataset.
    """

    #: Version of the ROS conversion implemented by the adapter.
    VERSION: str = "0.0.0"

    #: Mapping of version strings to their release notes.
    RELEASE_NOTES: Dict[str, str] = {}

    #: Whether the dataset provides samples, i.e. sets of messages belonging together, instead of
    #: only messages recorded independently of each other, see :meth:`generate_samples`.
    PROVIDES_SAMPLES: bool = True

    def __init__(
        self,
        data_publishers: Dict[str, Any],
        topic_filter: Optional[Callable[[str], bool]] = None,
        stored_scene_ids: Optional[Iterable[str]] = None,
    ) -> None:
        """Initialize the dataset adapter metadata and publisher mapping.

        Args:
            data_publishers: Mapping of topic names to publisher instances.
            topic_filter: Returns whether a topic the adapter provides is published, e.g. a
                :class:`~autonomy_datasets.datasets.topic_filter.TopicFilter`; all topics are
                published if not given.
            stored_scene_ids: IDs of the scenes whose rosbags are already stored, which are
                skipped when generating samples, see :meth:`is_scene_stored`.
        """
        self.data_publishers = data_publishers
        self.topic_filter = topic_filter if topic_filter is not None else (lambda topic: True)
        self.stored_scene_ids = frozenset(stored_scene_ids or ())
        self.version = self.VERSION
        self.release_notes = self.RELEASE_NOTES
        # message type of each registered topic whose type is declared by the adapter, e.g.
        # 'sensor_msgs/msg/Imu'; the type of the other topics is derived from their names
        self.topic_types: Dict[str, str] = {}
        # registered topics that were recorded from latched publishers, i.e. ones offering 'transient
        # local' durability, whose messages are valid until they are replaced
        self.latched_topics: Set[str] = set()

    def register_topic(self, topic: str, message_type: Optional[str] = None) -> bool:
        """Registers a topic the adapter provides for publishing, unless the topic filter rejects it.

        The publisher of a registered topic is created by the node; the adapter adds messages to
        its samples only for the topics it has registered, and skips loading the data of the
        others where possible.

        Args:
            topic: Name of the topic.
            message_type: Message type of the topic, e.g. 'sensor_msgs/msg/Imu'; derived from the
                topic's name if not given, which requires the name to follow the naming scheme of
                the datasets, e.g. 'camera_01/image_raw'.

        Returns:
            Whether the topic is published.
        """
        if not self.topic_filter(topic):
            return False
        self.data_publishers.setdefault(topic, None)
        if message_type is not None:
            self.topic_types[topic] = message_type
        return True

    def register_topics(self, topics: Iterable[str]) -> bool:
        """Registers several topics for publishing, see :meth:`register_topic`.

        Returns:
            Whether any of the topics is published.
        """
        # every topic is registered before checking whether any is published, which a generator
        # passed to any() would stop doing at the first published topic
        registered = [self.register_topic(topic) for topic in topics]
        return any(registered)

    def register_object_list(self, object_list_topic: str) -> bool:
        """Registers an object list topic and its meta information topic, see :meth:`register_topic`.

        Returns:
            Whether the object list or its meta information is published.
        """
        return self.register_topics([object_list_topic, meta_info_topic(object_list_topic)])

    def is_scene_stored(self, scene_id: str) -> bool:
        """Returns whether the rosbag of a scene is already stored, so that its samples are not generated again.

        Scenes are identified by the scene ID of their samples rather than by their position in the
        dataset, as the scenes an adapter selects depend on its configuration, e.g. on the published
        topics. Adapters check a scene before loading its data.
        """
        return str(scene_id) in self.stored_scene_ids

    def publishes(self, topic: str) -> bool:
        """Returns whether a topic has been registered for publishing."""
        return topic in self.data_publishers

    @abstractmethod
    def generate_samples(self) -> Iterator[Tuple[int, Dict[str, Any]]]:
        """Generate samples from the dataset as ROS messages.

        A sample holds the topics it carries data for; a topic a sample leaves out is neither
        published nor written to the rosbag for that sample. A topic maps to a message, or to a
        list of messages if the sample holds several messages of the topic, see
        :func:`add_sample_message`.

        The messages of a sample are written to the rosbag at the time of its ``/clock`` message,
        which marks a sample of the dataset. A dataset providing a topic at a higher rate than its
        samples, e.g. the ego data between two lidar scans, yields the messages recorded between two
        samples at their own times: a dict without ``/clock``, but with the time of its messages as
        ``timestamp_ns``, see :func:`sample_timestamp_ns`. They are part of the next sample by default,
        while replaying the rosbags can build other samples from the same messages, see
        :mod:`~autonomy_datasets.datasets.rosbag.sampling`. Samples and the data between them are
        yielded in the order of their times.

        Yields:
            Tuples of (sample_index, sample_dict) where sample_dict maps
            topic names to ROS messages.
        """
        pass
