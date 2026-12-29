# Copyright Thinking Cars GmbH
# SPDX-License-Identifier: Apache-2.0

"""Adapter generating a dataset from arbitrary rosbags, e.g. recorded with a vehicle or in simulation.

The recorded topics are converted with their names and message types, unless they are remapped, so
that any message type installed in the environment is supported. Images and point clouds recorded
compressed, e.g. by image_transport on '/camera/image/compressed' or by point_cloud_transport on
'/lidar/points/cloudini', are converted as recorded too, as they take a fraction of the size of raw
ones; the node also publishes them decompressed, see :mod:`compression`. Each rosbag is split into
scenes of a fixed duration, which are stored as rosbags like the scenes of any other dataset.

All messages are converted at the times they were received, so that the stored rosbags hold every
topic at its recorded rate. A recording provides no samples: they are built from the stored messages
when these are published, e.g. at a fixed period or for each message of a reference topic, see
:mod:`~autonomy_datasets.datasets.rosbag.sampling`.
"""

import os
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Set, Tuple

import rosbag2_py
from autonomy_datasets.datasets.dataset import DatasetAdapter, TIMESTAMP_FIELD
from autonomy_datasets.datasets.rosbag.rosbag import get_rosbag_root_dir, is_latched
from autonomy_datasets.datasets.utils import clock_to_timestamp_nanos, DatasetLogger, message_class
from geometry_msgs.msg import TransformStamped
from rclpy.serialization import deserialize_message
from rosgraph_msgs.msg import Clock
from tf2_msgs.msg import TFMessage

LOGGER = DatasetLogger("custom_rosbags")

#: Split converting all rosbags found in the dataset directory
SPLIT_ALL = "all"

# File a rosbag directory holds its metadata in
_ROSBAG_METADATA_FILENAME = "metadata.yaml"

# Extensions of the storage files that are converted as rosbags of their own if they are not part
# of a rosbag directory, e.g. of a recording that was interrupted before its metadata was written
_ROSBAG_FILE_EXTENSIONS = (".mcap", ".db3")

_CLOCK_TOPIC = "/clock"
_CLOCK_TYPE = "rosgraph_msgs/msg/Clock"
_TF_STATIC_TOPIC = "/tf_static"
_TF_MESSAGE_TYPE = "tf2_msgs/msg/TFMessage"

# Recorded topics that are not converted: the node publishes '/clock' itself, stamped with the samples,
# and every ROS node, including the one publishing the dataset, publishes '/rosout' and
# '/parameter_events', so that recorded messages would mix with the node's own ones
_NOT_CONVERTED_TOPICS = frozenset({_CLOCK_TOPIC, "/rosout", "/parameter_events"})

# Topics the node publishes with a fixed message type
_RESERVED_TOPIC_TYPES = {"/tf": _TF_MESSAGE_TYPE, _TF_STATIC_TOPIC: _TF_MESSAGE_TYPE}

_NANOSECONDS_PER_SECOND = 1_000_000_000


@dataclass
class InputRosbag:
    """Rosbag to convert, with the recorded topics converted from it."""

    #: Path of the rosbag directory or storage file
    path: str
    #: Name of the rosbag, from which the IDs of its scenes are derived
    name: str
    #: Topic each converted recorded topic is published on
    output_topics: Dict[str, str] = field(default_factory=dict)
    #: Message type of each converted recorded topic, as recorded
    topic_types: Dict[str, str] = field(default_factory=dict)
    #: Converted recorded topics whose publishers were latched, i.e. offered 'transient local' durability
    latched_topics: Set[str] = field(default_factory=set)
    #: Number of messages of each converted recorded topic according to the rosbag's metadata
    message_counts: Dict[str, int] = field(default_factory=dict)
    #: Whether the messages are timed by the '/clock' topic recorded in the rosbag
    timed_by_clock: bool = False


class CustomRosbagsAdapter(DatasetAdapter):
    """Convert the messages of arbitrary rosbags at the times they were received, split into scenes."""

    VERSION = "1.1.0"
    RELEASE_NOTES = {
        "1.0.0": "Initial integration of arbitrary rosbags into Autonomy.Datasets",
        "1.1.0": "Store all messages at the times they were received instead of the times of samples",
    }

    PROVIDES_SAMPLES = False

    def __init__(
        self,
        data_publishers: Dict[str, Any],
        dataset_root_dir: str,
        split: str = SPLIT_ALL,
        rosbag_duration_seconds: float = 20.0,
        use_recorded_clock: bool = True,
        topic_remappings: Iterable[str] = (),
        stored_scene_ids: Optional[Iterable[str]] = None,
        topic_filter: Optional[Callable[[str], bool]] = None,
    ) -> None:
        """Find the rosbags to convert and register the recorded topics that are converted.

        Args:
            data_publishers: Mapping of topic names to publisher instances.
            dataset_root_dir: Dataset directory holding the rosbags to convert.
            split: Subdirectory of the dataset directory holding the rosbags to convert, or ``all``
                to convert all rosbags of the dataset directory, see :func:`find_input_rosbags`.
            rosbag_duration_seconds: Duration of the scenes each rosbag is split into, or 0 to
                convert each rosbag into a single scene.
            use_recorded_clock: Whether to time the messages by the '/clock' topic of a rosbag
                recording one, e.g. in simulation, instead of by their receive timestamps.
            topic_remappings: Rules of the form ``<recorded topic>:=<published topic>`` to publish
                recorded topics on other topics, e.g. on the topics of the datasets' naming scheme.
            stored_scene_ids: IDs of the scenes whose rosbags are already stored, which are skipped.
            topic_filter: Returns whether a topic is published, applied to the published names of
                the recorded topics.

        Raises:
            ValueError: If a parameter is invalid, or no recorded topic is converted.
            FileNotFoundError: If no rosbag to convert is found.
        """
        super().__init__(data_publishers=data_publishers, topic_filter=topic_filter, stored_scene_ids=stored_scene_ids)
        if rosbag_duration_seconds < 0:
            raise ValueError(f"Rosbag duration must not be negative, got {rosbag_duration_seconds} s")
        self.scene_duration_ns = round(rosbag_duration_seconds * _NANOSECONDS_PER_SECOND)
        self.use_recorded_clock = use_recorded_clock
        remappings = parse_topic_remappings(topic_remappings)

        input_rosbags = find_input_rosbags(dataset_root_dir, split)
        if not input_rosbags:
            raise FileNotFoundError(f"No rosbag to convert found for split '{split}' in '{dataset_root_dir}'")
        LOGGER.info(f"Found {len(input_rosbags)} rosbag(s) to convert for split '{split}' in '{dataset_root_dir}'")

        self.input_rosbags: List[InputRosbag] = []
        # recorded topics that are not converted, by the reason they are not
        unsupported_topics: Dict[str, Set[str]] = {}
        filtered_topics: Set[str] = set()
        remapped_topics: Set[str] = set()
        for path, name in input_rosbags:
            try:
                metadata = _read_metadata(path)
            except RuntimeError as error:
                LOGGER.warn(f"Skipping rosbag '{path}', which cannot be opened: {error}")
                continue
            rosbag = self._register_rosbag(path, name, metadata, remappings, unsupported_topics, filtered_topics)
            remapped_topics.update(topic for topic in _recorded_topics(metadata) if topic in remappings)
            if rosbag.output_topics:
                self.input_rosbags.append(rosbag)
            else:
                LOGGER.warn(f"Skipping rosbag '{path}', as none of its recorded topics is converted")

        for topic in sorted(set(remappings) - remapped_topics):
            LOGGER.warn(f"Topic remapping '{topic}:={remappings[topic]}' matches no recorded topic")
        if filtered_topics:
            LOGGER.info(f"Not converting recorded topics excluded by the topic filter: {', '.join(sorted(filtered_topics))}")
        if unsupported_topics:
            unsupported = (
                f"{message_type} ({', '.join(sorted(topics))})" for message_type, topics in sorted(unsupported_topics.items())
            )
            LOGGER.warn(f"Not converting recorded topics whose message types are not installed: {'; '.join(unsupported)}")
        if not self.input_rosbags:
            raise ValueError(
                f"None of the recorded topics of the {len(input_rosbags)} rosbag(s) is converted; "
                "check 'include_topics' and 'exclude_topics', and whether their message types are installed"
            )
        converted_topics = {topic for rosbag in self.input_rosbags for topic in rosbag.output_topics.values()}
        LOGGER.info(f"Converting {len(converted_topics)} topic(s) of {len(self.input_rosbags)} rosbag(s)")

    def _register_rosbag(
        self,
        path: str,
        name: str,
        metadata: rosbag2_py.BagMetadata,
        remappings: Dict[str, str],
        unsupported_topics: Dict[str, Set[str]],
        filtered_topics: Set[str],
    ) -> InputRosbag:
        """Registers the recorded topics of a rosbag that are converted.

        Args:
            path: Path of the rosbag.
            name: Name of the rosbag.
            metadata: Metadata of the rosbag.
            remappings: Topic each remapped recorded topic is published on.
            unsupported_topics: Recorded topics whose message types are not installed, by their
                type, extended by the ones of the rosbag.
            filtered_topics: Topics excluded by the topic filter, extended by the ones of the rosbag.

        Returns:
            The rosbag with the recorded topics converted from it.
        """
        rosbag = InputRosbag(path=path, name=name)
        recorded_topics = {
            topic_information.topic_metadata.name: topic_information for topic_information in metadata.topics_with_message_count
        }
        for recorded_topic, topic_information in recorded_topics.items():
            topic_metadata = topic_information.topic_metadata
            message_type = topic_metadata.type
            if recorded_topic == _CLOCK_TOPIC:
                rosbag.timed_by_clock = (
                    self.use_recorded_clock and message_type == _CLOCK_TYPE and topic_information.message_count > 0
                )
            if recorded_topic in _NOT_CONVERTED_TOPICS:
                continue
            output_topic = remappings.get(recorded_topic, recorded_topic)
            if not self.topic_filter(output_topic):
                filtered_topics.add(output_topic)
                continue
            if message_class(message_type) is None:
                unsupported_topics.setdefault(message_type, set()).add(recorded_topic)
                continue
            # the topics of all rosbags are published with the type they were registered with first
            registered_type = self.topic_types.get(output_topic, _RESERVED_TOPIC_TYPES.get(output_topic))
            if registered_type is not None and registered_type != message_type:
                LOGGER.warn(
                    f"Not converting topic '{recorded_topic}' of rosbag '{path}', as its message type '{message_type}' "
                    f"differs from the type '{registered_type}' of the topic '{output_topic}' it is published on"
                )
                continue
            self.register_topic(output_topic, message_type)
            rosbag.output_topics[recorded_topic] = output_topic
            rosbag.topic_types[recorded_topic] = message_type
            rosbag.message_counts[recorded_topic] = topic_information.message_count
            if is_latched(topic_metadata):
                rosbag.latched_topics.add(recorded_topic)
                self.latched_topics.add(output_topic)
        return rosbag

    def generate_samples(self) -> Iterator[Tuple[int, Dict[str, Any]]]:
        """Yield the recorded messages of all scenes that are not stored yet at the times they were received.

        No sample is marked by a '/clock' message, as the samples are only built from the messages when
        these are published.
        """
        index = 0
        for rosbag_index, rosbag in enumerate(self.input_rosbags, 1):
            LOGGER.info(f"Converting rosbag {rosbag_index}/{len(self.input_rosbags)}: '{rosbag.path}'")
            for recorded in self._recorded_messages(rosbag):
                index += 1
                yield index, recorded

    def _recorded_messages(self, rosbag: InputRosbag) -> Iterator[Dict[str, Any]]:
        """Yields the messages of the scenes of a rosbag that are not stored yet, each with its scene and time.

        Latched topics are published once by their publishers, e.g. at the start of a recording,
        and received by every subscriber that connects later. So that every scene is complete on
        its own, the latest message of every latched topic is repeated at the start of every scene.
        The static transforms recorded so far are merged into a single '/tf_static' message, as for
        the other datasets, as they are usually published by several broadcasters.
        """
        message_classes = {topic: message_class(message_type) for topic, message_type in rosbag.topic_types.items()}
        # static transforms recorded so far by their child frame
        static_transforms: Dict[str, TransformStamped] = {}
        # latest message of each latched topic, which is repeated at the start of each scene
        latched_messages: Dict[str, Any] = {}
        # latest time of the recorded clock, if the messages are timed by it, or of the messages received so far
        time_ns: Optional[int] = None
        clock_ran_backwards = False
        # start of the first scene, and index of the current scene by its duration since then; scenes are
        # numbered consecutively, even if no message is recorded for a scene duration
        start_ns: Optional[int] = None
        scene_index = -1
        scene_number = 0
        scene_id = ""
        scene_stored = False
        read_counts: Counter = Counter()
        skipped_count = 0

        read_topics = set(rosbag.output_topics) | ({_CLOCK_TOPIC} if rosbag.timed_by_clock else set())
        for recorded_topic, data, receive_ns in _read_messages(rosbag.path, read_topics):
            read_counts[recorded_topic] += 1
            if recorded_topic == _CLOCK_TOPIC:
                recorded_clock_ns = clock_to_timestamp_nanos(deserialize_message(data, Clock))
                # a clock running backwards, e.g. as a simulation is reset, is held, so that messages keep their order
                clock_ran_backwards = clock_ran_backwards or (time_ns is not None and recorded_clock_ns < time_ns)
                time_ns = recorded_clock_ns if time_ns is None else max(time_ns, recorded_clock_ns)
                continue
            if not rosbag.timed_by_clock:
                # messages are read by their receive times, except for a truncated rosbag, whose messages are read in the
                # order they were stored in
                time_ns = receive_ns if time_ns is None else max(time_ns, receive_ns)

            output_topic = rosbag.output_topics[recorded_topic]
            # static transforms are also merged if they were not recorded from a latched publisher
            latched = recorded_topic in rosbag.latched_topics or output_topic == _TF_STATIC_TOPIC
            if time_ns is not None:
                if start_ns is None:
                    start_ns = time_ns // _NANOSECONDS_PER_SECOND * _NANOSECONDS_PER_SECOND
                message_scene_index = self._scene_index(time_ns - start_ns)
                if message_scene_index != scene_index:
                    scene_index = message_scene_index
                    scene_number += 1
                    scene_id = f"{rosbag.name}-{scene_number:05d}"
                    scene_stored = self.is_scene_stored(scene_id)
                    if latched_messages and not scene_stored:
                        yield {"scene_id": scene_id, TIMESTAMP_FIELD: time_ns, **latched_messages}
            elif not latched:
                # recorded before the first clock message, so that the message has no time; latched topics are
                # still published at the start of the first scene
                skipped_count += 1
                continue
            if scene_stored and not latched:
                # the messages of stored scenes are not deserialized, as they are not published
                continue

            message = deserialize_message(data, message_classes[recorded_topic])
            if output_topic == _TF_STATIC_TOPIC:
                static_transforms.update({transform.child_frame_id: transform for transform in message.transforms})
                message = TFMessage(transforms=list(static_transforms.values()))
            if latched:
                latched_messages[output_topic] = message
            if time_ns is not None and not scene_stored:
                yield {"scene_id": scene_id, TIMESTAMP_FIELD: time_ns, output_topic: message}

        if skipped_count:
            LOGGER.info(f"Skipped {skipped_count} message(s) of rosbag '{rosbag.path}' recorded before its first clock message")
        if clock_ran_backwards:
            LOGGER.warn(
                f"The clock recorded in rosbag '{rosbag.path}' ran backwards, e.g. as a simulation was reset; "
                "the messages recorded until it caught up again are published with the latest clock time"
            )
        expected_count = sum(rosbag.message_counts.values())
        read_count = sum(read_counts[topic] for topic in rosbag.output_topics)
        if read_count < expected_count:
            LOGGER.warn(
                f"Reading rosbag '{rosbag.path}' ended after {read_count} of the {expected_count} messages of the "
                "converted topics its metadata lists; the rosbag may be truncated, e.g. as it was copied incompletely"
            )

    def _scene_index(self, elapsed_ns: int) -> int:
        """Returns the index of the scene a message belongs to.

        Scenes start at full seconds and include their end, like the periods of samples include theirs,
        so that no sample of a period dividing a second is split between two scenes.

        Args:
            elapsed_ns: Time of the message since the start of the first scene.
        """
        if not self.scene_duration_ns:
            return 0
        return max(0, (elapsed_ns - 1) // self.scene_duration_ns)


def find_input_rosbags(dataset_root_dir: str, split: str) -> List[Tuple[str, str]]:
    """Returns the rosbags to convert of a split, with the names the IDs of their scenes are derived from.

    A rosbag is a directory holding a ``metadata.yaml``, or an MCAP or SQLite storage file that is
    not part of such a directory. Rosbags are searched recursively, following symbolic links, so
    that recordings stored elsewhere can be linked into the dataset directory; the directory of the
    converted rosbags is not searched. A rosbag is named after its path relative to the searched
    directory, with path separators replaced by underscores.

    Args:
        dataset_root_dir: Dataset directory.
        split: Subdirectory of the dataset directory to search, or ``all`` to search the whole
            dataset directory.

    Returns:
        Path and name of each rosbag, sorted by path.

    Raises:
        ValueError: If the split names no subdirectory of the dataset directory.
        FileNotFoundError: If the directory to search does not exist.
    """
    converted_rosbags_dir = os.path.realpath(get_rosbag_root_dir(dataset_root_dir))
    if split == SPLIT_ALL:
        search_dir = dataset_root_dir
    elif not split or split in (os.curdir, os.pardir) or os.sep in split:
        raise ValueError(f"Invalid split '{split}', expected '{SPLIT_ALL}' or the name of a subdirectory of '{dataset_root_dir}'")
    else:
        search_dir = os.path.join(dataset_root_dir, split)
    if os.path.realpath(search_dir) == converted_rosbags_dir:
        raise ValueError(f"Invalid split '{split}', which names the directory of the converted rosbags")
    if not os.path.isdir(search_dir):
        raise FileNotFoundError(f"Directory of the rosbags to convert not found: {search_dir}")

    rosbag_paths = []
    for current_dir, dirnames, filenames in os.walk(search_dir, followlinks=True):
        if _ROSBAG_METADATA_FILENAME in filenames:
            rosbag_paths.append(current_dir)
            dirnames.clear()
            continue
        dirnames[:] = [
            dirname for dirname in dirnames if os.path.realpath(os.path.join(current_dir, dirname)) != converted_rosbags_dir
        ]
        storage_files = [filename for filename in filenames if filename.endswith(_ROSBAG_FILE_EXTENSIONS)]
        rosbag_paths.extend(os.path.join(current_dir, filename) for filename in storage_files)
    return [(path, _rosbag_name(path, search_dir)) for path in sorted(rosbag_paths)]


def _rosbag_name(rosbag_path: str, search_dir: str) -> str:
    """Returns the name of a rosbag, i.e. its path relative to the searched directory without the extension of a storage file."""
    relative_path = os.path.relpath(rosbag_path, search_dir)
    if relative_path == os.curdir:
        # the searched directory is a rosbag itself
        relative_path = os.path.basename(os.path.abspath(rosbag_path))
    elif os.path.isfile(rosbag_path):
        relative_path = os.path.splitext(relative_path)[0]
    return relative_path.replace(os.sep, "_")


def parse_topic_remappings(remappings: Iterable[str]) -> Dict[str, str]:
    """Returns the topic each remapped recorded topic is published on, by rules of the form ``<recorded>:=<published>``.

    Recorded topics are absolute, so a leading slash is added to a recorded topic lacking one. A
    published topic may be relative, e.g. ``ego_data``, to be published in the namespace of the node
    like the topics of the other datasets. Empty rules are ignored, as ROS ignores empty lists in
    parameter files.

    Raises:
        ValueError: If a rule is malformed, remaps a topic more than once, or remaps to '/clock'.
    """
    output_topics: Dict[str, str] = {}
    for rule in remappings:
        if not rule.strip():
            continue
        recorded_topic, separator, output_topic = (part.strip() for part in rule.partition(":="))
        if not separator or not recorded_topic.strip("/") or not output_topic.strip("/"):
            raise ValueError(f"Invalid topic remapping '{rule}', expected '<recorded topic>:=<published topic>'")
        if output_topic.strip("/") == _CLOCK_TOPIC.strip("/"):
            raise ValueError(f"Invalid topic remapping '{rule}', as '{_CLOCK_TOPIC}' is published from the sample timestamps")
        recorded_topic = "/" + recorded_topic.lstrip("/")
        if recorded_topic in output_topics:
            raise ValueError(f"Recorded topic '{recorded_topic}' is remapped more than once")
        output_topics[recorded_topic] = output_topic
    return output_topics


def _recorded_topics(metadata: rosbag2_py.BagMetadata) -> List[str]:
    """Returns the names of the topics recorded in a rosbag."""
    return [topic_information.topic_metadata.name for topic_information in metadata.topics_with_message_count]


def _open_rosbag(path: str) -> rosbag2_py.SequentialReader:
    """Opens a rosbag of any storage for reading its messages as they are serialized."""
    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=path, storage_id=""),
        rosbag2_py.ConverterOptions(input_serialization_format="", output_serialization_format=""),
    )
    return reader


def _read_metadata(path: str) -> rosbag2_py.BagMetadata:
    """Returns the metadata of a rosbag, which is read from its storage if it has no metadata file."""
    reader = _open_rosbag(path)
    try:
        return reader.get_metadata()
    finally:
        del reader


def _read_messages(path: str, topics: Iterable[str]) -> Iterator[Tuple[str, bytes, int]]:
    """Yields (topic, serialized message, receive timestamp) of the messages of the given topics of a rosbag.

    Reading ends at data that cannot be read, e.g. of a truncated rosbag, after which the messages
    read so far are converted.
    """
    reader = _open_rosbag(path)
    try:
        reader.set_filter(rosbag2_py.StorageFilter(topics=sorted(topics)))
        while reader.has_next():
            yield reader.read_next()
    except RuntimeError as error:
        LOGGER.warn(f"Reading rosbag '{path}' failed ({error}); converting the messages read so far")
    finally:
        del reader
