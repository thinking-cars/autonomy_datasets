# Copyright Thinking Cars GmbH
# SPDX-License-Identifier: Apache-2.0

"""Building of samples from the messages of a dataset while its rosbags are replayed.

Rosbags store the messages of a dataset at the times they were recorded at, each topic at the rate
the dataset provides it at. Which of them form a sample is only decided when they are published,
so that the same rosbags are replayed as different samples without generating them again:

- A *trigger* decides when a sample is taken: whenever the dataset itself provides a sample, at a
  fixed period, or for each message of a reference topic.
- A *policy* per topic decides which of its messages a sample holds: all messages since the previous
  sample, the latest message or the last n messages, optionally up to a maximum age.

The pass generating the rosbags publishes its samples while writing the messages to the rosbags. It
builds them alike, see :func:`build_samples`, so that a sample has the same ID and the same messages
in every pass.
"""

import itertools
import math
from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, Iterable, Iterator, List, Optional, Tuple

import yaml
from autonomy_datasets.datasets.dataset import add_sample_message, sample_messages, sample_metadata, sample_timestamp_ns
from autonomy_datasets.datasets.utils import DatasetLogger, timestamp_nanos_to_clock

LOGGER = DatasetLogger("sampling")

#: Takes the samples the dataset provides, each of which is marked by a '/clock' message
TRIGGER_DATASET = "dataset"
#: Takes a sample at every multiple of a fixed period
TRIGGER_PERIOD = "period"
#: Takes a sample for each message of a reference topic
TRIGGER_REFERENCE_TOPIC = "reference_topic"

_TRIGGERS = (TRIGGER_DATASET, TRIGGER_PERIOD, TRIGGER_REFERENCE_TOPIC)

_CLOCK_TOPIC = "/clock"
_TF_TOPIC = "/tf"
_TF_STATIC_TOPIC = "/tf_static"

_NANOSECONDS_PER_SECOND = 1_000_000_000


@dataclass(frozen=True)
class TopicPolicy:
    """Selects the messages of a topic a sample holds."""

    #: 'all' messages since the previous sample, the 'latest' message, or the 'last_n' messages
    mode: str = "all"
    #: Number of messages of the mode 'last_n'
    n: int = 1
    #: Age in seconds, relative to the stamp of the sample, beyond which a message is left out
    max_age: Optional[float] = None

    def __post_init__(self):
        """Reject unknown modes, invalid message counts and invalid ages."""
        if self.mode not in ("all", "latest", "last_n"):
            raise ValueError(f"Unknown topic policy mode '{self.mode}', expected 'all', 'latest' or 'last_n'")
        if isinstance(self.n, bool) or not isinstance(self.n, int) or self.n < 1:
            raise ValueError("Topic policy 'n' must be a positive integer")
        if self.max_age is not None and (
            isinstance(self.max_age, bool)
            or not isinstance(self.max_age, (int, float))
            or not math.isfinite(self.max_age)
            or self.max_age < 0
        ):
            raise ValueError("Topic policy 'max_age' must be a finite nonnegative number or null")

    @property
    def retains_messages(self) -> bool:
        """Returns whether messages are kept for later samples, instead of being part of a single one."""
        return self.mode != "all"

    @property
    def history_length(self) -> Optional[int]:
        """Returns the number of messages kept of a topic, or None if it is not limited."""
        return {"all": None, "latest": 1, "last_n": self.n}[self.mode]


_ALL_MESSAGES = TopicPolicy(mode="all")
_LATEST_MESSAGE = TopicPolicy(mode="latest")


def _normalized(topic: str) -> str:
    """Returns a topic name with a leading slash, as policies name relative and absolute topics alike."""
    return "/" + topic.lstrip("/")


def parse_topic_policies(configuration: str) -> Tuple[TopicPolicy, Dict[str, TopicPolicy]]:
    """Returns the default policy and the policies of individual topics of a YAML mapping.

    The mapping holds a policy per topic, and the one of all other topics as 'default'. The policy of
    a topic inherits the fields it does not set from the default policy, except for '/tf', which the
    default policy does not apply to, see :meth:`Sampling.policy`.

    Raises:
        ValueError: If the configuration is malformed or names a topic that accepts no policy.
    """
    try:
        values = yaml.safe_load(configuration)
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid topic policies: {error}") from error
    if values is None:
        values = {}
    if not isinstance(values, dict):
        raise ValueError("Topic policies must be a YAML mapping of topics to policies")

    def policy(entries: Any, base: TopicPolicy) -> TopicPolicy:
        """Returns a policy overriding fields of another one, rejecting misspelled fields."""
        if not isinstance(entries, dict) or set(entries) - {"mode", "n", "max_age"}:
            raise ValueError(f"A topic policy accepts only 'mode', 'n' and 'max_age', got '{entries}'")
        return TopicPolicy(**{**vars(base), **entries})

    default = policy(values.pop("default", {}), _ALL_MESSAGES)
    policies: Dict[str, TopicPolicy] = {}
    for topic, entries in values.items():
        if not isinstance(topic, str) or not topic.strip("/"):
            raise ValueError("Topic policies must name nonempty topics")
        name = _normalized(topic)
        if name in policies:
            raise ValueError(f"Duplicate policy of topic '{name}'")
        if name in (_CLOCK_TOPIC, _TF_STATIC_TOPIC):
            raise ValueError(f"Topic '{name}' accepts no policy, as every sample holds its latest message")
        policies[name] = policy(entries, _ALL_MESSAGES if name == _TF_TOPIC else default)
    return default, policies


class Sampling:
    """Configuration of the samples built from the messages of a dataset."""

    def __init__(
        self,
        trigger: str = TRIGGER_DATASET,
        period_seconds: float = 0.1,
        reference_topic: str = "",
        topic_policies: str = "",
        max_gap_seconds: float = 10.0,
        time_basis: str = "received",
    ) -> None:
        """Validate the configuration.

        Args:
            trigger: Trigger of the samples, ``dataset``, ``period`` or ``reference_topic``.
            period_seconds: Period of the samples of the trigger ``period``.
            reference_topic: Topic each message of which triggers a sample, required by the trigger
                ``reference_topic``.
            topic_policies: Policies selecting the messages of a sample, see :func:`parse_topic_policies`.
            max_gap_seconds: Longest time without any message the trigger ``period`` takes samples in, if
                messages are retained; no samples are taken in longer gaps, e.g. while a recording was paused.
            time_basis: Times the messages are sampled by; only ``received``, i.e. the times they are
                stored at, is implemented, as sampling by their header stamps requires reordering them.

        Raises:
            ValueError: If the configuration is invalid.
        """
        if time_basis != "received":
            raise ValueError(f"Time basis '{time_basis}' is not implemented, only 'received'")
        if trigger not in _TRIGGERS:
            raise ValueError(f"Unknown sample trigger '{trigger}', expected one of {', '.join(_TRIGGERS)}")
        self.trigger = trigger
        self.period_ns = round(period_seconds * _NANOSECONDS_PER_SECOND)
        if self.period_ns <= 0:
            raise ValueError(f"Sample period must be greater than 0, got {period_seconds} s")
        self.max_gap_ns = round(max_gap_seconds * _NANOSECONDS_PER_SECOND)
        if self.max_gap_ns < 0:
            raise ValueError(f"Maximum gap must not be negative, got {max_gap_seconds} s")
        self.reference_topic = _normalized(reference_topic) if reference_topic.strip("/") else ""
        if trigger == TRIGGER_REFERENCE_TOPIC and not self.reference_topic:
            raise ValueError("The sample trigger 'reference_topic' requires a reference topic")
        if self.reference_topic in (_CLOCK_TOPIC, _TF_STATIC_TOPIC):
            raise ValueError(f"The reference topic must be a topic of recorded data, not '{self.reference_topic}'")
        self.default_policy, self.topic_policies = parse_topic_policies(topic_policies)
        #: Whether messages of any topic are kept for later samples, so that a period without new
        #: messages still has a sample of its own
        self.retains_messages = any(policy.retains_messages for policy in (self.default_policy, *self.topic_policies.values()))

    @property
    def trigger_topic(self) -> Optional[str]:
        """Returns the normalized topic whose messages trigger the samples, or None if they are taken periodically."""
        return {TRIGGER_DATASET: _CLOCK_TOPIC, TRIGGER_REFERENCE_TOPIC: self.reference_topic}.get(self.trigger)

    def triggered_by(self, topic: str) -> bool:
        """Returns whether each message of a topic triggers a sample."""
        return _normalized(topic) == self.trigger_topic

    def describe_missing_trigger(self) -> str:
        """Returns why a scene has no sample, as the end of a sentence about the scene."""
        return f"holds no message of '{self.trigger_topic}'" if self.trigger_topic else "holds no message"

    def policy(self, topic: str) -> TopicPolicy:
        """Returns the policy selecting the messages of a topic.

        The transforms of '/tf' are spread over the messages of several broadcasters, so that keeping
        only the latest message would drop the transforms of the others. The default policy is
        therefore not applied to it. Static transforms are valid until they are replaced, so that every
        sample holds the latest message of '/tf_static'.
        """
        name = _normalized(topic)
        if name == _TF_STATIC_TOPIC:
            return _LATEST_MESSAGE
        return self.topic_policies.get(name, _ALL_MESSAGES if name == _TF_TOPIC else self.default_policy)

    def check_topics(self, topics: Iterable[str]) -> List[str]:
        """Checks the configuration against the topics of a dataset.

        Args:
            topics: Topics that are published.

        Returns:
            The topics of policies that match no published topic, e.g. as they are misspelled.

        Raises:
            ValueError: If the reference topic is not published.
        """
        names = {_normalized(topic) for topic in topics}
        if self.trigger == TRIGGER_REFERENCE_TOPIC and self.reference_topic not in names:
            raise ValueError(
                f"The reference topic '{self.reference_topic}' is none of the published topics: {', '.join(sorted(names))}"
            )
        return sorted(set(self.topic_policies) - names)


class SampleBuilder:
    """Builds the samples of a scene from its messages, which are added in the order of their times.

    A sample holds no message that is newer than its stamp. As several messages may have the same
    time, e.g. all messages of a sample of a dataset, a triggered sample is only completed by the first
    message that is newer than it, or by :meth:`finish`.

    Every scene is sampled on its own, so that its samples do not depend on whether the scenes before
    it are replayed as well.
    """

    def __init__(self, sampling: Sampling, latched_topics: Iterable[str] = ()) -> None:
        """Start the first sample of a scene.

        Args:
            sampling: Configuration of the samples.
            latched_topics: Topics recorded from latched publishers, whose messages are not dropped by
                their age before they have been part of a sample.
        """
        self.sampling = sampling
        self.latched_topics = frozenset(latched_topics)
        # messages of each topic with their times that are part of the next sample, unless they expire
        self._histories: Dict[str, Deque[Tuple[int, Any]]] = {}
        # latest message of each latched topic that has not been part of a sample yet
        self._unpublished_latched: Dict[str, Any] = {}
        # time up to which messages belong to the triggered sample, or None if no sample is triggered
        self._end_ns: Optional[int] = None
        # stamp of the triggered sample, or of the previous one if none is triggered
        self._stamp_ns = -1
        # time of the latest message
        self._last_message_ns: Optional[int] = None

    def add(self, topic: str, message: Any, timestamp_ns: int) -> List[Dict[str, Any]]:
        """Adds the next message of the scene.

        Args:
            topic: Topic of the message.
            message: The message.
            timestamp_ns: Time of the message, which is not before the one of the previous message.

        Returns:
            The samples completed by the message, which are not part of them.
        """
        if topic == _CLOCK_TOPIC and self.sampling.trigger != TRIGGER_DATASET:
            # marks a sample of the dataset, while the samples built have stamps of their own
            return []
        samples = self.finish() if self._end_ns is not None and timestamp_ns > self._end_ns else []
        if self.sampling.trigger == TRIGGER_PERIOD:
            if self._end_ns is None:
                samples += self._start_period(timestamp_ns)
        elif self.sampling.triggered_by(topic):
            samples += self.finish()
            # reference messages may share a time, e.g. if they are timed by a slower clock, while each sample has
            # a stamp of its own; the samples of the dataset keep the stamps the dataset provides
            unique_stamp_ns = max(timestamp_ns, self._stamp_ns + 1)
            self._start_sample(timestamp_ns, timestamp_ns if topic == _CLOCK_TOPIC else unique_stamp_ns)
        self._last_message_ns = timestamp_ns
        if topic != _CLOCK_TOPIC:
            if topic not in self._histories:
                self._histories[topic] = deque(maxlen=self.sampling.policy(topic).history_length)
            self._histories[topic].append((timestamp_ns, message))
            if topic in self.latched_topics:
                self._unpublished_latched[topic] = message
        return samples

    def finish(self) -> List[Dict[str, Any]]:
        """Completes the triggered sample, if any, e.g. at the end of the scene.

        Returns:
            The completed sample, or an empty list if none is triggered. Messages added since the last
            trigger belong to no sample.
        """
        if self._end_ns is None:
            return []
        self._end_ns = None
        sample: Dict[str, Any] = {_CLOCK_TOPIC: timestamp_nanos_to_clock(self._stamp_ns)}
        for topic, history in self._histories.items():
            policy = self.sampling.policy(topic)
            if policy.max_age is not None:
                max_age_ns = round(policy.max_age * _NANOSECONDS_PER_SECOND)
                while history and self._stamp_ns - history[0][0] > max_age_ns:
                    history.popleft()
            for _, message in history:
                add_sample_message(sample, topic, message)
            if not policy.retains_messages:
                history.clear()
        for topic, message in self._unpublished_latched.items():
            sample.setdefault(topic, message)
        self._unpublished_latched.clear()
        return [sample]

    def _start_sample(self, end_ns: int, stamp_ns: int) -> None:
        """Triggers a sample holding the messages up to a time."""
        self._end_ns = end_ns
        self._stamp_ns = stamp_ns

    def _start_period(self, timestamp_ns: int) -> List[Dict[str, Any]]:
        """Triggers the sample at the end of the period of a message, returning the ones of the periods skipped before."""
        period_ns = self.sampling.period_ns
        end_ns = -(-timestamp_ns // period_ns) * period_ns
        samples = []
        if self.sampling.retains_messages and self._last_message_ns is not None:
            if timestamp_ns - self._last_message_ns <= self.sampling.max_gap_ns:
                for skipped_end_ns in range(self._stamp_ns + period_ns, end_ns, period_ns):
                    self._start_sample(skipped_end_ns, skipped_end_ns)
                    samples += self.finish()
        self._start_sample(end_ns, end_ns)
        return samples


def build_samples(
    recorded_samples: Iterable[Tuple[int, Dict[str, Any]]],
    topics: Iterable[str],
    sampling: Sampling,
    latched_topics: Iterable[str] = (),
) -> Iterator[Tuple[int, Dict[str, Any]]]:
    """Builds the samples of the data a dataset adapter generates, as replaying the rosbags written from it does.

    Args:
        recorded_samples: Data of the dataset, see
            :meth:`~autonomy_datasets.datasets.dataset.DatasetAdapter.generate_samples`.
        topics: Topics that are published, in the order their messages are written to the rosbags.
        sampling: Configuration of the samples.
        latched_topics: Topics recorded from latched publishers.

    Yields:
        Tuples of (sample_index, sample_dict) of the samples built.
    """
    sample_index = 0
    for scene_id, scene in itertools.groupby(recorded_samples, key=lambda recorded_sample: recorded_sample[1]["scene_id"]):
        first_sample_index = sample_index + 1
        builder = SampleBuilder(sampling, latched_topics)
        for sample in _build_scene_samples(scene, topics, builder):
            sample_index += 1
            yield sample_index, sample
        if sample_index < first_sample_index:
            LOGGER.warn(f"No sample of scene '{scene_id}' is published, as it {sampling.describe_missing_trigger()}")


def _build_scene_samples(
    scene: Iterable[Tuple[int, Dict[str, Any]]], topics: Iterable[str], builder: SampleBuilder
) -> Iterator[Dict[str, Any]]:
    """Yields the samples of the data of a scene, see :func:`build_samples`."""
    metadata: Dict[str, Any] = {}
    for _, recorded in scene:
        metadata = sample_metadata(recorded)
        timestamp_ns = sample_timestamp_ns(recorded)
        for topic in topics:
            for message in sample_messages(recorded, topic):
                for sample in builder.add(topic, message, timestamp_ns):
                    yield {**metadata, **sample}
        if builder.sampling.trigger == TRIGGER_DATASET and _CLOCK_TOPIC in recorded:
            # the sample is complete, so that it is not held back until the dataset adapter generated the next one
            for sample in builder.finish():
                yield {**metadata, **sample}
    for sample in builder.finish():
        yield {**metadata, **sample}
