# Copyright Thinking Cars GmbH
# SPDX-License-Identifier: Apache-2.0

"""Received-time topic selection; header-time reordering is deliberately not implemented."""

import math
from collections import deque
from dataclasses import dataclass
from typing import Any, Mapping, Optional

import yaml


@dataclass(frozen=True)
class TopicPolicy:
    """Select new messages, the latest message, or a bounded history at a sample boundary."""

    mode: str = "all"
    n: int = 1
    max_age: Optional[float] = None

    def __post_init__(self):
        """Reject unknown modes, unbounded history counts and invalid ages."""
        if self.mode not in ("all", "latest", "last_n"):
            raise ValueError(f"Unknown topic sampling mode '{self.mode}'")
        if isinstance(self.n, bool) or not isinstance(self.n, int) or self.n < 1:
            raise ValueError("Topic policy 'n' must be a positive integer")
        if self.max_age is not None and (
            isinstance(self.max_age, bool)
            or not isinstance(self.max_age, (int, float))
            or not math.isfinite(self.max_age)
            or self.max_age < 0
        ):
            raise ValueError("Topic policy 'max_age' must be a finite nonnegative number or null")


def topic_policies(configuration: str) -> tuple[TopicPolicy, dict[str, TopicPolicy]]:
    """Parse a YAML mapping with a 'default' policy and overrides by published topic name."""
    try:
        values = yaml.safe_load(configuration)
        if values is None:
            values = {}
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid custom_rosbags_topic_policies: {error}") from error
    if not isinstance(values, dict):
        raise ValueError("custom_rosbags_topic_policies must be a YAML mapping")

    def policy(entries, base):
        """Apply an override while rejecting misspelled fields."""
        if not isinstance(entries, dict) or set(entries) - {"mode", "n", "max_age"}:
            raise ValueError("A topic policy accepts only 'mode', 'n' and 'max_age'")
        return TopicPolicy(**{**vars(base), **entries})

    default = policy(values.pop("default", {}), TopicPolicy())
    overrides = {}
    for topic, entries in values.items():
        if not isinstance(topic, str) or not topic.strip("/"):
            raise ValueError("Topic policy names must be nonempty topic names")
        name = "/" + topic.lstrip("/")
        if name in overrides:
            raise ValueError(f"Duplicate policy for '{name}'")
        if name in ("/clock", "/tf_static"):
            raise ValueError(f"'{name}' is managed separately and accepts no topic policy")
        overrides[name] = policy(entries, default)
    return default, overrides


class TopicSampler:
    """Keep bounded topic histories; 'all' consumes its messages at every boundary."""

    def __init__(self, default: TopicPolicy, overrides: Mapping[str, TopicPolicy]):
        """Start a separate history for each encountered published topic."""
        self.default = default
        self.overrides = overrides
        self.histories = {}

    def policy(self, topic: str) -> TopicPolicy:
        """Resolve a published topic against its override and the default."""
        return self.overrides.get("/" + topic.lstrip("/"), self.default)

    def add(self, topic: str, message: Any, timestamp_ns: int):
        """Keep a received message, bounding retained histories by their configured count."""
        policy = self.policy(topic)
        depth = None if policy.mode == "all" else (1 if policy.mode == "latest" else policy.n)
        history = self.histories.setdefault(topic, deque(maxlen=depth))
        if depth is not None and history and timestamp_ns < history[-1][0]:
            ordered = sorted([*history, (timestamp_ns, message)], key=lambda entry: entry[0])
            self.histories[topic] = deque(ordered[-depth:], maxlen=depth)
        else:
            history.append((timestamp_ns, message))

    def take(self, timestamp_ns: int) -> dict[str, list[Any]]:
        """Select causal, unexpired messages and consume the current 'all' windows."""
        selected = {}
        for topic, history in self.histories.items():
            policy = self.policy(topic)
            age_ns = None if policy.max_age is None else round(policy.max_age * 1_000_000_000)
            if age_ns is not None:
                while history and timestamp_ns - history[0][0] > age_ns:
                    history.popleft()
            messages = [
                message
                for time_ns, message in history
                if time_ns <= timestamp_ns and (age_ns is None or timestamp_ns - time_ns <= age_ns)
            ]
            if messages:
                selected[topic] = messages
            if policy.mode == "all":
                history.clear()
        return selected
