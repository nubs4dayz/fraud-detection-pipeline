"""Message sinks: where produced envelopes go. All sinks are interchangeable
behind MessageSink, so the replay loop is transport-agnostic."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class MessageSink(ABC):
    @abstractmethod
    def publish(self, key: str, value: str) -> None:
        """Enqueue one message. May buffer; flush() guarantees delivery."""

    @abstractmethod
    def flush(self) -> None:
        """Block until all buffered messages are delivered."""


class ChaosSink(MessageSink):
    """Decorator that deterministically corrupts every Nth payload, so the
    streaming layer's dead-letter routing (FR-3) can be demonstrated."""

    def __init__(self, inner: MessageSink, *, corrupt_every: int) -> None:
        if corrupt_every < 1:
            raise ValueError(f"corrupt_every must be >= 1, got {corrupt_every}")
        self._inner = inner
        self._corrupt_every = corrupt_every
        self._count = 0

    def publish(self, key: str, value: str) -> None:
        self._count += 1
        if self._count % self._corrupt_every == 0:
            value = "<corrupted>" + value[: len(value) // 2]
        self._inner.publish(key, value)

    def flush(self) -> None:
        self._inner.flush()


class ConsoleSink(MessageSink):
    """Prints envelopes to stdout — for dry runs and demos without Kafka."""

    def publish(self, key: str, value: str) -> None:
        print(f"{key}\t{value}")

    def flush(self) -> None:
        pass


class KafkaSink(MessageSink):
    """Publishes envelopes to a Kafka topic via confluent-kafka.

    `client` is any object with the confluent Producer interface; production
    code builds one with `KafkaSink.for_bootstrap_servers(...)`.
    """

    def __init__(self, *, topic: str, client: Any) -> None:
        self._topic = topic
        self._client = client

    @classmethod
    def for_bootstrap_servers(cls, servers: str, *, topic: str) -> "KafkaSink":
        from confluent_kafka import Producer

        client = Producer(
            {
                "bootstrap.servers": servers,
                "acks": "all",
                "enable.idempotence": True,
                "linger.ms": 5,
            }
        )
        return cls(topic=topic, client=client)

    def publish(self, key: str, value: str) -> None:
        self._client.produce(
            self._topic, key=key.encode("utf-8"), value=value.encode("utf-8")
        )
        # service delivery callbacks without blocking the replay loop
        self._client.poll(0)

    def flush(self) -> None:
        self._client.flush(30)
