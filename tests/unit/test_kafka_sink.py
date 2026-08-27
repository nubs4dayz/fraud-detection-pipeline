from typing import Any, Optional

from fraudpipe.producer.sink import KafkaSink, MessageSink


class FakeConfluentProducer:
    def __init__(self) -> None:
        self.produced: list[tuple[str, Optional[bytes], Optional[bytes]]] = []
        self.flush_calls = 0

    def produce(self, topic: str, key: Optional[bytes] = None,
                value: Optional[bytes] = None, on_delivery: Any = None) -> None:
        self.produced.append((topic, key, value))

    def poll(self, timeout: float) -> int:
        return 0

    def flush(self, timeout: Optional[float] = None) -> int:
        self.flush_calls += 1
        return 0


class TestKafkaSink:
    def test_is_a_message_sink(self) -> None:
        assert issubclass(KafkaSink, MessageSink)

    def test_publishes_to_configured_topic_with_utf8_key_and_value(self) -> None:
        client = FakeConfluentProducer()
        sink = KafkaSink(topic="transactions", client=client)

        sink.publish(key="abc", value='{"x":1}')

        assert client.produced == [("transactions", b"abc", b'{"x":1}')]

    def test_flush_delegates_to_client(self) -> None:
        client = FakeConfluentProducer()
        KafkaSink(topic="transactions", client=client).flush()

        assert client.flush_calls == 1
