import json

import pytest

from fraudpipe.producer.sink import ChaosSink, MessageSink

from tests.unit.test_producer import RecordingSink


class TestChaosSink:
    def test_is_a_message_sink_wrapping_another(self) -> None:
        assert issubclass(ChaosSink, MessageSink)

    def test_corrupts_every_nth_message_leaving_others_intact(self) -> None:
        inner = RecordingSink()
        sink = ChaosSink(inner, corrupt_every=3)

        for i in range(6):
            sink.publish(key=f"k{i}", value=json.dumps({"n": i}))

        values = [v for _, v in inner.messages]
        for i in (0, 1, 3, 4):
            json.loads(values[i])  # valid JSON untouched
        for i in (2, 5):
            with pytest.raises(json.JSONDecodeError):
                json.loads(values[i])

    def test_flush_delegates_to_inner_sink(self) -> None:
        inner = RecordingSink()
        ChaosSink(inner, corrupt_every=2).flush()
        assert inner.flushed

    def test_corrupt_every_must_be_at_least_one(self) -> None:
        with pytest.raises(ValueError):
            ChaosSink(RecordingSink(), corrupt_every=0)
