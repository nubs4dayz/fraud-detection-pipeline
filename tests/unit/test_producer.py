import json
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Optional

from fraudpipe.domain.transaction import Transaction
from fraudpipe.producer.pacer import FixedRatePacer, Pacer, SpeedupPacer
from fraudpipe.producer.replay import ReplayProducer
from fraudpipe.producer.sink import MessageSink

from tests.unit.test_transaction import SPARKOV_ROW


class FakeTime:
    """Deterministic wall clock + sleeper: sleeping advances the clock."""

    def __init__(self) -> None:
        self.now = datetime(2026, 7, 11, 12, 0, 0, tzinfo=timezone.utc)
        self.sleeps: list[float] = []

    def sleep(self, seconds: float) -> None:
        assert seconds >= 0
        self.sleeps.append(seconds)
        self.now += timedelta(seconds=seconds)

    def wall(self) -> datetime:
        return self.now


class RecordingSink(MessageSink):
    def __init__(self) -> None:
        self.messages: list[tuple[str, str]] = []
        self.flushed = False

    def publish(self, key: str, value: str) -> None:
        self.messages.append((key, value))

    def flush(self) -> None:
        self.flushed = True


def txns(*specs: tuple[str, str]) -> list[Transaction]:
    """specs: (trans_num, original_ts) pairs."""
    return [
        Transaction.from_sparkov_row(
            dict(SPARKOV_ROW, trans_num=num, trans_date_trans_time=ts)
        )
        for num, ts in specs
    ]


def make_producer(source: Iterable[Transaction], sink: MessageSink,
                  time: FakeTime, pacer: Optional[Pacer] = None, **kw: Any) -> ReplayProducer:
    return ReplayProducer(
        source=source,
        sink=sink,
        pacer=pacer or SpeedupPacer(speedup=60.0),
        wall_clock=time.wall,
        sleeper=time.sleep,
        **kw,
    )


class TestReplayProducer:
    def test_publishes_one_envelope_per_transaction_keyed_by_card_hash(self) -> None:
        time, sink = FakeTime(), RecordingSink()
        source = txns(("t1", "2019-01-01 00:00:00"), ("t2", "2019-01-01 00:01:00"))

        stats = make_producer(source, sink, time).run()

        assert stats.produced == 2
        assert len(sink.messages) == 2
        key, value = sink.messages[0]
        wire = json.loads(value)
        assert key == wire["transaction"]["cc_num_hash"]
        assert wire["transaction"]["trans_num"] == "t1"
        assert sink.flushed

    def test_restamps_event_time_to_wall_clock_preserving_order(self) -> None:
        time, sink = FakeTime(), RecordingSink()
        # 60s original gap at 60x speedup → emitted 1s apart on the wall clock
        source = txns(("t1", "2019-01-01 00:00:00"), ("t2", "2019-01-01 00:01:00"))

        make_producer(source, sink, time).run()

        ts1 = json.loads(sink.messages[0][1])["transaction"]["ts"]
        ts2 = json.loads(sink.messages[1][1])["transaction"]["ts"]
        t1, t2 = datetime.fromisoformat(ts1), datetime.fromisoformat(ts2)
        assert t1 == datetime(2026, 7, 11, 12, 0, 0, tzinfo=timezone.utc)
        assert (t2 - t1) == timedelta(seconds=1)  # replay-time gap, not 2019 gap

    def test_sleeps_according_to_pacer_schedule(self) -> None:
        time, sink = FakeTime(), RecordingSink()
        source = txns(("t1", "2019-01-01 00:00:00"), ("t2", "2019-01-01 00:01:00"))

        make_producer(source, sink, time, pacer=FixedRatePacer(rate_per_sec=2)).run()

        assert sum(time.sleeps) == 0.5  # second event due at +0.5s

    def test_limit_stops_replay_early(self) -> None:
        time, sink = FakeTime(), RecordingSink()
        source = txns(*[(f"t{i}", "2019-01-01 00:00:00") for i in range(10)])

        stats = make_producer(source, sink, time, limit=3).run()

        assert stats.produced == 3
        assert len(sink.messages) == 3

    def test_loop_replays_source_until_limit(self) -> None:
        time, sink = FakeTime(), RecordingSink()
        source = txns(("t1", "2019-01-01 00:00:00"), ("t2", "2019-01-01 00:01:00"))

        stats = make_producer(source, sink, time, loop=True, limit=5).run()

        assert stats.produced == 5
        nums = [json.loads(v)["transaction"]["trans_num"] for _, v in sink.messages]
        assert nums == ["t1", "t2", "t1", "t2", "t1"]
