"""The replay loop: pulls transactions from a source, re-stamps them to
wall-clock time (FR-2), wraps them in envelopes, and publishes them at the
pace dictated by the Pacer (FR-1)."""
from __future__ import annotations

import time as _time
from datetime import datetime, timezone
from typing import Callable, Iterable, Optional

from fraudpipe.domain.envelope import TransactionEnvelope
from fraudpipe.domain.transaction import Transaction
from fraudpipe.producer.pacer import Pacer
from fraudpipe.producer.sink import MessageSink


class ReplayStats:
    def __init__(self, produced: int) -> None:
        self.produced = produced


class ReplayProducer:
    def __init__(
        self,
        *,
        source: Iterable[Transaction],
        sink: MessageSink,
        pacer: Pacer,
        wall_clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        sleeper: Callable[[float], None] = _time.sleep,
        loop: bool = False,
        limit: Optional[int] = None,
    ) -> None:
        self._source = source
        self._sink = sink
        self._pacer = pacer
        self._wall_clock = wall_clock
        self._sleeper = sleeper
        self._loop = loop
        self._limit = limit

    def run(self) -> ReplayStats:
        produced = 0
        start = self._wall_clock()
        while True:
            for txn in self._source:
                if self._limit is not None and produced >= self._limit:
                    break
                due = self._pacer.delay_before(self._event_time(txn))
                elapsed = (self._wall_clock() - start).total_seconds()
                if due > elapsed:
                    self._sleeper(due - elapsed)
                self._emit(txn)
                produced += 1
            else:
                if self._loop and (self._limit is None or produced < self._limit):
                    continue  # replay the source again
            break
        self._sink.flush()
        return ReplayStats(produced)

    def _emit(self, txn: Transaction) -> None:
        now = self._wall_clock()
        restamped = txn.with_ts(now.isoformat())
        envelope = TransactionEnvelope.wrap(restamped, produced_at=now.isoformat())
        self._sink.publish(key=restamped.cc_num_hash, value=envelope.to_json())

    @staticmethod
    def _event_time(txn: Transaction) -> datetime:
        return datetime.fromisoformat(txn.ts)
