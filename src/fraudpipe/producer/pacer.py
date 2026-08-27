"""Replay pacing: decides *when* each historical transaction is re-emitted.

Two interchangeable strategies (FR-1):
- FixedRatePacer  — constant N tx/s, ignores historical gaps
- SpeedupPacer    — preserves historical inter-arrival gaps compressed by a factor
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime
from typing import Optional


class Pacer(ABC):
    """Maps a transaction's original event time to a delay (seconds since
    replay start) at which it should be emitted."""

    @abstractmethod
    def delay_before(self, event_ts: datetime) -> float:
        """Seconds after replay start at which this event is due."""


class FixedRatePacer(Pacer):
    def __init__(self, *, rate_per_sec: float) -> None:
        if rate_per_sec <= 0:
            raise ValueError(f"rate_per_sec must be positive, got {rate_per_sec}")
        self._interval = 1.0 / rate_per_sec
        self._count = 0

    def delay_before(self, event_ts: datetime) -> float:
        delay = self._count * self._interval
        self._count += 1
        return delay


class SpeedupPacer(Pacer):
    def __init__(self, *, speedup: float) -> None:
        if speedup <= 0:
            raise ValueError(f"speedup must be positive, got {speedup}")
        self._speedup = speedup
        self._anchor: Optional[datetime] = None

    def delay_before(self, event_ts: datetime) -> float:
        if self._anchor is None:
            self._anchor = event_ts
        return (event_ts - self._anchor).total_seconds() / self._speedup
