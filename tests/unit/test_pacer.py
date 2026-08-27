from datetime import datetime

import pytest

from fraudpipe.producer.pacer import FixedRatePacer, SpeedupPacer


def ts(s: str) -> datetime:
    return datetime.fromisoformat(s)


class TestFixedRatePacer:
    def test_spaces_events_evenly_at_configured_rate(self) -> None:
        pacer = FixedRatePacer(rate_per_sec=50)
        t0, t1, t2 = ts("2019-01-01T00:00:00"), ts("2019-01-01T00:03:00"), ts("2019-01-01T09:00:00")

        # original gaps are irrelevant in fixed-rate mode: events land every 1/50 s
        assert pacer.delay_before(t0) == pytest.approx(0.0)
        assert pacer.delay_before(t1) == pytest.approx(0.02)
        assert pacer.delay_before(t2) == pytest.approx(0.04)

    def test_rate_must_be_positive(self) -> None:
        with pytest.raises(ValueError):
            FixedRatePacer(rate_per_sec=0)


class TestSpeedupPacer:
    def test_compresses_original_inter_arrival_gaps_by_speedup_factor(self) -> None:
        pacer = SpeedupPacer(speedup=60.0)
        t0, t1, t2 = ts("2019-01-01T00:00:00"), ts("2019-01-01T00:01:00"), ts("2019-01-01T00:04:00")

        # 60s and 240s original gaps → 1s and 4s at 60x
        assert pacer.delay_before(t0) == pytest.approx(0.0)
        assert pacer.delay_before(t1) == pytest.approx(1.0)
        assert pacer.delay_before(t2) == pytest.approx(4.0)

    def test_ordering_is_preserved_for_monotonic_input(self) -> None:
        pacer = SpeedupPacer(speedup=1000.0)
        times = [ts("2019-01-01T00:00:00"), ts("2019-01-01T02:00:00"), ts("2019-01-03T00:00:00")]
        delays = [pacer.delay_before(t) for t in times]

        assert delays == sorted(delays)

    def test_speedup_must_be_positive(self) -> None:
        with pytest.raises(ValueError):
            SpeedupPacer(speedup=-1)
