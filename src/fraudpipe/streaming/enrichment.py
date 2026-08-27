"""Per-micro-batch context enrichment for the enriched stream mode
(PRD v2 FR-22, NFR-8).

For each micro-batch: velocity from the raw parquet store the stream itself
writes (pruned to the trailing window's date partitions), then the profile
broadcast join. Feature computation stays in the scorer's pipeline — the
enricher provides model INPUTS only, so features are computed exactly once.
Every external dependency degrades gracefully — a missing raw store yields
zero velocity, an unknown card gets neutral profile defaults — the stream
must never crash on absent context.

Python 3.10-compatible: runs inside the Spark image.
"""
from __future__ import annotations

from datetime import date, timedelta
from typing import Callable

from fraudpipe.ml.enriched_features import ProfileJoiner
from fraudpipe.ml.velocity import VelocityFeature
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.errors import AnalysisException


class StreamEnricher:
    def __init__(
        self,
        *,
        profiles: DataFrame,
        raw_store_path: str,
        velocity_window_seconds: int = 86400,
        today: Callable[[], date] = date.today,
    ) -> None:
        self._joiner = ProfileJoiner(profiles)
        self._raw_store_path = raw_store_path
        self._velocity = VelocityFeature(window_seconds=velocity_window_seconds)
        self._window_seconds = velocity_window_seconds
        self._today = today

    def enrich(self, batch: DataFrame) -> DataFrame:
        """Envelope-shaped micro-batch → + amt_24h + profile columns
        (the v2 model inputs; the scorer's pipeline computes the features)."""
        with_velocity = self._velocity.with_stream_velocity(
            batch, history=self._recent_history(batch)
        )
        return self._joiner.join(with_velocity)

    def _recent_history(self, batch: DataFrame) -> DataFrame:
        """Read the raw store pruned to the partitions the window can touch;
        degrade to an empty history if the store doesn't exist yet (NFR-8)."""
        spark = batch.sparkSession
        window_days = self._window_seconds // 86400 + 1
        cutoff = (self._today() - timedelta(days=window_days)).isoformat()
        try:
            raw = spark.read.parquet(self._raw_store_path)
            return raw.filter(F.col("dt") >= cutoff).select(
                "cc_num_hash", "ts", "amt"
            )
        except AnalysisException as exc:
            # only an absent store degrades; schema problems must surface
            if "PATH_NOT_FOUND" not in str(exc):
                raise
            return spark.createDataFrame(
                [], "cc_num_hash string, ts string, amt double"
            )
