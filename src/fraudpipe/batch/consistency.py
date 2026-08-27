"""FR-11 consistency check: stream and batch scoring of identical events
must produce identical predictions (and near-identical scores — float-level
drift only).

Python 3.10-compatible: runs inside the Spark image.
"""
from __future__ import annotations

from typing import Any

from pyspark.sql import DataFrame
from pyspark.sql import functions as F


class ConsistencyChecker:
    def __init__(self, *, score_tolerance: float = 1e-6) -> None:
        self._score_tolerance = score_tolerance

    def compare(self, stream: DataFrame, batch: DataFrame) -> dict[str, Any]:
        s = stream.select(
            F.col("event_id"),
            F.col("score").alias("stream_score"),
            F.col("is_fraud_pred").alias("stream_pred"),
        )
        b = batch.select(
            F.col("event_id"),
            F.col("score").alias("batch_score"),
            F.col("is_fraud_pred").alias("batch_pred"),
        )
        joined = s.join(b, "event_id", "full_outer").cache()

        common = joined.filter(
            F.col("stream_pred").isNotNull() & F.col("batch_pred").isNotNull()
        )
        stats = common.agg(
            F.count("*").alias("compared"),
            F.sum(
                (F.col("stream_pred") != F.col("batch_pred")).cast("int")
            ).alias("mismatches"),
            F.max(F.abs(F.col("stream_score") - F.col("batch_score"))).alias("max_delta"),
        ).collect()[0]

        compared = stats["compared"] or 0
        mismatches = stats["mismatches"] or 0
        max_delta = float(stats["max_delta"] or 0.0)

        return {
            "compared": compared,
            "prediction_mismatches": mismatches,
            "max_score_delta": max_delta,
            "stream_only": joined.filter(F.col("batch_pred").isNull()).count(),
            "batch_only": joined.filter(F.col("stream_pred").isNull()).count(),
            "consistent": mismatches == 0 and max_delta <= self._score_tolerance,
        }
