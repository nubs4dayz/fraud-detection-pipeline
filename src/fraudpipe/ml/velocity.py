"""Velocity feature (PRD v2 §3.2, FR-14): trailing-window sum of amounts per
card, strictly excluding the current transaction.

ONE definition, two executions:
- with_training_velocity: window function over a complete history (training).
- with_stream_velocity: micro-batch events + a history DataFrame (the raw
  store) — equivalent by construction and proven equivalent by test.

Same-second peers are excluded in both executions (window ends at t−1s;
the stream join uses strict <), so ordering ambiguity can't cause drift.

Python 3.10-compatible: runs inside the Spark image.
"""
from __future__ import annotations

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

_TS_LONG = "_velocity_ts_long"


class VelocityFeature:
    def __init__(self, *, window_seconds: int = 86400) -> None:
        self._window_seconds = window_seconds

    def with_training_velocity(self, df: DataFrame) -> DataFrame:
        """Adds amt_24h over a complete per-card history (point-in-time
        correct via a time-range window function)."""
        window = (
            Window.partitionBy("cc_num_hash")
            .orderBy(F.col(_TS_LONG))
            .rangeBetween(-self._window_seconds, -1)
        )
        return (
            self._with_ts_long(df)
            .withColumn("amt_24h", F.coalesce(F.sum("amt").over(window), F.lit(0.0)))
            .drop(_TS_LONG)
        )

    def with_stream_velocity(self, batch: DataFrame, *, history: DataFrame) -> DataFrame:
        """Adds amt_24h to micro-batch events, summing prior transactions from
        `history` AND earlier events within the same batch (identical to the
        training definition on the union). Requires an `event_id` column on
        the batch. Missing/empty history contributes zero, never null."""
        batch_ts = self._with_ts_long(batch)
        candidates = self._with_ts_long(
            history.select("cc_num_hash", "ts", "amt")
            .unionByName(batch.select("cc_num_hash", "ts", "amt"))
        ).select(
            F.col("cc_num_hash").alias("_c_card"),
            F.col(_TS_LONG).alias("_c_ts"),
            F.col("amt").alias("_c_amt"),
        )

        sums = (
            batch_ts.alias("b")
            .join(
                candidates,
                (F.col("b.cc_num_hash") == F.col("_c_card"))
                & (F.col("_c_ts") >= F.col(f"b.{_TS_LONG}") - self._window_seconds)
                & (F.col("_c_ts") < F.col(f"b.{_TS_LONG}")),
                "left",
            )
            .groupBy("b.event_id")
            .agg(F.coalesce(F.sum("_c_amt"), F.lit(0.0)).alias("amt_24h"))
        )

        return batch.join(sums, "event_id", "left").withColumn(
            "amt_24h", F.coalesce(F.col("amt_24h"), F.lit(0.0))
        )

    @staticmethod
    def _with_ts_long(df: DataFrame) -> DataFrame:
        return df.withColumn(_TS_LONG, F.unix_timestamp(F.to_timestamp("ts")))
