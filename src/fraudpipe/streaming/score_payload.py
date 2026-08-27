"""FR-10 wire format for the fraud-scores topic:
{event_id, score, is_fraud_pred, latency_ms}, keyed by event_id.

latency_ms = scoring wall-clock minus the producer's produced_at stamp —
the end-to-end number NFR-3 budgets at p95 < 5s.
Python 3.10-compatible: runs inside the Spark image.
"""
from __future__ import annotations

from pyspark.sql import DataFrame
from pyspark.sql import functions as F


class ScorePayloadSerializer:
    """Serializes scores for Kafka. The payload carries the MODEL identity:
    scores outlive model retrains in the topic, and the consistency check
    must only compare scores produced by the same model generation."""

    def __init__(self, *, model_id: str) -> None:
        self._model_id = model_id

    def to_kafka_records(self, scored: DataFrame) -> DataFrame:
        latency_ms = (
            (F.unix_timestamp(F.current_timestamp())
             - F.unix_timestamp(F.to_timestamp("produced_at"))) * 1000
        ).cast("long")
        return scored.select(
            F.col("event_id").alias("key"),
            F.to_json(
                F.struct(
                    F.col("event_id"),
                    F.col("score"),
                    F.col("is_fraud_pred"),
                    latency_ms.alias("latency_ms"),
                    F.lit(self._model_id).alias("model"),
                )
            ).alias("value"),
        )
