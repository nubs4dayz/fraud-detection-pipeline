"""DataFrame transforms for the speed layer (FR-3).

Kept free of any Kafka/stream wiring so the exact same logic is unit-testable
on static DataFrames and reused by the streaming job.

Python 3.10-compatible: this module is imported inside the apache/spark image.
"""
from __future__ import annotations

from typing import NamedTuple

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql import types as T


class EnvelopeSchema:
    """Owns the canonical Spark schema of the wire envelope and the
    horizontal/vertical column splits derived from it."""

    # vertical partitioning (FR-5): labels live apart from features
    LABEL_COLUMNS = ["is_fraud"]
    FEATURE_COLUMNS = [
        "trans_num", "ts", "cc_num_hash", "merchant", "category", "amt",
        "lat", "long", "merch_lat", "merch_long", "city_pop", "job", "dob",
    ]
    AGENTIC_COLUMNS = [
        "human_present", "agent_id", "protocol", "mandate_id", "mandate_hash",
        "intent_scope",
    ]
    REQUIRED_FIELDS = ["event_id", "trans_num", "ts", "cc_num_hash", "amt"]

    @staticmethod
    def wire() -> T.StructType:
        transaction = T.StructType(
            [
                T.StructField("trans_num", T.StringType()),
                T.StructField("ts", T.StringType()),
                T.StructField("cc_num_hash", T.StringType()),
                T.StructField("merchant", T.StringType()),
                T.StructField("category", T.StringType()),
                T.StructField("amt", T.DoubleType()),
                T.StructField("lat", T.DoubleType()),
                T.StructField("long", T.DoubleType()),
                T.StructField("merch_lat", T.DoubleType()),
                T.StructField("merch_long", T.DoubleType()),
                T.StructField("city_pop", T.LongType()),
                T.StructField("job", T.StringType()),
                T.StructField("dob", T.StringType()),
                T.StructField("is_fraud", T.IntegerType()),
            ]
        )
        agentic = T.StructType(
            [
                T.StructField("human_present", T.BooleanType()),
                T.StructField("agent_id", T.StringType()),
                T.StructField("protocol", T.StringType()),
                T.StructField("mandate_id", T.StringType()),
                T.StructField("mandate_hash", T.StringType()),
                T.StructField("intent_scope", T.StringType()),
            ]
        )
        return T.StructType(
            [
                T.StructField("schema_version", T.IntegerType()),
                T.StructField("event_id", T.StringType()),
                T.StructField("produced_at", T.StringType()),
                T.StructField("transaction", transaction),
                T.StructField("agentic", agentic),
            ]
        )

    @staticmethod
    def scoring_projection(df: DataFrame) -> DataFrame:
        """NFR-5: the view any scoring path reads — labels never selected."""
        return df.drop(*EnvelopeSchema.LABEL_COLUMNS)


class SinkEnricher:
    """Prepares valid records for the raw HDFS sink (FR-4): adds the
    horizontal partition column dt=YYYY-MM-DD derived from event time."""

    def with_partition_date(self, df: DataFrame) -> DataFrame:
        return df.withColumn("dt", F.to_date(F.substring("ts", 1, 10)))


class VolumeAggregator:
    """Streaming aggregate demanded by FR-3: per-category volumes per
    time window over event time."""

    def __init__(self, *, window: str = "1 minute", watermark: str = "2 minutes") -> None:
        self._window = window
        self._watermark = watermark

    def per_category_volume(self, df: DataFrame) -> DataFrame:
        with_event_time = df.withColumn("event_time", F.to_timestamp("ts"))
        if with_event_time.isStreaming:
            with_event_time = with_event_time.withWatermark("event_time", self._watermark)
        return with_event_time.groupBy(
            F.window("event_time", self._window).alias("window"),
            F.col("category"),
        ).agg(
            F.count("*").alias("tx_count"),
            F.sum("amt").alias("total_amount"),
        )


class ParsedStream(NamedTuple):
    valid: DataFrame
    malformed: DataFrame


class EnvelopeParser:
    """Splits a raw Kafka value stream into valid flat records and a
    dead-letter stream of everything that fails schema validation."""

    def parse(self, raw: DataFrame) -> ParsedStream:
        decoded = raw.withColumn("raw", F.col("value").cast("string")).withColumn(
            "envelope", F.from_json(F.col("raw"), EnvelopeSchema.wire())
        )

        flat = decoded.select(
            "raw",
            F.col("envelope.schema_version").alias("schema_version"),
            F.col("envelope.event_id").alias("event_id"),
            F.col("envelope.produced_at").alias("produced_at"),
            F.col("envelope.transaction.*"),
            F.col("envelope.agentic.*"),
        )

        is_valid = F.lit(True)
        for field in EnvelopeSchema.REQUIRED_FIELDS:
            is_valid = is_valid & F.col(field).isNotNull()

        valid = flat.filter(is_valid).drop("raw")
        malformed = flat.filter(~is_valid).select(
            "raw",
            F.current_timestamp().alias("rejected_at"),
        )
        return ParsedStream(valid=valid, malformed=malformed)
