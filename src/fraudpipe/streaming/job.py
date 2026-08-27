"""Speed layer (FR-3, FR-4): Spark Structured Streaming job.

Kafka `transactions` ─► parse/validate ─┬─► HDFS parquet, partitioned by dt (raw store)
                                        ├─► per-category-per-minute volumes → console
                                        └─► malformed → Kafka `transactions-dlq`

Submit inside the compose network:
  spark-submit --master spark://spark-master:7077 \
    --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.8 \
    src/fraudpipe/streaming/job.py

Checkpointing (NFR-4) makes every sink resume exactly where it stopped.
Python 3.10-compatible: runs inside the apache/spark image.
"""
from __future__ import annotations

import argparse
import sys
from typing import List, Optional

# When submitted as a plain file, the fraudpipe package is provided via --py-files
from fraudpipe.spark_job import SparkJob
from fraudpipe.streaming.transforms import (
    EnvelopeParser,
    ParsedStream,
    SinkEnricher,
    VolumeAggregator,
)
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.streaming.query import StreamingQuery


class TransactionStreamJob(SparkJob):
    def __init__(
        self,
        *,
        kafka_bootstrap: str,
        input_topic: str,
        dlq_topic: str,
        raw_sink_path: str,
        checkpoint_root: str,
        trigger_seconds: int,
        starting_offsets: str = "earliest",
    ) -> None:
        super().__init__(app_name="fraudpipe-stream")
        self._kafka_bootstrap = kafka_bootstrap
        self._input_topic = input_topic
        self._dlq_topic = dlq_topic
        self._raw_sink_path = raw_sink_path
        self._checkpoint_root = checkpoint_root
        self._trigger = f"{trigger_seconds} seconds"
        self._starting_offsets = starting_offsets

    def run(self) -> None:
        parsed = EnvelopeParser().parse(self._read_kafka())
        self._start_queries(parsed)
        self.spark.streams.awaitAnyTermination()

    def _start_queries(self, parsed: ParsedStream) -> List[StreamingQuery]:
        """Template method: subclasses extend the set of running sinks."""
        return [
            self._write_raw(parsed.valid),
            self._write_dlq(parsed.malformed),
            self._write_volumes(parsed.valid),
        ]

    def _read_kafka(self) -> DataFrame:
        return (
            self.spark.readStream.format("kafka")
            .option("kafka.bootstrap.servers", self._kafka_bootstrap)
            .option("subscribe", self._input_topic)
            .option("startingOffsets", self._starting_offsets)
            .load()
        )

    def _write_raw(self, valid: DataFrame) -> StreamingQuery:
        """FR-4: everything (features AND labels) lands in the batch layer."""
        enriched = SinkEnricher().with_partition_date(valid)
        return (
            enriched.writeStream.format("parquet")
            .option("path", self._raw_sink_path)
            .option("checkpointLocation", f"{self._checkpoint_root}/raw")
            .partitionBy("dt")
            .trigger(processingTime=self._trigger)
            .outputMode("append")
            .start()
        )

    def _write_dlq(self, malformed: DataFrame) -> StreamingQuery:
        """FR-3: schema rejects go to the dead-letter topic, payload intact."""
        return (
            malformed.select(F.col("raw").cast("string").alias("value"))
            .writeStream.format("kafka")
            .option("kafka.bootstrap.servers", self._kafka_bootstrap)
            .option("topic", self._dlq_topic)
            .option("checkpointLocation", f"{self._checkpoint_root}/dlq")
            .trigger(processingTime=self._trigger)
            .outputMode("append")
            .start()
        )

    def _write_volumes(self, valid: DataFrame) -> StreamingQuery:
        """FR-3: live per-category-per-minute volumes, demo-visible on console."""
        volumes = VolumeAggregator().per_category_volume(valid)
        return (
            volumes.writeStream.format("console")
            .option("truncate", "false")
            .option("checkpointLocation", f"{self._checkpoint_root}/volumes")
            .trigger(processingTime=self._trigger)
            .outputMode("update")
            .start()
        )


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kafka-bootstrap", default="kafka:19092")
    parser.add_argument("--input-topic", default="transactions")
    parser.add_argument("--dlq-topic", default="transactions-dlq")
    parser.add_argument("--raw-sink-path",
                        default="hdfs://namenode:8020/data/raw/transactions")
    parser.add_argument("--checkpoint-root", default="/checkpoints/stream")
    parser.add_argument("--trigger-seconds", type=int, default=5)
    parser.add_argument("--starting-offsets", default="earliest")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    TransactionStreamJob(
        kafka_bootstrap=args.kafka_bootstrap,
        input_topic=args.input_topic,
        dlq_topic=args.dlq_topic,
        raw_sink_path=args.raw_sink_path,
        checkpoint_root=args.checkpoint_root,
        trigger_seconds=args.trigger_seconds,
        starting_offsets=args.starting_offsets,
    ).execute()
    return 0


if __name__ == "__main__":
    sys.exit(main())
