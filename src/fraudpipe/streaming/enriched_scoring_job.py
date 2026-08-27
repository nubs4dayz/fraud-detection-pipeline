"""Context-enriched live scoring (PRD v2 FR-22): the third stream mode.

Inherits the whole speed layer (raw sink, DLQ, volumes) and replaces the
scoring sink: each micro-batch is enriched with 24h velocity (from the raw
store this very job writes) and the customer profile (broadcast join), then
scored with the v2 model and published to `fraud-scores-enriched`.

Submit:
  spark-submit --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.8 \
    src/fraudpipe/streaming/enriched_scoring_job.py

Python 3.10-compatible: runs inside the Spark image.
"""
from __future__ import annotations

import sys
from typing import Any, List, Optional

from fraudpipe.ml.enriched_features import EnrichedFeatureEngineer
from fraudpipe.ml.scorer import TransactionScorer
from fraudpipe.streaming.enrichment import StreamEnricher
from fraudpipe.streaming.scoring_job import ScoringStreamJob
from fraudpipe.streaming.transforms import EnvelopeSchema
from pyspark.sql import DataFrame
from pyspark.sql.streaming.query import StreamingQuery


class EnrichedScoringStreamJob(ScoringStreamJob):
    def __init__(
        self,
        *,
        profiles_path: str = "hdfs://namenode:8020/data/profiles/parquet",
        velocity_window_seconds: int = 86400,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._profiles_path = profiles_path
        self._velocity_window_seconds = velocity_window_seconds

    def _write_scores(self, valid: DataFrame) -> StreamingQuery:
        scorer = TransactionScorer.load(
            self.spark, self._model_path, engineer=EnrichedFeatureEngineer()
        )
        enricher = StreamEnricher(
            profiles=self.spark.read.parquet(self._profiles_path),
            raw_store_path=self._raw_sink_path,
            velocity_window_seconds=self._velocity_window_seconds,
        )
        serializer = self._serializer
        bootstrap = self._kafka_bootstrap
        topic = self._scores_topic

        def score_batch(batch: DataFrame, batch_id: int) -> None:
            if batch.isEmpty():
                return
            unlabeled = EnvelopeSchema.scoring_projection(batch)
            scored = scorer.score(
                enricher.enrich(unlabeled), extra_columns=("produced_at",)
            )
            (
                serializer.to_kafka_records(scored)
                .write.format("kafka")
                .option("kafka.bootstrap.servers", bootstrap)
                .option("topic", topic)
                .save()
            )

        return (
            valid.writeStream.foreachBatch(score_batch)
            .option("checkpointLocation", f"{self._checkpoint_root}/scores-enriched")
            .trigger(processingTime=self._trigger)
            .start()
        )


def parse_args(argv: Optional[List[str]] = None) -> Any:
    import argparse

    from fraudpipe.streaming.job import parse_args as base_parse_args

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default="hdfs://namenode:8020/models/gbt_v2")
    parser.add_argument("--scores-topic", default="fraud-scores-enriched")
    parser.add_argument("--profiles-path",
                        default="hdfs://namenode:8020/data/profiles/parquet")
    parser.add_argument("--velocity-window-seconds", type=int, default=86400)
    args, rest = parser.parse_known_args(argv)
    return args, base_parse_args(rest)


def main(argv: Optional[List[str]] = None) -> int:
    enriched_args, base_args = parse_args(argv)
    EnrichedScoringStreamJob(
        model_path=enriched_args.model_path,
        scores_topic=enriched_args.scores_topic,
        profiles_path=enriched_args.profiles_path,
        velocity_window_seconds=enriched_args.velocity_window_seconds,
        kafka_bootstrap=base_args.kafka_bootstrap,
        input_topic=base_args.input_topic,
        dlq_topic=base_args.dlq_topic,
        raw_sink_path=base_args.raw_sink_path,
        checkpoint_root=base_args.checkpoint_root,
        trigger_seconds=base_args.trigger_seconds,
        starting_offsets=base_args.starting_offsets,
    ).execute()
    return 0


if __name__ == "__main__":
    sys.exit(main())
