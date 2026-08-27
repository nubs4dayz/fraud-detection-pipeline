"""Speed layer with live model scoring (M3, FR-10).

Extends the Checkpoint-1 streaming job with a fourth sink:

  valid ─► label-free projection ─► TransactionScorer ─► Kafka `fraud-scores`
           (NFR-5)                   (same scorer as batch — FR-11)

Submit:
  spark-submit --master spark://spark-master:7077 \
    --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.8 \
    src/fraudpipe/streaming/scoring_job.py --model-path hdfs://namenode:8020/models/gbt

Python 3.10-compatible: runs inside the Spark image.
"""
from __future__ import annotations

import argparse
import sys
from typing import Any, List, Optional, Tuple

from fraudpipe.ml.scorer import TransactionScorer
from fraudpipe.streaming.job import TransactionStreamJob, parse_args as base_parse_args
from fraudpipe.streaming.score_payload import ScorePayloadSerializer
from fraudpipe.streaming.transforms import EnvelopeSchema, ParsedStream
from pyspark.sql import DataFrame
from pyspark.sql.streaming.query import StreamingQuery


class ScoringStreamJob(TransactionStreamJob):
    def __init__(self, *, model_path: str, scores_topic: str = "fraud-scores", **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._model_path = model_path
        self._scores_topic = scores_topic
        self._serializer = ScorePayloadSerializer(model_id=model_path)

    def _start_queries(self, parsed: ParsedStream) -> List[StreamingQuery]:
        queries = super()._start_queries(parsed)
        queries.append(self._write_scores(parsed.valid))
        return queries

    def _write_scores(self, valid: DataFrame) -> StreamingQuery:
        scorer = TransactionScorer.load(self.spark, self._model_path)
        # NFR-5: the model never sees the label column
        unlabeled = EnvelopeSchema.scoring_projection(valid)
        scored = scorer.score(unlabeled, extra_columns=("produced_at",))
        records = self._serializer.to_kafka_records(scored)
        return (
            records.writeStream.format("kafka")
            .option("kafka.bootstrap.servers", self._kafka_bootstrap)
            .option("topic", self._scores_topic)
            .option("checkpointLocation", f"{self._checkpoint_root}/scores")
            .trigger(processingTime=self._trigger)
            .outputMode("append")
            .start()
        )


def parse_args(
    argv: Optional[List[str]] = None,
) -> Tuple[argparse.Namespace, argparse.Namespace]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default="hdfs://namenode:8020/models/gbt")
    parser.add_argument("--scores-topic", default="fraud-scores")
    args, rest = parser.parse_known_args(argv)
    return args, base_parse_args(rest)


def main(argv: Optional[List[str]] = None) -> int:
    scoring_args, base_args = parse_args(argv)
    ScoringStreamJob(
        model_path=scoring_args.model_path,
        scores_topic=scoring_args.scores_topic,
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
