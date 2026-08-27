"""Batch scoring (M3, FR-11): score an arbitrary Hive partition range with
the SAME TransactionScorer the stream uses, then (optionally) verify the
stream's own output for those events matches prediction-for-prediction.

  spark-submit ... src/fraudpipe/batch/score.py --start 2026-07-12 --end 2026-07-12 \
      --compare-with-stream        # reads back the fraud-scores topic

Python 3.10-compatible: runs inside the Spark image.
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict, List, Optional

from fraudpipe.batch.consistency import ConsistencyChecker
from fraudpipe.ml.scorer import TransactionScorer
from fraudpipe.spark_job import SparkJob
from fraudpipe.streaming.transforms import EnvelopeSchema
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql import types as T

SCORE_SCHEMA = T.StructType(
    [
        T.StructField("event_id", T.StringType()),
        T.StructField("score", T.DoubleType()),
        T.StructField("is_fraud_pred", T.IntegerType()),
        T.StructField("latency_ms", T.LongType()),
        T.StructField("model", T.StringType()),
    ]
)


class BatchScoringJob(SparkJob):
    def __init__(
        self,
        *,
        model_path: str,
        start: str,
        end: str,
        table: str = "fraud.transactions_raw",
        output_path: str = "hdfs://namenode:8020/data/scores/batch",
        compare_with_stream: bool = False,
        scores_topic: str = "fraud-scores",
        kafka_bootstrap: str = "kafka:19092",
        hive_metastore_uri: str = "thrift://metastore:9083",
    ) -> None:
        super().__init__(app_name="fraudpipe-batch-score",
                         hive_metastore_uri=hive_metastore_uri)
        self._model_path = model_path
        self._start = start
        self._end = end
        self._table = table
        self._output_path = output_path
        self._compare_with_stream = compare_with_stream
        self._scores_topic = scores_topic
        self._kafka_bootstrap = kafka_bootstrap

    def run(self) -> None:
        # the streaming sink adds partition directories behind the metastore's
        # back — discover them before reading, or fresh dates score 0 rows
        self.spark.sql(f"MSCK REPAIR TABLE {self._table}")
        df = self.spark.table(self._table).filter(
            (F.col("dt") >= self._start) & (F.col("dt") <= self._end)
        )
        # NFR-5: batch scoring reads the same label-free projection as the stream
        unlabeled = EnvelopeSchema.scoring_projection(df)

        scorer = TransactionScorer.load(self.spark, self._model_path)
        scored = scorer.score(unlabeled).cache()
        scored.write.mode("overwrite").parquet(self._output_path)

        report: Dict[str, Any] = {
            "range": [self._start, self._end],
            "scored": scored.count(),
            "flagged_fraud": scored.filter(F.col("is_fraud_pred") == 1).count(),
            "output_path": self._output_path,
        }

        if self._compare_with_stream:
            stream_scores = self._read_stream_scores()
            # only same-model-generation scores are comparable — pre-retrain
            # scores in the topic (or payloads without a model field) are
            # counted as stale, not as disagreements
            current = stream_scores.filter(F.col("model") == self._model_path)
            report["stale_model_scores"] = (
                stream_scores.count() - current.count()
            )
            report["consistency"] = ConsistencyChecker().compare(
                current.drop("model"), scored
            )

        # persist beside the scores so the demo console can render it
        self.spark.createDataFrame([(json.dumps(report),)], ["json"]) \
            .coalesce(1).write.mode("overwrite").text(self._output_path + "_meta")

        print("=== BATCH SCORING REPORT ===")
        print(json.dumps(report, indent=2))
        if self._compare_with_stream and not report["consistency"]["consistent"]:
            raise SystemExit("FR-11 violation: stream and batch predictions disagree")

    def _read_stream_scores(self) -> DataFrame:
        raw = (
            self.spark.read.format("kafka")
            .option("kafka.bootstrap.servers", self._kafka_bootstrap)
            .option("subscribe", self._scores_topic)
            .option("startingOffsets", "earliest")
            .load()
        )
        return raw.select(
            F.from_json(F.col("value").cast("string"), SCORE_SCHEMA).alias("p")
        ).select("p.event_id", "p.score", "p.is_fraud_pred", "p.model")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default="hdfs://namenode:8020/models/gbt")
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--table", default="fraud.transactions_raw")
    parser.add_argument("--output-path", default="hdfs://namenode:8020/data/scores/batch")
    parser.add_argument("--compare-with-stream", action="store_true")
    parser.add_argument("--scores-topic", default="fraud-scores")
    parser.add_argument("--kafka-bootstrap", default="kafka:19092")
    parser.add_argument("--metastore-uri", default="thrift://metastore:9083")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    BatchScoringJob(
        model_path=args.model_path,
        start=args.start,
        end=args.end,
        table=args.table,
        output_path=args.output_path,
        compare_with_stream=args.compare_with_stream,
        scores_topic=args.scores_topic,
        kafka_bootstrap=args.kafka_bootstrap,
        hive_metastore_uri=args.metastore_uri,
    ).execute()
    return 0


if __name__ == "__main__":
    sys.exit(main())
