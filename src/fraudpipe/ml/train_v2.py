"""v2 training (PRD v2, FR-21): the context-enriched model.

Same algorithm, same leakage-free split, same threshold discipline as v1 —
the features are the only variable. The report therefore contains BOTH
models' test metrics: the v1-vs-v2 uplift (or its absence) is one table.

  spark-submit ... src/fraudpipe/ml/train_v2.py

Python 3.10-compatible: runs inside the Spark image.
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict, List, Optional

from fraudpipe.ml.enriched_features import EnrichedFeatureEngineer, ProfileJoiner
from fraudpipe.ml.scorer import TransactionScorer
from fraudpipe.ml.train import (
    ClassWeighter,
    FraudModelPipeline,
    ModelEvaluator,
    ThresholdSelector,
    TimeSplitter,
)
from fraudpipe.ml.velocity import VelocityFeature
from fraudpipe.spark_job import SparkJob
from pyspark.sql import DataFrame
from pyspark.sql import functions as F


class TrainingV2Job(SparkJob):
    def __init__(
        self,
        *,
        table: str = "fraud.transactions_raw",
        profiles_path: str = "hdfs://namenode:8020/data/profiles/parquet",
        v1_model_path: str = "hdfs://namenode:8020/models/gbt",
        model_path: str = "hdfs://namenode:8020/models/gbt_v2",
        train_start: str = "2019-01-01",
        val_cutoff: str = "2020-05-01",
        test_cutoff: str = "2020-06-21",
        test_end: str = "2020-12-31",
        velocity_window_seconds: int = 86400,
        max_iter: int = 50,
        max_depth: int = 5,
        seed: int = 42,
        hive_metastore_uri: str = "thrift://metastore:9083",
    ) -> None:
        super().__init__(app_name="fraudpipe-train-v2",
                         hive_metastore_uri=hive_metastore_uri)
        self._table = table
        self._profiles_path = profiles_path
        self._v1_model_path = v1_model_path
        self._model_path = model_path
        self._train_start = train_start
        self._val_cutoff = val_cutoff
        self._test_cutoff = test_cutoff
        self._test_end = test_end
        self._velocity = VelocityFeature(window_seconds=velocity_window_seconds)
        self._pipeline = FraudModelPipeline(
            max_iter=max_iter, max_depth=max_depth, seed=seed,
            engineer=EnrichedFeatureEngineer(),
        )

    def run(self) -> None:
        data = self.spark.table(self._table).filter(
            (F.col("dt") >= self._train_start) & (F.col("dt") <= self._test_end)
        )
        # context: velocity over the full history (window fn is point-in-time
        # correct, so computing it once before splitting cannot leak), then
        # the train-period-only profiles
        profiles = self.spark.read.parquet(self._profiles_path)
        # the velocity window over 1.85M rows is the expensive lineage; a
        # cache still recomputes it on executor loss, so materialize it to
        # parquet once — every downstream pass (fit, threshold, both
        # evaluations) then reads compact columnar data with no lineage
        staging = self._model_path + "_staging"
        ProfileJoiner(profiles).join(
            self._velocity.with_training_velocity(data)
        ).write.mode("overwrite").parquet(staging)
        enriched = self.spark.read.parquet(staging)

        train_all, test = TimeSplitter(cutoff=self._test_cutoff).split(enriched)
        train, val = TimeSplitter(cutoff=self._val_cutoff).split(train_all)

        model = self._pipeline.fit(
            ClassWeighter(label_col="is_fraud").with_weights(train)
        )
        threshold = ThresholdSelector(label_col="is_fraud").best_f1_threshold(
            self._pipeline.score(model, val)
        )

        evaluator = ModelEvaluator(label_col="is_fraud")
        test_cached = test.cache()
        v2_metrics = evaluator.metrics(self._pipeline.score(model, test_cached))
        v1_metrics = self._evaluate_v1(test_cached, evaluator)

        report: Dict[str, Any] = {
            "model_path": self._model_path,
            "threshold": threshold,
            "features": type(self._pipeline.engineer).FEATURE_NAMES,
            "split": {
                "train": [self._train_start, self._val_cutoff],
                "validation": [self._val_cutoff, self._test_cutoff],
                "test": [self._test_cutoff, self._test_end],
            },
            "metrics_on_test": v2_metrics,          # v2 (this model)
            "v1_metrics_on_test": v1_metrics,       # same rows, v1 model
        }

        model.write().overwrite().save(self._model_path)
        self.spark.createDataFrame([(json.dumps(report),)], ["json"]) \
            .coalesce(1).write.mode("overwrite").text(self._model_path + "_meta")

        print("=== TRAINING V2 REPORT ===")
        print(json.dumps(report, indent=2))

    def _evaluate_v1(
        self, test: DataFrame, evaluator: ModelEvaluator
    ) -> Optional[Dict[str, float]]:
        """Score the identical test rows with the v1 model for the uplift
        table; absent v1 artifacts degrade to null rather than failing."""
        try:
            v1 = TransactionScorer.load(self.spark, self._v1_model_path)
        except Exception:
            return None
        scored = v1.score(test).join(
            test.select("event_id", "is_fraud"), "event_id"
        )
        return evaluator.metrics(scored)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", default="fraud.transactions_raw")
    parser.add_argument("--profiles-path",
                        default="hdfs://namenode:8020/data/profiles/parquet")
    parser.add_argument("--v1-model-path", default="hdfs://namenode:8020/models/gbt")
    parser.add_argument("--model-path", default="hdfs://namenode:8020/models/gbt_v2")
    parser.add_argument("--max-iter", type=int, default=50)
    parser.add_argument("--max-depth", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--velocity-window-seconds", type=int, default=86400)
    parser.add_argument("--metastore-uri", default="thrift://metastore:9083")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    TrainingV2Job(
        table=args.table,
        profiles_path=args.profiles_path,
        v1_model_path=args.v1_model_path,
        model_path=args.model_path,
        velocity_window_seconds=args.velocity_window_seconds,
        max_iter=args.max_iter,
        max_depth=args.max_depth,
        seed=args.seed,
        hive_metastore_uri=args.metastore_uri,
    ).execute()
    return 0


if __name__ == "__main__":
    sys.exit(main())
