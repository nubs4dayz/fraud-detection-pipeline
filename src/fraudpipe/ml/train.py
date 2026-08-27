"""Model training for FR-8/FR-9.

Composable pieces (each unit-tested in isolation):
  TimeSplitter        — leakage-free time-based split on dt
  ClassWeighter       — imbalance via balanced class weights (weightCol)
  FraudModelPipeline  — features → StringIndexer(category) → VectorAssembler → GBT
  ModelEvaluator      — AUC-PR (primary), AUC-ROC, precision/recall@k
  ThresholdSelector   — decision threshold maximizing F1 on a validation slice
  TrainingJob         — orchestrates: Hive → split → fit → evaluate → save

Python 3.10-compatible: runs inside the Spark image.
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Dict, List, Literal, Optional, Tuple

from fraudpipe.ml.features import FeatureEngineer
from fraudpipe.spark_job import SparkJob
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import GBTClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import SQLTransformer, StringIndexer, VectorAssembler
from pyspark.sql import DataFrame
from pyspark.sql import functions as F


class TimeSplitter:
    """Train = strictly before cutoff, test = cutoff onward. Random splits
    leak future behavior into training (PRD FR-8 forbids them)."""

    def __init__(self, *, cutoff: str) -> None:
        self._cutoff = cutoff

    def split(self, df: DataFrame) -> Tuple[DataFrame, DataFrame]:
        return (
            df.filter(F.col("dt") < self._cutoff),
            df.filter(F.col("dt") >= self._cutoff),
        )


class ClassWeighter:
    """Adds `weight`: negatives 1.0, positives n_neg/n_pos (balanced)."""

    def __init__(self, *, label_col: str) -> None:
        self._label_col = label_col

    def with_weights(self, df: DataFrame) -> DataFrame:
        counts = dict(
            df.groupBy(self._label_col).count().rdd.map(tuple).collect()
        )
        pos_weight = counts.get(0, 0) / max(counts.get(1, 1), 1)
        return df.withColumn(
            "weight",
            F.when(F.col(self._label_col) == 1, F.lit(float(pos_weight)))
            .otherwise(F.lit(1.0)),
        )


class FraudModelPipeline:
    """Owns the Spark ML pipeline shape; fit() and score() are the only API.

    The feature engineer is injectable: the default is the v1 stateless
    engineer; passing EnrichedFeatureEngineer yields the v2 feature space
    (its class-level FEATURE_NAMES drives the assembler)."""

    def __init__(
        self,
        *,
        max_iter: int = 50,
        max_depth: int = 5,
        seed: int = 42,
        engineer: Optional[FeatureEngineer] = None,
    ) -> None:
        self._max_iter = max_iter
        self._max_depth = max_depth
        self._seed = seed
        self._engineer = engineer if engineer is not None else FeatureEngineer()

    @property
    def engineer(self) -> FeatureEngineer:
        return self._engineer

    def _pipeline(self, *, weighted: bool) -> Pipeline:
        indexer = StringIndexer(
            inputCol="category", outputCol="category_idx", handleInvalid="keep"
        )
        # cast away StringIndexer's nominal metadata: the GBT then splits the
        # index ordinally (frequency-ordered, so still meaningful) instead of
        # emitting CategoricalSplit nodes, which shap's pyspark tree parser
        # cannot read (FR-16)
        decat = SQLTransformer(
            statement="SELECT *, CAST(category_idx AS DOUBLE) AS category_ord "
                      "FROM __THIS__"
        )
        assembler = VectorAssembler(
            inputCols=type(self._engineer).FEATURE_NAMES + ["category_ord"],
            outputCol="features",
            handleInvalid="keep",
        )
        gbt = GBTClassifier(
            labelCol="is_fraud",
            featuresCol="features",
            maxIter=self._max_iter,
            maxDepth=self._max_depth,
            seed=self._seed,
        )
        if weighted:
            gbt.setWeightCol("weight")
        return Pipeline(stages=[indexer, decat, assembler, gbt])

    def fit(self, train: DataFrame) -> PipelineModel:
        featured = self._engineer.with_features(train)
        weighted = "weight" in featured.columns
        return self._pipeline(weighted=weighted).fit(featured)

    def score(self, model: PipelineModel, df: DataFrame) -> DataFrame:
        """Adds `score` = P(fraud). Works with or without the label column."""
        featured = self._engineer.with_features(df)
        prob_of_fraud = F.udf(lambda v: float(v[1]), "double")
        scored = model.transform(featured).withColumn(
            "score", prob_of_fraud(F.col("probability"))
        )
        return scored.drop("features", "rawPrediction", "probability",
                           "prediction", "category_idx", "category_ord")


class ModelEvaluator:
    """FR-9 metrics on a DataFrame with `score` + label columns."""

    def __init__(self, *, label_col: str, ks: Optional[List[int]] = None) -> None:
        self._label_col = label_col
        self._ks = ks or [100, 500, 1000]

    def metrics(self, scored: DataFrame) -> Dict[str, float]:
        scored = scored.cache()
        out: Dict[str, float] = {
            "auc_pr": self._area_metric(scored, "areaUnderPR"),
            "auc_roc": self._area_metric(scored, "areaUnderROC"),
        }

        total_fraud = scored.filter(F.col(self._label_col) == 1).count()
        for k in self._ks:
            top_k = scored.orderBy(F.desc("score")).limit(k)
            fraud_in_k = top_k.filter(F.col(self._label_col) == 1).count()
            out[f"precision_at_{k}"] = fraud_in_k / k
            out[f"recall_at_{k}"] = fraud_in_k / max(total_fraud, 1)
        return out

    def _area_metric(
        self,
        scored: DataFrame,
        metric: Literal["areaUnderROC", "areaUnderPR"],
    ) -> float:
        return BinaryClassificationEvaluator(
            rawPredictionCol="score",
            labelCol=self._label_col,
            metricName=metric,
        ).evaluate(scored)


class ThresholdSelector:
    """Chooses the operating threshold by max F1 over a score grid —
    on VALIDATION data, never on test."""

    def __init__(self, *, label_col: str, grid_steps: int = 99) -> None:
        self._label_col = label_col
        self._grid_steps = grid_steps

    def best_f1_threshold(self, scored: DataFrame) -> float:
        pairs = scored.select("score", self._label_col).collect()
        scores = [r.score for r in pairs]
        labels = [r[self._label_col] for r in pairs]
        total_pos = sum(labels) or 1

        best_t, best_f1 = 0.5, -1.0
        for i in range(1, self._grid_steps + 1):
            t = i / (self._grid_steps + 1)
            tp = sum(1 for s, y in zip(scores, labels) if s >= t and y == 1)
            fp = sum(1 for s, y in zip(scores, labels) if s >= t and y == 0)
            if tp + fp == 0:
                continue
            precision = tp / (tp + fp)
            recall = tp / total_pos
            if precision + recall == 0:
                continue
            f1 = 2 * precision * recall / (precision + recall)
            if f1 > best_f1:
                best_t, best_f1 = t, f1
        return best_t


class TrainingJob(SparkJob):
    """FR-8: Hive → time split → weighted GBT → FR-9 metrics → HDFS artifacts."""

    def __init__(
        self,
        *,
        table: str = "fraud.transactions_raw",
        train_start: str = "2019-01-01",
        test_cutoff: str = "2020-06-21",
        test_end: str = "2020-12-31",
        val_cutoff: str = "2020-05-01",
        model_path: str = "hdfs://namenode:8020/models/gbt",
        max_iter: int = 50,
        max_depth: int = 5,
        seed: int = 42,
        hive_metastore_uri: str = "thrift://metastore:9083",
    ) -> None:
        super().__init__(app_name="fraudpipe-train",
                         hive_metastore_uri=hive_metastore_uri)
        self._table = table
        self._train_start = train_start
        self._test_cutoff = test_cutoff
        self._test_end = test_end
        self._val_cutoff = val_cutoff
        self._model_path = model_path
        self._pipeline = FraudModelPipeline(
            max_iter=max_iter, max_depth=max_depth, seed=seed
        )

    def run(self) -> None:
        data = self.spark.table(self._table).filter(
            (F.col("dt") >= self._train_start) & (F.col("dt") <= self._test_end)
        )
        train_all, test = TimeSplitter(cutoff=self._test_cutoff).split(data)
        train, val = TimeSplitter(cutoff=self._val_cutoff).split(train_all)

        weighted_train = ClassWeighter(label_col="is_fraud").with_weights(train)
        model = self._pipeline.fit(weighted_train)

        val_scored = self._pipeline.score(model, val)
        threshold = ThresholdSelector(label_col="is_fraud").best_f1_threshold(val_scored)

        test_scored = self._pipeline.score(model, test)
        metrics = ModelEvaluator(label_col="is_fraud").metrics(test_scored)

        report = {
            "model_path": self._model_path,
            "threshold": threshold,
            "split": {
                "train": [self._train_start, self._val_cutoff],
                "validation": [self._val_cutoff, self._test_cutoff],
                "test": [self._test_cutoff, self._test_end],
            },
            "train_rows": train.count(),
            "test_rows": test_scored.count(),
            "metrics_on_test": metrics,
        }

        model.write().overwrite().save(self._model_path)
        # metadata (threshold etc.) rides next to the model on HDFS
        self.spark.createDataFrame([(json.dumps(report),)], ["json"]) \
            .coalesce(1).write.mode("overwrite").text(self._model_path + "_meta")

        print("=== TRAINING REPORT ===")
        print(json.dumps(report, indent=2))


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", default="fraud.transactions_raw")
    parser.add_argument("--train-start", default="2019-01-01")
    parser.add_argument("--val-cutoff", default="2020-05-01")
    parser.add_argument("--test-cutoff", default="2020-06-21")
    parser.add_argument("--test-end", default="2020-12-31")
    parser.add_argument("--model-path", default="hdfs://namenode:8020/models/gbt")
    parser.add_argument("--max-iter", type=int, default=50)
    parser.add_argument("--max-depth", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--metastore-uri", default="thrift://metastore:9083")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    TrainingJob(
        table=args.table,
        train_start=args.train_start,
        val_cutoff=args.val_cutoff,
        test_cutoff=args.test_cutoff,
        test_end=args.test_end,
        model_path=args.model_path,
        max_iter=args.max_iter,
        max_depth=args.max_depth,
        seed=args.seed,
        hive_metastore_uri=args.metastore_uri,
    ).execute()
    return 0


if __name__ == "__main__":
    sys.exit(main())
