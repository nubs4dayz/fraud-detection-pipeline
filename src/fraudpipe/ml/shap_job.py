"""SHAP explainability (PRD v2 §3.5, FR-16).

shap.TreeExplainer reads the PySpark GBT's trees directly (driver-side,
pandas rows, check_additivity off — the flag needs predict calls Spark
doesn't expose). Values are in the GBT's margin space, which preserves
ranking and sign — exactly what a which-features-matter chart needs.

The job explains BOTH models on seeded test-period samples and persists a
JSON summary the demo console renders.

Python 3.10-compatible: runs inside the Spark image (shap/pandas layer).
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict, List, Optional

import numpy as np

from fraudpipe.ml.enriched_features import EnrichedFeatureEngineer, ProfileJoiner
from fraudpipe.ml.train import FraudModelPipeline
from fraudpipe.ml.velocity import VelocityFeature
from fraudpipe.spark_job import SparkJob
from pyspark.ml import PipelineModel
from pyspark.sql import DataFrame
from pyspark.sql import functions as F


class ShapSummarizer:
    """SHAP value matrix (rows × features) → ranked per-feature summary."""

    def summarize(
        self, values: "np.ndarray[Any, Any]", feature_names: List[str]
    ) -> List[Dict[str, Any]]:
        if values.shape[1] != len(feature_names):
            raise ValueError(
                f"{values.shape[1]} SHAP columns vs {len(feature_names)} names"
            )
        summary: List[Dict[str, Any]] = [
            {
                "name": name,
                "mean_abs_shap": float(np.abs(values[:, i]).mean()),
                "mean_shap": float(values[:, i].mean()),
            }
            for i, name in enumerate(feature_names)
        ]
        summary.sort(key=lambda f: float(f["mean_abs_shap"]), reverse=True)
        return summary


class SparkTreeShap:
    """TreeExplainer over a fitted fraudpipe PipelineModel."""

    def __init__(self, *, pipeline: FraudModelPipeline) -> None:
        self._pipeline = pipeline

    def explain(
        self,
        model: PipelineModel,
        df: DataFrame,
        *,
        sample_size: int = 2000,
        seed: int = 42,
    ) -> List[Dict[str, Any]]:
        import shap  # type: ignore[import-untyped]  # no py.typed marker

        engineer = self._pipeline.engineer
        assembler: Any = model.stages[-2]  # VectorAssembler defines the order
        feature_names = list(assembler.getInputCols())

        indexed = engineer.with_features(df)
        for stage in model.stages[:-2]:    # indexer, decat — not assembler/gbt
            indexed = stage.transform(indexed)

        fraction = min(1.0, sample_size / max(indexed.count(), 1))
        pdf: Any = (
            indexed.sample(fraction=fraction, seed=seed)
            .limit(sample_size)
            .select(*feature_names)
            .toPandas()
        )
        sample = pdf.astype("float64")

        gbt = model.stages[-1]             # the GBTClassificationModel
        explainer = shap.TreeExplainer(gbt)
        values = np.asarray(
            explainer.shap_values(sample, check_additivity=False)
        )
        return ShapSummarizer().summarize(values, feature_names)


class ShapExplainerJob(SparkJob):
    """FR-16: explain v1 and v2 on identical-period samples, persist JSON."""

    def __init__(
        self,
        *,
        table: str = "fraud.transactions_raw",
        v1_model_path: str = "hdfs://namenode:8020/models/gbt",
        v2_model_path: str = "hdfs://namenode:8020/models/gbt_v2",
        profiles_path: str = "hdfs://namenode:8020/data/profiles/parquet",
        output_path: str = "hdfs://namenode:8020/models/shap_meta",
        test_start: str = "2020-06-21",
        test_end: str = "2020-12-31",
        sample_size: int = 2000,
        seed: int = 42,
        hive_metastore_uri: str = "thrift://metastore:9083",
    ) -> None:
        super().__init__(app_name="fraudpipe-shap",
                         hive_metastore_uri=hive_metastore_uri)
        self._table = table
        self._v1_model_path = v1_model_path
        self._v2_model_path = v2_model_path
        self._profiles_path = profiles_path
        self._output_path = output_path
        self._test_start = test_start
        self._test_end = test_end
        self._sample_size = sample_size
        self._seed = seed

    def run(self) -> None:
        test = self.spark.table(self._table).filter(
            (F.col("dt") >= self._test_start) & (F.col("dt") <= self._test_end)
        ).drop("is_fraud")

        report: Dict[str, Any] = {"sample_size": self._sample_size}

        report["v1"] = self._explain(
            self._v1_model_path, FraudModelPipeline(), test
        )

        profiles = self.spark.read.parquet(self._profiles_path)
        enriched = ProfileJoiner(profiles).join(
            VelocityFeature().with_training_velocity(test)
        )
        report["v2"] = self._explain(
            self._v2_model_path,
            FraudModelPipeline(engineer=EnrichedFeatureEngineer()),
            enriched,
        )

        self.spark.createDataFrame([(json.dumps(report),)], ["json"]) \
            .coalesce(1).write.mode("overwrite").text(self._output_path)

        print("=== SHAP REPORT ===")
        print(json.dumps(report, indent=2))

    def _explain(
        self, model_path: str, pipeline: FraudModelPipeline, df: DataFrame
    ) -> Optional[List[Dict[str, Any]]]:
        try:
            model = PipelineModel.load(model_path)
        except Exception:
            return None
        return SparkTreeShap(pipeline=pipeline).explain(
            model, df, sample_size=self._sample_size, seed=self._seed
        )


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-size", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-path", default="hdfs://namenode:8020/models/shap_meta")
    parser.add_argument("--metastore-uri", default="thrift://metastore:9083")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    ShapExplainerJob(
        sample_size=args.sample_size,
        seed=args.seed,
        output_path=args.output_path,
        hive_metastore_uri=args.metastore_uri,
    ).execute()
    return 0


if __name__ == "__main__":
    sys.exit(main())
