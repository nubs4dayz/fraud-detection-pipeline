"""Model serving (FR-10/FR-11): one scorer, used verbatim by BOTH the
streaming job and the batch scoring job — sharing this exact code path is
what makes stream/batch prediction consistency structural.

NFR-5: consumes the label-free projection; never touches is_fraud.
Python 3.10-compatible: runs inside the Spark image.
"""
from __future__ import annotations

import json
from typing import Optional, Tuple

from fraudpipe.ml.features import FeatureEngineer
from fraudpipe.ml.train import FraudModelPipeline
from pyspark.ml import PipelineModel
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F


class TransactionScorer:
    def __init__(
        self,
        *,
        model: PipelineModel,
        threshold: float,
        engineer: Optional[FeatureEngineer] = None,
    ) -> None:
        self._model = model
        self._threshold = threshold
        self._pipeline = FraudModelPipeline(engineer=engineer)

    @classmethod
    def load(
        cls,
        spark: SparkSession,
        model_path: str,
        *,
        engineer: Optional[FeatureEngineer] = None,
    ) -> "TransactionScorer":
        """Load the PipelineModel and the threshold stored beside it."""
        model = PipelineModel.load(model_path)
        meta_json = spark.read.text(model_path + "_meta").collect()[0][0]
        threshold = float(json.loads(meta_json)["threshold"])
        return cls(model=model, threshold=threshold, engineer=engineer)

    @property
    def threshold(self) -> float:
        return self._threshold

    def score(self, df: DataFrame, *, extra_columns: Tuple[str, ...] = ()) -> DataFrame:
        """Envelope-shaped records → {event_id, score, is_fraud_pred}.

        extra_columns are carried through untouched (e.g. produced_at, so the
        streaming layer can compute latency without a join).
        """
        scored = self._pipeline.score(self._model, df)
        return scored.select(
            "event_id",
            "score",
            (F.col("score") >= F.lit(self._threshold)).cast("int").alias("is_fraud_pred"),
            *extra_columns,
        )
