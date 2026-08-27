import json
from pathlib import Path
from typing import Iterator

import pytest
from pyspark.ml import PipelineModel
from pyspark.sql import Row, SparkSession

from fraudpipe.ml.scorer import TransactionScorer
from fraudpipe.ml.train import FraudModelPipeline


@pytest.fixture(scope="module")
def spark() -> Iterator[SparkSession]:
    session = (
        SparkSession.builder.master("local[2]")
        .appName("scorer-tests")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    yield session
    session.stop()


def envelope_rows(n: int = 40) -> list[Row]:
    rows = []
    for i in range(n):
        fraud = i % 4 == 0
        rows.append(Row(
            event_id=f"e{i}", trans_num=f"t{i}",
            ts=f"2020-02-{(i % 28) + 1:02d}T03:00:00",
            cc_num_hash="h", merchant="m",
            category="misc_net" if fraud else "grocery_pos",
            amt=8000.0 + i if fraud else 15.0 + i,
            lat=41.0, long=21.0,
            merch_lat=44.0 if fraud else 41.0, merch_long=21.0,
            city_pop=1000, job="j", dob="1985-06-01",
            dt=f"2020-02-{(i % 28) + 1:02d}",
            is_fraud=1 if fraud else 0,
        ))
    return rows


@pytest.fixture(scope="module")
def fitted_model(spark: SparkSession) -> PipelineModel:
    df = spark.createDataFrame(envelope_rows())
    return FraudModelPipeline(max_iter=5, max_depth=3, seed=42).fit(df)


class TestTransactionScorer:
    def test_emits_fr10_payload_shape(self, spark: SparkSession, fitted_model: PipelineModel) -> None:
        scorer = TransactionScorer(model=fitted_model, threshold=0.5)
        unlabeled = spark.createDataFrame(envelope_rows()).drop("is_fraud")

        out = scorer.score(unlabeled)

        assert set(out.columns) == {"event_id", "score", "is_fraud_pred"}
        row = out.collect()[0]
        assert 0.0 <= row.score <= 1.0
        assert row.is_fraud_pred in (0, 1)

    def test_threshold_drives_prediction(self, spark: SparkSession, fitted_model: PipelineModel) -> None:
        unlabeled = spark.createDataFrame(envelope_rows()).drop("is_fraud")

        lenient = TransactionScorer(model=fitted_model, threshold=0.01).score(unlabeled)
        strict = TransactionScorer(model=fitted_model, threshold=0.99).score(unlabeled)

        assert lenient.agg({"is_fraud_pred": "sum"}).collect()[0][0] >= \
               strict.agg({"is_fraud_pred": "sum"}).collect()[0][0]

    def test_round_trips_through_disk_with_metadata(self, spark: SparkSession, fitted_model: PipelineModel, tmp_path: Path) -> None:
        model_path = str(tmp_path / "model")
        fitted_model.write().overwrite().save(model_path)
        meta = {"threshold": 0.7}
        spark.createDataFrame([(json.dumps(meta),)], ["json"]) \
            .coalesce(1).write.mode("overwrite").text(model_path + "_meta")

        scorer = TransactionScorer.load(spark, model_path)

        assert scorer.threshold == pytest.approx(0.7)
        unlabeled = spark.createDataFrame(envelope_rows()).drop("is_fraud")
        direct = TransactionScorer(model=fitted_model, threshold=0.7).score(unlabeled)
        loaded = scorer.score(unlabeled)
        assert {(r.event_id, r.is_fraud_pred) for r in direct.collect()} == \
               {(r.event_id, r.is_fraud_pred) for r in loaded.collect()}


class TestScorerPassthrough:
    def test_extra_columns_survive_for_latency_computation(self, spark: SparkSession, fitted_model: PipelineModel) -> None:
        scorer = TransactionScorer(model=fitted_model, threshold=0.5)
        df = spark.createDataFrame(envelope_rows()).drop("is_fraud") \
            .withColumn("produced_at", __import__("pyspark").sql.functions.lit("2026-07-12T10:00:00+00:00"))

        out = scorer.score(df, extra_columns=("produced_at",))

        assert set(out.columns) == {"event_id", "score", "is_fraud_pred", "produced_at"}
