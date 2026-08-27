from typing import Iterator

import pytest
from pyspark.sql import Row, SparkSession

from fraudpipe.ml.train import (
    ClassWeighter,
    FraudModelPipeline,
    ModelEvaluator,
    ThresholdSelector,
    TimeSplitter,
)


@pytest.fixture(scope="module")
def spark() -> Iterator[SparkSession]:
    session = (
        SparkSession.builder.master("local[2]")
        .appName("training-tests")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    yield session
    session.stop()


class TestTimeSplitter:
    def test_splits_on_cutoff_date_train_strictly_before(self, spark: SparkSession) -> None:
        df = spark.createDataFrame(
            [("a", "2020-06-20"), ("b", "2020-06-21"), ("c", "2020-07-01")],
            ["trans_num", "dt"],
        )
        train, test = TimeSplitter(cutoff="2020-06-21").split(df)

        assert [r.trans_num for r in train.collect()] == ["a"]
        assert {r.trans_num for r in test.collect()} == {"b", "c"}


class TestClassWeighter:
    def test_balances_positive_class_by_neg_pos_ratio(self, spark: SparkSession) -> None:
        df = spark.createDataFrame(
            [(0,), (0,), (0,), (0,), (1,)], ["is_fraud"]
        )
        weighted = ClassWeighter(label_col="is_fraud").with_weights(df)

        rows = weighted.collect()
        assert all(r.weight == pytest.approx(1.0) for r in rows if r.is_fraud == 0)
        assert all(r.weight == pytest.approx(4.0) for r in rows if r.is_fraud == 1)


class TestModelEvaluator:
    def test_perfect_separation_gives_auc_1(self, spark: SparkSession) -> None:
        scored = spark.createDataFrame(
            [(0.9, 1), (0.8, 1), (0.2, 0), (0.1, 0)], ["score", "is_fraud"]
        )
        metrics = ModelEvaluator(label_col="is_fraud").metrics(scored)

        assert metrics["auc_pr"] == pytest.approx(1.0)
        assert metrics["auc_roc"] == pytest.approx(1.0)

    def test_precision_and_recall_at_k(self, spark: SparkSession) -> None:
        # top-3 by score contains 2 frauds; 3 frauds total
        scored = spark.createDataFrame(
            [(0.9, 1), (0.8, 0), (0.7, 1), (0.3, 1), (0.2, 0), (0.1, 0)],
            ["score", "is_fraud"],
        )
        metrics = ModelEvaluator(label_col="is_fraud", ks=[3]).metrics(scored)

        assert metrics["precision_at_3"] == pytest.approx(2 / 3)
        assert metrics["recall_at_3"] == pytest.approx(2 / 3)


class TestThresholdSelector:
    def test_picks_threshold_separating_obvious_classes(self, spark: SparkSession) -> None:
        scored = spark.createDataFrame(
            [(0.95, 1), (0.9, 1), (0.15, 0), (0.1, 0), (0.05, 0)],
            ["score", "is_fraud"],
        )
        threshold = ThresholdSelector(label_col="is_fraud").best_f1_threshold(scored)

        assert 0.15 < threshold <= 0.9  # anything separating the groups


class TestFraudModelPipeline:
    def test_fit_and_score_learns_separable_pattern(self, spark: SparkSession) -> None:
        # fraud iff amount is huge — a pattern GBT must nail
        rows = []
        for i in range(60):
            fraud = i % 3 == 0
            rows.append(Row(
                event_id=f"e{i}", trans_num=f"t{i}",
                ts=f"2020-01-{(i % 28) + 1:02d}T10:00:00",
                cc_num_hash="h", merchant="m",
                category="misc_net" if fraud else "grocery_pos",
                amt=5000.0 + i if fraud else 20.0 + i,
                lat=41.0, long=21.0,
                merch_lat=45.0 if fraud else 41.0, merch_long=21.0,
                city_pop=1000, job="j", dob="1990-01-01",
                dt=f"2020-01-{(i % 28) + 1:02d}",
                is_fraud=1 if fraud else 0,
            ))
        df = spark.createDataFrame(rows)

        pipeline = FraudModelPipeline(max_iter=5, max_depth=3, seed=42)
        model = pipeline.fit(df)
        scored = pipeline.score(model, df)

        assert "score" in scored.columns
        assert "event_id" in scored.columns
        metrics = ModelEvaluator(label_col="is_fraud").metrics(scored)
        assert metrics["auc_pr"] > 0.95  # trivially separable

    def test_scoring_needs_no_label_column(self, spark: SparkSession) -> None:
        # NFR-5: the fitted model scores the label-free projection
        rows = [Row(
            event_id="e", trans_num="t", ts="2020-01-01T10:00:00",
            cc_num_hash="h", merchant="m", category="misc_net",
            amt=10.0, lat=41.0, long=21.0, merch_lat=41.0, merch_long=21.0,
            city_pop=1000, job="j", dob="1990-01-01", dt="2020-01-01",
            is_fraud=i % 2,
        ) for i in range(10)]
        df = spark.createDataFrame(rows)
        pipeline = FraudModelPipeline(max_iter=2, max_depth=2, seed=1)
        model = pipeline.fit(df)

        unlabeled = df.drop("is_fraud")
        scored = pipeline.score(model, unlabeled)

        assert scored.count() == 10
        assert "is_fraud" not in scored.columns
