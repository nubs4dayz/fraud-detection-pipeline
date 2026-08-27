from typing import Iterator

import numpy as np
import pytest
from pyspark.sql import Row, SparkSession

from fraudpipe.ml.shap_job import ShapSummarizer


class TestShapSummarizer:
    def test_summarizes_mean_abs_and_mean_signed_per_feature(self) -> None:
        values = np.array([
            [0.5, -1.0, 0.0],
            [-0.5, -3.0, 0.0],
        ])
        summary = ShapSummarizer().summarize(values, ["amt", "geo_km", "hour"])

        by_name = {f["name"]: f for f in summary}
        assert by_name["amt"]["mean_abs_shap"] == pytest.approx(0.5)
        assert by_name["amt"]["mean_shap"] == pytest.approx(0.0)
        assert by_name["geo_km"]["mean_abs_shap"] == pytest.approx(2.0)
        assert by_name["geo_km"]["mean_shap"] == pytest.approx(-2.0)

    def test_orders_features_by_importance_descending(self) -> None:
        values = np.array([[0.1, 5.0, 1.0]])
        summary = ShapSummarizer().summarize(values, ["a", "b", "c"])

        assert [f["name"] for f in summary] == ["b", "c", "a"]

    def test_rejects_mismatched_shapes(self) -> None:
        with pytest.raises(ValueError):
            ShapSummarizer().summarize(np.zeros((2, 3)), ["only", "two"])


@pytest.fixture(scope="module")
def spark() -> Iterator[SparkSession]:
    session = (
        SparkSession.builder.master("local[2]")
        .appName("shap-tests")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    yield session
    session.stop()


class TestTreeShapOnSparkModel:
    def test_tree_explainer_attributes_the_separating_feature(
        self, spark: SparkSession
    ) -> None:
        """End-to-end mini: SHAP on a real Spark GBT must rank the feature
        that actually separates the classes first."""
        from fraudpipe.ml.shap_job import SparkTreeShap
        from fraudpipe.ml.train import FraudModelPipeline

        rows = [Row(
            event_id=f"e{i}", trans_num=f"t{i}",
            ts=f"2020-01-{(i % 28) + 1:02d}T10:00:00",
            cc_num_hash="h", merchant="m",
            category="grocery_pos" if i % 2 == 0 else "misc_pos",  # uncorrelated
            amt=5000.0 + i if i % 3 == 0 else 20.0 + i,
            lat=41.0, long=21.0, merch_lat=41.0, merch_long=21.0,
            city_pop=1000, job="j", dob="1990-01-01",
            dt=f"2020-01-{(i % 28) + 1:02d}",
            is_fraud=1 if i % 3 == 0 else 0,
        ) for i in range(60)]
        df = spark.createDataFrame(rows)
        pipeline = FraudModelPipeline(max_iter=5, max_depth=3, seed=42)
        model = pipeline.fit(df)

        summary = SparkTreeShap(pipeline=pipeline).explain(
            model, df.drop("is_fraud"), sample_size=30, seed=7
        )

        assert summary[0]["name"] == "log_amt"       # the separating signal
        assert summary[0]["mean_abs_shap"] > 0
        assert {f["name"] for f in summary} == set(
            pipeline.engineer.FEATURE_NAMES + ["category_ord"]
        )
