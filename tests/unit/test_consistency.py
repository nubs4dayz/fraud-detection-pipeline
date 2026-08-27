from typing import Iterator

import pytest
from pyspark.sql import DataFrame, SparkSession

from fraudpipe.batch.consistency import ConsistencyChecker


@pytest.fixture(scope="module")
def spark() -> Iterator[SparkSession]:
    session = (
        SparkSession.builder.master("local[2]")
        .appName("consistency-tests")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    yield session
    session.stop()


def scores_df(spark: SparkSession, rows: list[tuple[str, float, int]]) -> DataFrame:
    return spark.createDataFrame(rows, ["event_id", "score", "is_fraud_pred"])


class TestConsistencyChecker:
    def test_identical_predictions_are_consistent(self, spark: SparkSession) -> None:
        stream = scores_df(spark, [("e1", 0.9, 1), ("e2", 0.1, 0)])
        batch = scores_df(spark, [("e1", 0.9, 1), ("e2", 0.1, 0)])

        report = ConsistencyChecker().compare(stream, batch)

        assert report["consistent"] is True
        assert report["compared"] == 2
        assert report["prediction_mismatches"] == 0
        assert report["max_score_delta"] == pytest.approx(0.0)

    def test_prediction_mismatch_flags_inconsistent(self, spark: SparkSession) -> None:
        stream = scores_df(spark, [("e1", 0.9, 1), ("e2", 0.55, 1)])
        batch = scores_df(spark, [("e1", 0.9, 1), ("e2", 0.45, 0)])

        report = ConsistencyChecker().compare(stream, batch)

        assert report["consistent"] is False
        assert report["prediction_mismatches"] == 1
        assert report["max_score_delta"] == pytest.approx(0.1)

    def test_tiny_float_drift_tolerated_when_predictions_agree(self, spark: SparkSession) -> None:
        stream = scores_df(spark, [("e1", 0.9000001, 1)])
        batch = scores_df(spark, [("e1", 0.9000000, 1)])

        report = ConsistencyChecker(score_tolerance=1e-6).compare(stream, batch)

        assert report["consistent"] is True

    def test_only_common_events_are_compared(self, spark: SparkSession) -> None:
        stream = scores_df(spark, [("e1", 0.9, 1), ("only-stream", 0.5, 0)])
        batch = scores_df(spark, [("e1", 0.9, 1), ("only-batch", 0.5, 0)])

        report = ConsistencyChecker().compare(stream, batch)

        assert report["compared"] == 1
        assert report["stream_only"] == 1
        assert report["batch_only"] == 1
