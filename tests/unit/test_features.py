from typing import Any, Iterator

import pytest
from pyspark.sql import DataFrame, Row, SparkSession

from fraudpipe.ml.features import FeatureEngineer


@pytest.fixture(scope="module")
def spark() -> Iterator[SparkSession]:
    session = (
        SparkSession.builder.master("local[2]")
        .appName("feature-tests")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    yield session
    session.stop()


def base_row(**overrides: Any) -> dict[str, Any]:
    row = {
        "event_id": "e-1",
        "trans_num": "t-1",
        "ts": "2020-03-15T14:30:00",   # a Sunday
        "cc_num_hash": "abc",
        "merchant": "m",
        "category": "misc_net",
        "amt": 100.0,
        "lat": 41.0, "long": 21.0,
        "merch_lat": 41.0, "merch_long": 21.0,
        "city_pop": 99_999,
        "job": "j",
        "dob": "1990-03-15",
        "dt": "2020-03-15",
    }
    row.update(overrides)
    return row


def df_of(spark: SparkSession, *rows: dict[str, Any]) -> DataFrame:
    return spark.createDataFrame([Row(**r) for r in rows])


class TestFeatureEngineer:
    def test_adds_declared_feature_columns_and_keeps_originals(self, spark: SparkSession) -> None:
        out = FeatureEngineer().with_features(df_of(spark, base_row()))

        for feature in FeatureEngineer.FEATURE_NAMES:
            assert feature in out.columns
        assert "event_id" in out.columns  # passthrough preserved

    def test_log_amount(self, spark: SparkSession) -> None:
        out = FeatureEngineer().with_features(df_of(spark, base_row(amt=99.0)))
        assert out.collect()[0].log_amt == pytest.approx(4.60517, abs=1e-4)  # ln(100)

    def test_geo_distance_zero_when_customer_at_merchant(self, spark: SparkSession) -> None:
        out = FeatureEngineer().with_features(df_of(spark, base_row()))
        assert out.collect()[0].geo_km == pytest.approx(0.0, abs=1e-6)

    def test_geo_distance_one_degree_latitude(self, spark: SparkSession) -> None:
        row = base_row(merch_lat=42.0)  # 1° of latitude ≈ 111.2 km
        out = FeatureEngineer().with_features(df_of(spark, row))
        assert out.collect()[0].geo_km == pytest.approx(111.2, rel=0.01)

    def test_time_of_day_and_day_of_week(self, spark: SparkSession) -> None:
        out = FeatureEngineer().with_features(df_of(spark, base_row()))
        r = out.collect()[0]
        assert r.hour == 14
        assert r.day_of_week == 1  # 2020-03-15 is a Sunday (Spark: Sunday=1)

    def test_customer_age_at_transaction(self, spark: SparkSession) -> None:
        out = FeatureEngineer().with_features(df_of(spark, base_row()))
        assert out.collect()[0].age_years == pytest.approx(30.0, abs=0.1)

    def test_works_on_scoring_projection_without_label(self, spark: SparkSession) -> None:
        # NFR-5: the engineer must never require is_fraud
        df = df_of(spark, base_row())
        assert "is_fraud" not in df.columns
        out = FeatureEngineer().with_features(df)
        assert out.count() == 1
        assert "is_fraud" not in out.columns
