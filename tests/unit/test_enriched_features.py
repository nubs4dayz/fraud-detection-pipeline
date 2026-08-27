from typing import Any, Iterator

import pytest
from pyspark.sql import DataFrame, Row, SparkSession
from pyspark.sql import functions as F

from fraudpipe.ml.enriched_features import EnrichedFeatureEngineer, ProfileJoiner
from fraudpipe.ml.features import FeatureEngineer


@pytest.fixture(scope="module")
def spark() -> Iterator[SparkSession]:
    session = (
        SparkSession.builder.master("local[2]")
        .appName("enriched-feature-tests")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    yield session
    session.stop()


def event(**overrides: Any) -> Row:
    row = {
        "event_id": "e-1", "trans_num": "t-1", "ts": "2020-03-15T14:30:00",
        "cc_num_hash": "A", "merchant": "m1", "category": "grocery_pos",
        "amt": 100.0, "lat": 41.0, "long": 21.0,
        "merch_lat": 41.0, "merch_long": 21.0,
        "city_pop": 10_000, "job": "j", "dob": "1990-03-15",
        "dt": "2020-03-15", "amt_24h": 50.0,
    }
    row.update(overrides)
    return Row(**row)


def profile_row() -> Row:
    return Row(
        cc_num_hash="A",
        category_shares={"grocery_pos": 0.75, "misc_net": 0.25},
        known_merchants=["m1", "m2"],
        home_lat=41.0, home_long=21.0,
        amt_mean=40.0, amt_std=20.0,
        online_share=0.25, tx_count=4,
    )


@pytest.fixture(scope="module")
def profiles(spark: SparkSession) -> DataFrame:
    return spark.createDataFrame([profile_row()])


def enrich(spark: SparkSession, profiles: DataFrame, *rows: Row) -> dict[str, Row]:
    df = ProfileJoiner(profiles).join(spark.createDataFrame(list(rows)))
    out = EnrichedFeatureEngineer().with_features(df)
    return {r.event_id: r for r in out.collect()}


class TestProfileJoiner:
    def test_known_card_gets_profile_columns(self, spark: SparkSession, profiles: DataFrame) -> None:
        df = ProfileJoiner(profiles).join(spark.createDataFrame([event()]))
        row = df.collect()[0]

        assert row.amt_mean == pytest.approx(40.0)
        assert row.profile_missing == 0

    def test_unknown_card_gets_neutral_defaults(self, spark: SparkSession, profiles: DataFrame) -> None:
        df = ProfileJoiner(profiles).join(
            spark.createDataFrame([event(event_id="e-x", cc_num_hash="UNSEEN")])
        )
        row = df.collect()[0]

        assert row.profile_missing == 1
        assert row.amt_std == pytest.approx(0.0)
        assert row.online_share == pytest.approx(0.0)


class TestEnrichedFeatures:
    def test_declares_v1_plus_context_features(self) -> None:
        names = EnrichedFeatureEngineer.FEATURE_NAMES
        for v1_feature in FeatureEngineer.FEATURE_NAMES:
            assert v1_feature in names
        for context in ["amt_24h_log", "is_online", "geo_km_physical", "home_km",
                        "category_affinity", "merchant_known", "amt_zscore",
                        "online_affinity_gap", "profile_missing"]:
            assert context in names

    def test_online_purchase_zeroes_physical_distance(self, spark: SparkSession, profiles: DataFrame) -> None:
        rows = enrich(
            spark, profiles,
            event(event_id="online", category="misc_net", merch_lat=48.0),
            event(event_id="offline", category="grocery_pos", merch_lat=48.0),
        )

        assert rows["online"].is_online == 1
        assert rows["online"].geo_km_physical == pytest.approx(0.0)
        assert rows["offline"].geo_km_physical == pytest.approx(rows["offline"].geo_km)

    def test_home_km_measures_merchant_vs_profile_home(self, spark: SparkSession, profiles: DataFrame) -> None:
        rows = enrich(spark, profiles, event(event_id="far", merch_lat=42.0, lat=48.0))

        # profile home is (41, 21); merchant at (42, 21) → ~111 km regardless of tx GPS
        assert rows["far"].home_km == pytest.approx(111.2, rel=0.01)

    def test_category_affinity_and_merchant_known(self, spark: SparkSession, profiles: DataFrame) -> None:
        rows = enrich(
            spark, profiles,
            event(event_id="fav", category="grocery_pos", merchant="m1"),
            event(event_id="new", category="travel", merchant="m999"),
        )

        assert rows["fav"].category_affinity == pytest.approx(0.75)
        assert rows["fav"].merchant_known == 1
        assert rows["new"].category_affinity == pytest.approx(0.0)
        assert rows["new"].merchant_known == 0

    def test_amount_zscore_against_profile(self, spark: SparkSession, profiles: DataFrame) -> None:
        rows = enrich(spark, profiles, event(event_id="e-1", amt=100.0))

        assert rows["e-1"].amt_zscore == pytest.approx((100.0 - 40.0) / 20.0)

    def test_zscore_safe_when_profile_std_is_zero(self, spark: SparkSession) -> None:
        flat_profile = spark.createDataFrame([Row(**{**profile_row().asDict(), "amt_std": 0.0})])
        rows = enrich(spark, flat_profile, event(event_id="e-1", amt=100.0))

        assert rows["e-1"].amt_zscore is not None  # divide-by-zero guarded

    def test_online_affinity_gap(self, spark: SparkSession, profiles: DataFrame) -> None:
        rows = enrich(spark, profiles, event(event_id="gap", category="shopping_net"))

        assert rows["gap"].online_affinity_gap == pytest.approx(1.0 - 0.25)

    def test_velocity_enters_as_log(self, spark: SparkSession, profiles: DataFrame) -> None:
        rows = enrich(spark, profiles, event(event_id="e-1", amt_24h=99.0))

        assert rows["e-1"].amt_24h_log == pytest.approx(4.60517, abs=1e-4)

    def test_no_label_required_anywhere(self, spark: SparkSession, profiles: DataFrame) -> None:
        df = spark.createDataFrame([event()])
        assert "is_fraud" not in df.columns

        out = EnrichedFeatureEngineer().with_features(ProfileJoiner(profiles).join(df))
        assert out.count() == 1


class TestEnrichedModelFit:
    def test_pipeline_parameterized_with_enriched_engineer_learns(
        self, spark: SparkSession, profiles: DataFrame
    ) -> None:
        from fraudpipe.ml.train import FraudModelPipeline, ModelEvaluator

        rows = []
        for i in range(60):
            fraud = i % 3 == 0
            rows.append(event(
                event_id=f"e{i}", trans_num=f"t{i}",
                ts=f"2020-01-{(i % 28) + 1:02d}T10:00:00",
                dt=f"2020-01-{(i % 28) + 1:02d}",
                category="misc_net" if fraud else "grocery_pos",
                amt=5000.0 + i if fraud else 20.0 + i,
                amt_24h=4000.0 if fraud else 10.0,
            ))
        df = ProfileJoiner(profiles).join(spark.createDataFrame(rows))
        labeled = df.withColumn(
            "is_fraud",
            (F.col("amt") > 1000).cast("int"),
        )

        pipeline = FraudModelPipeline(
            max_iter=5, max_depth=3, seed=42,
            engineer=EnrichedFeatureEngineer(),
        )
        model = pipeline.fit(labeled)
        scored = pipeline.score(model, labeled)

        metrics = ModelEvaluator(label_col="is_fraud").metrics(scored)
        assert metrics["auc_pr"] > 0.95

    def test_default_pipeline_remains_v1(self) -> None:
        from fraudpipe.ml.features import FeatureEngineer
        from fraudpipe.ml.train import FraudModelPipeline

        assert isinstance(FraudModelPipeline().engineer, FeatureEngineer)
        assert not isinstance(
            FraudModelPipeline().engineer, EnrichedFeatureEngineer
        )


class TestScorerWithEnrichedEngineer:
    def test_scorer_accepts_custom_engineer(
        self, spark: SparkSession, profiles: DataFrame
    ) -> None:
        from fraudpipe.ml.scorer import TransactionScorer
        from fraudpipe.ml.train import FraudModelPipeline

        rows = [event(event_id=f"e{i}", amt=20.0 + i,
                      ts=f"2020-01-{(i % 28) + 1:02d}T10:00:00",
                      dt=f"2020-01-{(i % 28) + 1:02d}") for i in range(10)]
        df = ProfileJoiner(profiles).join(spark.createDataFrame(rows))
        labeled = df.withColumn("is_fraud", (F.col("amt") > 25).cast("int"))

        pipeline = FraudModelPipeline(max_iter=2, max_depth=2, seed=1,
                                      engineer=EnrichedFeatureEngineer())
        model = pipeline.fit(labeled)

        scorer = TransactionScorer(model=model, threshold=0.5,
                                   engineer=EnrichedFeatureEngineer())
        out = scorer.score(labeled.drop("is_fraud"))

        assert set(out.columns) == {"event_id", "score", "is_fraud_pred"}
        assert out.count() == 10
