from datetime import date
from pathlib import Path
from typing import Any, Iterator

import pytest
from pyspark.sql import DataFrame, Row, SparkSession

from fraudpipe.streaming.enrichment import StreamEnricher


@pytest.fixture(scope="module")
def spark() -> Iterator[SparkSession]:
    session = (
        SparkSession.builder.master("local[2]")
        .appName("stream-enricher-tests")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    yield session
    session.stop()


def event(**overrides: Any) -> Row:
    row = {
        "event_id": "e-1", "trans_num": "t-1", "ts": "2026-08-05T12:00:00",
        "cc_num_hash": "A", "merchant": "m1", "category": "grocery_pos",
        "amt": 100.0, "lat": 41.0, "long": 21.0,
        "merch_lat": 41.0, "merch_long": 21.0,
        "city_pop": 10_000, "job": "j", "dob": "1990-03-15",
        "dt": "2026-08-05",
    }
    row.update(overrides)
    return Row(**row)


@pytest.fixture(scope="module")
def profiles(spark: SparkSession) -> DataFrame:
    return spark.createDataFrame([Row(
        cc_num_hash="A",
        category_shares={"grocery_pos": 1.0},
        known_merchants=["m1"],
        home_lat=41.0, home_long=21.0,
        amt_mean=40.0, amt_std=20.0, online_share=0.0, tx_count=3,
    )])


class TestStreamEnricher:
    def test_enriches_batch_with_velocity_from_raw_store(
        self, spark: SparkSession, profiles: DataFrame, tmp_path: Path
    ) -> None:
        raw_path = str(tmp_path / "raw")
        history = spark.createDataFrame([
            event(event_id="h1", ts="2026-08-05T10:00:00", amt=30.0),
            event(event_id="h2", ts="2026-08-04T13:00:00", amt=70.0),   # 23h before
            event(event_id="h3", ts="2026-08-03T12:00:00", amt=999.0),  # outside 24h
        ])
        history.write.mode("overwrite").parquet(raw_path)

        enricher = StreamEnricher(profiles=profiles, raw_store_path=raw_path,
                                  today=lambda: date(2026, 8, 5))
        out = enricher.enrich(spark.createDataFrame([event()]))

        row = out.collect()[0]
        assert row.amt_24h == pytest.approx(100.0)     # h1 + h2, h3 aged out
        assert row.amt_mean == pytest.approx(40.0)     # profile joined
        assert row.profile_missing == 0

    def test_missing_raw_store_degrades_to_zero_velocity(
        self, spark: SparkSession, profiles: DataFrame, tmp_path: Path
    ) -> None:
        enricher = StreamEnricher(
            profiles=profiles, raw_store_path=str(tmp_path / "does-not-exist")
        )
        out = enricher.enrich(spark.createDataFrame([event()]))

        row = out.collect()[0]
        assert row.amt_24h == pytest.approx(0.0)       # NFR-8: degrade, never crash

    def test_unknown_card_still_scores_ready(
        self, spark: SparkSession, profiles: DataFrame, tmp_path: Path
    ) -> None:
        enricher = StreamEnricher(
            profiles=profiles, raw_store_path=str(tmp_path / "nope")
        )
        out = enricher.enrich(
            spark.createDataFrame([event(event_id="e-x", cc_num_hash="UNSEEN")])
        )

        row = out.collect()[0]
        assert row.profile_missing == 1
        assert row.amt_24h == pytest.approx(0.0)


class TestEnrichThenScore:
    def test_enricher_output_is_scorer_ready(
        self, spark: SparkSession, profiles: DataFrame, tmp_path: Path
    ) -> None:
        """The composition the streaming job runs per micro-batch:
        enrich (inputs) → scorer with the enriched engineer (features)."""
        from fraudpipe.ml.enriched_features import EnrichedFeatureEngineer, ProfileJoiner
        from fraudpipe.ml.scorer import TransactionScorer
        from fraudpipe.ml.train import FraudModelPipeline
        from pyspark.sql import functions as F

        rows = [event(event_id=f"e{i}", amt=20.0 + i,
                      ts=f"2026-08-05T10:{i:02d}:00") for i in range(10)]
        train = ProfileJoiner(profiles).join(
            spark.createDataFrame(rows).withColumn("amt_24h", F.lit(0.0))
        ).withColumn("is_fraud", (F.col("amt") > 25).cast("int"))
        pipeline = FraudModelPipeline(max_iter=2, max_depth=2, seed=1,
                                      engineer=EnrichedFeatureEngineer())
        model = pipeline.fit(train)
        scorer = TransactionScorer(model=model, threshold=0.5,
                                   engineer=EnrichedFeatureEngineer())

        enricher = StreamEnricher(profiles=profiles,
                                  raw_store_path=str(tmp_path / "none"))
        batch = spark.createDataFrame([event(event_id="live-1")])

        out = scorer.score(enricher.enrich(batch))

        assert {r.event_id for r in out.collect()} == {"live-1"}
