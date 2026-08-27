from typing import Iterator

import pytest
from pyspark.sql import DataFrame, Row, SparkSession

from fraudpipe.ml.profiles import ProfileAggregator


@pytest.fixture(scope="module")
def spark() -> Iterator[SparkSession]:
    session = (
        SparkSession.builder.master("local[2]")
        .appName("profile-tests")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    yield session
    session.stop()


def tx(card: str, category: str, merchant: str, amt: float,
       lat: float = 41.0, long: float = 21.0) -> Row:
    return Row(cc_num_hash=card, category=category, merchant=merchant,
               amt=amt, lat=lat, long=long)


@pytest.fixture()
def history(spark: SparkSession) -> DataFrame:
    rows = [
        # card A: 3 grocery_pos, 1 misc_net, mostly around (41, 21)
        tx("A", "grocery_pos", "m1", 10.0, 41.0, 21.0),
        tx("A", "grocery_pos", "m1", 20.0, 41.1, 21.1),
        tx("A", "grocery_pos", "m2", 30.0, 41.2, 21.0),
        tx("A", "misc_net", "m3", 100.0, 41.0, 21.2),
        # card B: single offline transaction
        tx("B", "travel", "m9", 500.0, 48.0, 2.0),
    ]
    return spark.createDataFrame(rows)


class TestProfileAggregator:
    def test_one_profile_per_card(self, history: DataFrame) -> None:
        profiles = ProfileAggregator().build(history)

        assert profiles.count() == 2
        assert set(profiles.columns) >= {
            "cc_num_hash", "category_shares", "known_merchants",
            "home_lat", "home_long", "amt_mean", "amt_std",
            "online_share", "tx_count",
        }

    def test_category_shares_sum_to_one_and_rank_favourites(self, history: DataFrame) -> None:
        profile = {r.cc_num_hash: r for r in ProfileAggregator().build(history).collect()}

        shares = profile["A"].category_shares
        assert shares["grocery_pos"] == pytest.approx(0.75)
        assert shares["misc_net"] == pytest.approx(0.25)
        assert sum(shares.values()) == pytest.approx(1.0)

    def test_online_share_counts_net_categories(self, history: DataFrame) -> None:
        profile = {r.cc_num_hash: r for r in ProfileAggregator().build(history).collect()}

        assert profile["A"].online_share == pytest.approx(0.25)   # 1 of 4 is *_net
        assert profile["B"].online_share == pytest.approx(0.0)

    def test_home_location_is_median_of_transaction_coordinates(self, history: DataFrame) -> None:
        profile = {r.cc_num_hash: r for r in ProfileAggregator().build(history).collect()}

        assert profile["A"].home_lat == pytest.approx(41.05, abs=0.1)
        assert profile["A"].home_long == pytest.approx(21.05, abs=0.1)

    def test_amount_statistics_and_count(self, history: DataFrame) -> None:
        profile = {r.cc_num_hash: r for r in ProfileAggregator().build(history).collect()}

        assert profile["A"].amt_mean == pytest.approx(40.0)      # (10+20+30+100)/4
        assert profile["A"].tx_count == 4
        assert profile["B"].amt_std == pytest.approx(0.0)        # single tx → std 0, not null

    def test_known_merchants_bounded_by_top_k(self, spark: SparkSession) -> None:
        rows = [tx("C", "misc_pos", f"m{i % 5}", 1.0) for i in range(50)]
        profiles = ProfileAggregator(max_merchants=3).build(spark.createDataFrame(rows))

        merchants = profiles.collect()[0].known_merchants
        assert len(merchants) == 3
