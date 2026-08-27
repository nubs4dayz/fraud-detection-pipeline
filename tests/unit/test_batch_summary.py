from typing import Iterator

import pytest
from pyspark.sql import DataFrame, SparkSession

from fraudpipe.batch.summary import SummaryComputer


@pytest.fixture(scope="module")
def spark() -> Iterator[SparkSession]:
    session = (
        SparkSession.builder.master("local[2]")
        .appName("batch-summary-tests")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    yield session
    session.stop()


@pytest.fixture()
def transactions(spark: SparkSession) -> DataFrame:
    rows = [
        # (trans_num, category, merchant, amt, is_fraud, dt)
        ("t1", "grocery_pos", "m1", 10.0, 0, "2026-07-01"),
        ("t2", "grocery_pos", "m1", 30.0, 1, "2026-07-01"),
        ("t3", "misc_net", "m2", 100.0, 0, "2026-07-02"),
        ("t4", "misc_net", "m2", 300.0, 1, "2026-07-02"),
        ("t5", "misc_net", "m2", 200.0, 0, "2026-07-03"),
    ]
    return spark.createDataFrame(
        rows, ["trans_num", "category", "merchant", "amt", "is_fraud", "dt"]
    )


class TestSummaryComputer:
    def test_overall_fraud_rate(self, transactions: DataFrame) -> None:
        stats = SummaryComputer().overall(transactions)

        assert stats["tx_count"] == 5
        assert stats["fraud_count"] == 2
        assert stats["fraud_rate"] == pytest.approx(0.4)

    def test_volume_by_category_with_fraud_split(self, transactions: DataFrame) -> None:
        rows = {r.category: r for r in SummaryComputer().by_category(transactions).collect()}

        assert rows["misc_net"].tx_count == 3
        assert rows["misc_net"].fraud_count == 1
        assert rows["misc_net"].total_amount == pytest.approx(600.0)
        assert rows["grocery_pos"].fraud_rate == pytest.approx(0.5)

    def test_amount_distribution_quantiles(self, transactions: DataFrame) -> None:
        dist = SummaryComputer().amount_distribution(transactions)

        assert dist["min"] == pytest.approx(10.0)
        assert dist["max"] == pytest.approx(300.0)
        assert dist["p50"] == pytest.approx(100.0, rel=0.5)
        assert dist["mean"] == pytest.approx(128.0)

    def test_date_range_filter_is_inclusive(self, transactions: DataFrame) -> None:
        filtered = SummaryComputer().restrict_to_range(
            transactions, start="2026-07-01", end="2026-07-02"
        )

        assert {r.trans_num for r in filtered.collect()} == {"t1", "t2", "t3", "t4"}
