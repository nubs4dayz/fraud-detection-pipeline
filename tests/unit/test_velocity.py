from typing import Iterator

import pytest
from pyspark.sql import DataFrame, Row, SparkSession

from fraudpipe.ml.velocity import VelocityFeature


@pytest.fixture(scope="module")
def spark() -> Iterator[SparkSession]:
    session = (
        SparkSession.builder.master("local[2]")
        .appName("velocity-tests")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    yield session
    session.stop()


def tx(event_id: str, card: str, ts: str, amt: float) -> Row:
    return Row(event_id=event_id, cc_num_hash=card, ts=ts, amt=amt)


ROWS = [
    tx("e1", "A", "2020-03-10T08:00:00", 10.0),
    tx("e2", "A", "2020-03-10T12:00:00", 20.0),   # sees e1 → 10
    tx("e3", "A", "2020-03-11T07:59:00", 40.0),   # e1 (23h59m ago) + e2 → 30
    tx("e4", "A", "2020-03-11T08:30:00", 80.0),   # e1 aged out → e2 + e3 = 60
    tx("e5", "B", "2020-03-10T09:00:00", 999.0),  # other card, no history
    tx("e6", "B", "2020-03-10T09:00:00", 5.0),    # same second as e5 → excluded
]

EXPECTED = {"e1": 0.0, "e2": 10.0, "e3": 30.0, "e4": 60.0, "e5": 0.0, "e6": 0.0}


class TestTrainingVelocity:
    def test_trailing_24h_sum_strictly_before_event(self, spark: SparkSession) -> None:
        df = spark.createDataFrame(ROWS)

        out = VelocityFeature().with_training_velocity(df)

        got = {r.event_id: r.amt_24h for r in out.collect()}
        assert got == pytest.approx(EXPECTED)

    def test_window_length_is_configurable(self, spark: SparkSession) -> None:
        df = spark.createDataFrame(ROWS)

        out = VelocityFeature(window_seconds=3600).with_training_velocity(df)

        got = {r.event_id: r.amt_24h for r in out.collect()}
        assert got["e3"] == pytest.approx(0.0)    # nothing within 1h before e3
        assert got["e4"] == pytest.approx(40.0)   # only e3 (31 min before)


class TestStreamVelocity:
    def test_equivalent_to_training_definition(self, spark: SparkSession) -> None:
        """THE FR-14 guarantee: for any batch/history split of the same data,
        stream velocity equals training velocity computed over the union."""
        all_rows = spark.createDataFrame(ROWS)
        training = {
            r.event_id: r.amt_24h
            for r in VelocityFeature().with_training_velocity(all_rows).collect()
        }

        # split: e4 + e6 arrive in the live micro-batch, the rest is history
        batch = spark.createDataFrame([ROWS[3], ROWS[5]])
        history = spark.createDataFrame([ROWS[0], ROWS[1], ROWS[2], ROWS[4]])

        out = VelocityFeature().with_stream_velocity(batch, history=history)

        got = {r.event_id: r.amt_24h for r in out.collect()}
        assert got == pytest.approx({"e4": training["e4"], "e6": training["e6"]})

    def test_intra_batch_predecessors_count(self, spark: SparkSession) -> None:
        # both events of one card arrive in the SAME micro-batch
        batch = spark.createDataFrame([ROWS[0], ROWS[1]])  # e1 then e2
        empty_history = spark.createDataFrame([], batch.schema)

        out = VelocityFeature().with_stream_velocity(batch, history=empty_history)

        got = {r.event_id: r.amt_24h for r in out.collect()}
        assert got == pytest.approx({"e1": 0.0, "e2": 10.0})

    def test_empty_history_yields_zero_not_null(self, spark: SparkSession) -> None:
        batch = spark.createDataFrame([ROWS[4]])
        empty_history = spark.createDataFrame([], batch.schema)

        out = VelocityFeature().with_stream_velocity(batch, history=empty_history)

        row = out.collect()[0]
        assert row.amt_24h == pytest.approx(0.0)
        assert row.amt_24h is not None

    def test_batch_columns_are_preserved(self, spark: SparkSession) -> None:
        batch = spark.createDataFrame([ROWS[0]])
        history = spark.createDataFrame([], batch.schema)

        out = VelocityFeature().with_stream_velocity(batch, history=history)

        assert set(out.columns) == set(batch.columns) | {"amt_24h"}
        assert out.count() == 1
