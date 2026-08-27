import json

from typing import Iterator

import pytest
from pyspark.sql import DataFrame, SparkSession

from fraudpipe.domain.envelope import TransactionEnvelope
from fraudpipe.domain.transaction import Transaction
from fraudpipe.streaming.transforms import EnvelopeParser, EnvelopeSchema

from tests.unit.test_transaction import SPARKOV_ROW


@pytest.fixture(scope="module")
def spark() -> Iterator[SparkSession]:
    session = (
        SparkSession.builder.master("local[2]")
        .appName("streaming-transform-tests")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    yield session
    session.stop()


def envelope_json(**overrides: str) -> str:
    row = dict(SPARKOV_ROW, **overrides)
    txn = Transaction.from_sparkov_row(row)
    return TransactionEnvelope.wrap(txn, produced_at="2026-07-11T14:00:00+00:00").to_json()


def raw_df(spark: SparkSession, *values: str) -> DataFrame:
    return spark.createDataFrame([(v,) for v in values], ["value"])


class TestEnvelopeParser:
    def test_valid_envelope_parses_into_flat_columns(self, spark: SparkSession) -> None:
        parsed = EnvelopeParser().parse(raw_df(spark, envelope_json(trans_num="tx-1")))

        rows = parsed.valid.collect()
        assert len(rows) == 1
        row = rows[0]
        assert row.trans_num == "tx-1"
        assert row.category == "misc_net"
        assert row.amt == pytest.approx(4.97)
        assert row.is_fraud == 0
        assert row.human_present is True
        assert row.event_id
        assert parsed.malformed.count() == 0

    def test_unparseable_json_routes_to_malformed_with_raw_payload(self, spark: SparkSession) -> None:
        garbage = "<corrupted>{{{"
        parsed = EnvelopeParser().parse(raw_df(spark, garbage, envelope_json()))

        assert parsed.valid.count() == 1
        bad = parsed.malformed.collect()
        assert len(bad) == 1
        assert bad[0].raw == garbage

    def test_json_missing_required_fields_routes_to_malformed(self, spark: SparkSession) -> None:
        # valid JSON, but not a valid envelope: no trans_num
        wire = json.loads(envelope_json())
        del wire["transaction"]["trans_num"]
        parsed = EnvelopeParser().parse(raw_df(spark, json.dumps(wire)))

        assert parsed.valid.count() == 0
        assert parsed.malformed.count() == 1


class TestLabelIsolation:
    def test_scoring_projection_strips_the_label_column(self, spark: SparkSession) -> None:
        parsed = EnvelopeParser().parse(raw_df(spark, envelope_json()))

        scoring = EnvelopeSchema.scoring_projection(parsed.valid)

        assert "is_fraud" not in scoring.columns          # NFR-5
        assert "trans_num" in scoring.columns

    def test_label_columns_are_declared_for_vertical_partitioning(self) -> None:
        assert EnvelopeSchema.LABEL_COLUMNS == ["is_fraud"]
        assert "amt" in EnvelopeSchema.FEATURE_COLUMNS
        assert "is_fraud" not in EnvelopeSchema.FEATURE_COLUMNS


class TestSinkEnrichment:
    def test_adds_dt_partition_column_derived_from_event_time(self, spark: SparkSession) -> None:
        from fraudpipe.streaming.transforms import SinkEnricher

        parsed = EnvelopeParser().parse(raw_df(spark, envelope_json()))
        enriched = SinkEnricher().with_partition_date(parsed.valid)

        row = enriched.select("dt", "ts").collect()[0]
        assert str(row.dt) == row.ts[:10]  # dt=YYYY-MM-DD of the event time


class TestVolumeAggregator:
    def test_counts_transactions_per_category_per_minute(self, spark: SparkSession) -> None:
        from fraudpipe.streaming.transforms import VolumeAggregator

        payloads = [
            envelope_json(trans_num="a1", category="grocery_pos"),
            envelope_json(trans_num="a2", category="grocery_pos"),
            envelope_json(trans_num="b1", category="misc_net"),
        ]
        parsed = EnvelopeParser().parse(raw_df(spark, *payloads))

        agg = VolumeAggregator(window="1 minute").per_category_volume(parsed.valid)
        rows = {r.category: r for r in agg.collect()}

        assert rows["grocery_pos"].tx_count == 2
        assert rows["misc_net"].tx_count == 1
        assert rows["grocery_pos"].total_amount == pytest.approx(2 * 4.97)
        assert rows["grocery_pos"].window is not None
