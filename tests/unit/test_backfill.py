from typing import Iterator

import pytest
from pyspark.sql import DataFrame, SparkSession

from fraudpipe.batch.backfill import SparkovBulkTransformer
from fraudpipe.domain.transaction import Transaction
from fraudpipe.warehouse.ddl import _HIVE_TYPES

from tests.unit.test_transaction import SPARKOV_ROW


@pytest.fixture(scope="module")
def spark() -> Iterator[SparkSession]:
    session = (
        SparkSession.builder.master("local[2]")
        .appName("backfill-tests")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    yield session
    session.stop()


@pytest.fixture()
def raw_csv_df(spark: SparkSession) -> DataFrame:
    rows = [
        dict(SPARKOV_ROW, trans_num="bf-1"),
        dict(SPARKOV_ROW, trans_num="bf-2", trans_date_trans_time="2020-06-30 15:30:00",
             cc_num="9999888877776666", amt="250.00", is_fraud="1"),
    ]
    return spark.createDataFrame(rows)  # all-string columns, like spark.read.csv


class TestSparkovBulkTransformer:
    def test_output_matches_warehouse_schema_exactly(self, raw_csv_df: DataFrame) -> None:
        out = SparkovBulkTransformer(produced_at="2026-07-12T00:00:00+00:00").transform(raw_csv_df)

        assert set(out.columns) == set(_HIVE_TYPES) | {"dt"}
        types = dict(out.dtypes)
        assert types["amt"] == "double"
        assert types["city_pop"] == "bigint"
        assert types["is_fraud"] == "int"
        assert types["human_present"] == "boolean"
        assert types["dt"] == "date"

    def test_card_hash_identical_to_streaming_path(self, raw_csv_df: DataFrame) -> None:
        out = SparkovBulkTransformer(produced_at="2026-07-12T00:00:00+00:00").transform(raw_csv_df)

        spark_hash = {r.trans_num: r.cc_num_hash for r in out.collect()}
        python_hash = Transaction.from_sparkov_row(SPARKOV_ROW).cc_num_hash
        assert spark_hash["bf-1"] == python_hash  # sha256, same hex

    def test_dt_is_original_event_date_not_backfill_date(self, raw_csv_df: DataFrame) -> None:
        out = SparkovBulkTransformer(produced_at="2026-07-12T00:00:00+00:00").transform(raw_csv_df)

        dts = {r.trans_num: str(r.dt) for r in out.collect()}
        assert dts["bf-1"] == "2019-01-01"
        assert dts["bf-2"] == "2020-06-30"

    def test_envelope_fields_defaulted_like_checkpoint1(self, raw_csv_df: DataFrame) -> None:
        out = SparkovBulkTransformer(produced_at="2026-07-12T00:00:00+00:00").transform(raw_csv_df)

        rows = out.collect()
        assert all(r.schema_version == 1 for r in rows)
        assert all(r.human_present is True and r.agent_id is None for r in rows)
        assert len({r.event_id for r in rows}) == len(rows)  # unique ids
        assert all(r.produced_at == "2026-07-12T00:00:00+00:00" for r in rows)
        labels = {r.trans_num: r.is_fraud for r in rows}
        assert labels == {"bf-1": 0, "bf-2": 1}
