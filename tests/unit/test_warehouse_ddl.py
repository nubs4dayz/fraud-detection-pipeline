from fraudpipe.streaming.transforms import EnvelopeSchema
from fraudpipe.warehouse.ddl import WarehouseDDL


class TestWarehouseDDL:
    def setup_method(self) -> None:
        self.ddl = WarehouseDDL(
            database="fraud",
            raw_path="hdfs://namenode:8020/data/raw/transactions",
        )

    def test_raw_table_is_external_parquet_partitioned_by_date(self) -> None:
        sql = self.ddl.create_raw_table()

        assert "CREATE EXTERNAL TABLE IF NOT EXISTS fraud.transactions_raw" in sql
        assert "PARTITIONED BY (dt DATE)" in sql          # horizontal partitioning
        assert "STORED AS PARQUET" in sql
        assert "LOCATION 'hdfs://namenode:8020/data/raw/transactions'" in sql
        # data columns present, partition column not duplicated in the body
        body = sql.split("PARTITIONED BY")[0]
        assert "`amt` DOUBLE" in body
        assert "`is_fraud` INT" in body
        assert "`long` DOUBLE" in body   # keyword column must be quoted
        assert "dt DATE" not in body

    def test_feature_view_excludes_labels_label_view_keeps_key_and_label(self) -> None:
        feature_sql = self.ddl.create_feature_view()
        label_sql = self.ddl.create_label_view()

        assert "is_fraud" not in feature_sql              # vertical partitioning
        for col in EnvelopeSchema.FEATURE_COLUMNS:
            assert col in feature_sql
        assert "trans_num" in label_sql and "is_fraud" in label_sql
        assert "amt" not in label_sql

    def test_partition_discovery_statement(self) -> None:
        assert self.ddl.repair_partitions() == "MSCK REPAIR TABLE fraud.transactions_raw"

    def test_all_statements_run_in_dependency_order(self) -> None:
        stmts = self.ddl.all_statements()

        assert stmts[0].startswith("CREATE DATABASE IF NOT EXISTS fraud")
        assert "CREATE EXTERNAL TABLE" in stmts[1]
        assert any("MSCK REPAIR" in s for s in stmts)
        # views come after the table they select from
        assert stmts.index(self.ddl.create_raw_table()) < stmts.index(self.ddl.create_feature_view())
