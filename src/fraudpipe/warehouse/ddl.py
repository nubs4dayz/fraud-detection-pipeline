"""Hive DDL for the batch layer (FR-5).

- transactions_raw: EXTERNAL table over the parquet the speed layer writes,
  horizontally partitioned by dt (one partition per event date).
- v_transaction_features / v_transaction_labels: vertical partitioning —
  training reads features+labels, scoring paths get a label-free view.

Column lists derive from EnvelopeSchema so stream and warehouse cannot drift.
"""
from __future__ import annotations

from typing import List

from fraudpipe.streaming.transforms import EnvelopeSchema

_HIVE_TYPES = {
    "schema_version": "INT",
    "event_id": "STRING",
    "produced_at": "STRING",
    "trans_num": "STRING",
    "ts": "STRING",
    "cc_num_hash": "STRING",
    "merchant": "STRING",
    "category": "STRING",
    "amt": "DOUBLE",
    "lat": "DOUBLE",
    "long": "DOUBLE",
    "merch_lat": "DOUBLE",
    "merch_long": "DOUBLE",
    "city_pop": "BIGINT",
    "job": "STRING",
    "dob": "STRING",
    "is_fraud": "INT",
    "human_present": "BOOLEAN",
    "agent_id": "STRING",
    "protocol": "STRING",
    "mandate_id": "STRING",
    "mandate_hash": "STRING",
    "intent_scope": "STRING",
}


class WarehouseDDL:
    def __init__(self, *, database: str, raw_path: str) -> None:
        self._database = database
        self._raw_path = raw_path
        self._table = f"{database}.transactions_raw"

    def create_database(self) -> str:
        return f"CREATE DATABASE IF NOT EXISTS {self._database}"

    def create_raw_table(self) -> str:
        columns = ",\n  ".join(
            # `long` is a Hive keyword; quote every identifier defensively
            f"`{name}` {hive_type}" for name, hive_type in _HIVE_TYPES.items()
        )
        return (
            f"CREATE EXTERNAL TABLE IF NOT EXISTS {self._table} (\n"
            f"  {columns}\n"
            f")\n"
            f"PARTITIONED BY (dt DATE)\n"
            f"STORED AS PARQUET\n"
            f"LOCATION '{self._raw_path}'"
        )

    def repair_partitions(self) -> str:
        return f"MSCK REPAIR TABLE {self._table}"

    def create_feature_view(self) -> str:
        cols = ", ".join(f"`{c}`" for c in EnvelopeSchema.FEATURE_COLUMNS)
        return (
            f"CREATE VIEW IF NOT EXISTS {self._database}.v_transaction_features AS\n"
            f"SELECT `event_id`, {cols}, `dt` FROM {self._table}"
        )

    def create_label_view(self) -> str:
        cols = ", ".join(f"`{c}`" for c in EnvelopeSchema.LABEL_COLUMNS)
        return (
            f"CREATE VIEW IF NOT EXISTS {self._database}.v_transaction_labels AS\n"
            f"SELECT `event_id`, `trans_num`, {cols}, `dt` FROM {self._table}"
        )

    def all_statements(self) -> List[str]:
        return [
            self.create_database(),
            self.create_raw_table(),
            self.repair_partitions(),
            self.create_feature_view(),
            self.create_label_view(),
        ]


if __name__ == "__main__":
    ddl = WarehouseDDL(
        database="fraud",
        raw_path="hdfs://namenode:8020/data/raw/transactions",
    )
    print(";\n".join(ddl.all_statements()) + ";")
