"""Bulk backfill: Sparkov CSVs → warehouse parquet with ORIGINAL event dates.

Training (FR-8) needs the 2019–2020 timeline in Hive for a leakage-free
time-based split; streaming replay re-stamps to "now", so the historical
load goes through this batch path instead. Output is schema-identical to
what the speed layer writes — both land in fraud.transactions_raw.

  spark-submit --master spark://spark-master:7077 \
    src/fraudpipe/batch/backfill.py --csv data/raw/sparkov/fraudTrain.csv ...

Python 3.10-compatible: runs inside the Spark image.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from typing import List, Optional

from fraudpipe.spark_job import SparkJob
from fraudpipe.warehouse.ddl import _HIVE_TYPES
from pyspark.sql import DataFrame
from pyspark.sql import functions as F


class SparkovBulkTransformer:
    """Raw all-string CSV DataFrame → the exact warehouse schema.

    Mirrors what Producer→EnvelopeParser→SinkEnricher do one record at a
    time, as set-based Spark expressions (same sha256 hash, same defaults).
    """

    def __init__(self, *, produced_at: str) -> None:
        self._produced_at = produced_at

    def transform(self, raw: DataFrame) -> DataFrame:
        ts = F.to_timestamp("trans_date_trans_time", "yyyy-MM-dd HH:mm:ss")
        out = raw.select(
            F.lit(1).alias("schema_version"),
            F.expr("uuid()").alias("event_id"),
            F.lit(self._produced_at).alias("produced_at"),
            F.col("trans_num").cast("string").alias("trans_num"),
            F.date_format(ts, "yyyy-MM-dd'T'HH:mm:ss").alias("ts"),
            F.sha2(F.col("cc_num").cast("string"), 256).alias("cc_num_hash"),
            F.col("merchant").cast("string"),
            F.col("category").cast("string"),
            F.col("amt").cast("double"),
            F.col("lat").cast("double"),
            F.col("long").cast("double"),
            F.col("merch_lat").cast("double"),
            F.col("merch_long").cast("double"),
            F.col("city_pop").cast("bigint"),
            F.col("job").cast("string"),
            F.col("dob").cast("string"),
            F.col("is_fraud").cast("int"),
            F.lit(True).alias("human_present"),
            F.lit(None).cast("string").alias("agent_id"),
            F.lit(None).cast("string").alias("protocol"),
            F.lit(None).cast("string").alias("mandate_id"),
            F.lit(None).cast("string").alias("mandate_hash"),
            F.lit(None).cast("string").alias("intent_scope"),
            F.to_date(ts).alias("dt"),
        )
        # single source of truth: refuse to emit anything the DDL doesn't know
        expected = set(_HIVE_TYPES) | {"dt"}
        assert set(out.columns) == expected, f"schema drift: {set(out.columns) ^ expected}"
        return out


class BulkBackfillJob(SparkJob):
    def __init__(
        self,
        *,
        csv_paths: List[str],
        warehouse_path: str = "hdfs://namenode:8020/data/raw/transactions",
        table: str = "fraud.transactions_raw",
        hive_metastore_uri: str = "thrift://metastore:9083",
    ) -> None:
        super().__init__(app_name="fraudpipe-backfill",
                         hive_metastore_uri=hive_metastore_uri)
        self._csv_paths = csv_paths
        self._warehouse_path = warehouse_path
        self._table = table

    def run(self) -> None:
        raw = self.spark.read.csv(self._csv_paths, header=True)
        produced_at = datetime.now(timezone.utc).isoformat()
        out = SparkovBulkTransformer(produced_at=produced_at).transform(raw)

        # one file per date directory instead of one per task per date
        out.repartition("dt").write.mode("append").partitionBy("dt").parquet(
            self._warehouse_path
        )
        self.spark.sql(f"MSCK REPAIR TABLE {self._table}")

        partitions = self.spark.sql(f"SHOW PARTITIONS {self._table}").count()
        print(f"backfill done: {self._table} now has {partitions} partitions")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", nargs="+", required=True,
                        help="CSV paths visible to the Spark cluster (/workspace/...)")
    parser.add_argument("--warehouse-path",
                        default="hdfs://namenode:8020/data/raw/transactions")
    parser.add_argument("--table", default="fraud.transactions_raw")
    parser.add_argument("--metastore-uri", default="thrift://metastore:9083")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    BulkBackfillJob(
        csv_paths=args.csv,
        warehouse_path=args.warehouse_path,
        table=args.table,
        hive_metastore_uri=args.metastore_uri,
    ).execute()
    return 0


if __name__ == "__main__":
    sys.exit(main())
