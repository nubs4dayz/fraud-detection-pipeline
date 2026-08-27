"""Batch layer (FR-6): summary statistics over a Hive date range.

SummaryComputer holds the pure DataFrame logic (unit-testable locally);
BatchSummaryJob wires it to the Hive metastore for cluster runs:

  spark-submit --master spark://spark-master:7077 \
    src/fraudpipe/batch/summary.py --start 2026-07-01 --end 2026-07-31

Python 3.10-compatible: runs inside the apache/spark image.
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any, List, Optional

from fraudpipe.spark_job import SparkJob
from pyspark.sql import DataFrame
from pyspark.sql import functions as F


class SummaryComputer:
    """Aggregations demanded by FR-6, independent of where the data lives."""

    def restrict_to_range(self, df: DataFrame, *, start: str, end: str) -> DataFrame:
        return df.filter((F.col("dt") >= start) & (F.col("dt") <= end))

    def overall(self, df: DataFrame) -> dict[str, Any]:
        row = df.agg(
            F.count("*").alias("tx_count"),
            F.sum("is_fraud").alias("fraud_count"),
        ).collect()[0]
        tx, fraud = row.tx_count, row.fraud_count or 0
        return {
            "tx_count": tx,
            "fraud_count": fraud,
            "fraud_rate": fraud / tx if tx else 0.0,
        }

    def by_category(self, df: DataFrame) -> DataFrame:
        return df.groupBy("category").agg(
            F.count("*").alias("tx_count"),
            F.sum("is_fraud").alias("fraud_count"),
            F.sum("amt").alias("total_amount"),
            (F.sum("is_fraud") / F.count("*")).alias("fraud_rate"),
        )

    def amount_distribution(self, df: DataFrame) -> dict[str, Any]:
        p25, p50, p95 = df.approxQuantile("amt", [0.25, 0.5, 0.95], 0.01)
        row = df.agg(
            F.min("amt").alias("min"),
            F.max("amt").alias("max"),
            F.mean("amt").alias("mean"),
        ).collect()[0]
        return {
            "min": row["min"], "max": row["max"], "mean": row["mean"],
            "p25": p25, "p50": p50, "p95": p95,
        }


class BatchSummaryJob(SparkJob):
    """Reads a partition range from the Hive warehouse and prints the summary."""

    def __init__(
        self,
        *,
        start: str,
        end: str,
        table: str = "fraud.transactions_raw",
        hive_metastore_uri: str = "thrift://metastore:9083",
    ) -> None:
        super().__init__(app_name="fraudpipe-batch-summary",
                         hive_metastore_uri=hive_metastore_uri)
        self._start = start
        self._end = end
        self._table = table

    def run(self) -> None:
        computer = SummaryComputer()
        df = computer.restrict_to_range(
            self.spark.table(self._table), start=self._start, end=self._end
        ).cache()

        report = {
            "table": self._table,
            "range": {"start": self._start, "end": self._end},
            "overall": computer.overall(df),
            "amount_distribution": computer.amount_distribution(df),
            "by_category": [r.asDict() for r in computer.by_category(df)
                            .orderBy(F.desc("tx_count")).collect()],
        }
        print("=== BATCH SUMMARY ===")
        print(json.dumps(report, indent=2, default=str))


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", required=True, help="inclusive dt lower bound")
    parser.add_argument("--end", required=True, help="inclusive dt upper bound")
    parser.add_argument("--table", default="fraud.transactions_raw")
    parser.add_argument("--metastore-uri", default="thrift://metastore:9083")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    BatchSummaryJob(
        start=args.start,
        end=args.end,
        table=args.table,
        hive_metastore_uri=args.metastore_uri,
    ).execute()
    return 0


if __name__ == "__main__":
    sys.exit(main())
