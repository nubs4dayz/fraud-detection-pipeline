"""Customer profiles (PRD v2 §3.3, FR-18): per-card behavioural context
derived from TRAIN-PERIOD data only — profiles that peeked at test-period
behaviour would leak the evaluation.

ProfileAggregator is the pure transform (unit-tested); ProfileBuilderJob
wires it to the warehouse and writes parquet (for the stream's broadcast
join) plus JSON (for the console's mock profile endpoint).

Profile schema (one row per cc_num_hash):
  category_shares  map<category, share of card's transactions>
  known_merchants  array<string>, top-K by frequency
  home_lat/long    median transaction coordinates
  amt_mean/std     amount statistics (std 0.0 for single-tx cards)
  online_share     fraction of purchases in *_net categories
  tx_count         history size behind the profile

Python 3.10-compatible: runs inside the Spark image.
"""
from __future__ import annotations

import argparse
import sys
from typing import List, Optional

from fraudpipe.spark_job import SparkJob
from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F


class ProfileAggregator:
    """warehouse-shaped rows → one profile row per card."""

    def __init__(self, *, max_merchants: int = 100) -> None:
        self._max_merchants = max_merchants

    def build(self, history: DataFrame) -> DataFrame:
        base = history.groupBy("cc_num_hash").agg(
            F.percentile_approx("lat", 0.5).alias("home_lat"),
            F.percentile_approx("long", 0.5).alias("home_long"),
            F.avg("amt").alias("amt_mean"),
            F.coalesce(F.stddev_pop("amt"), F.lit(0.0)).alias("amt_std"),
            F.avg(F.col("category").endswith("_net").cast("double")).alias("online_share"),
            F.count("*").alias("tx_count"),
        )

        category_shares = (
            history.groupBy("cc_num_hash", "category").count()
            .withColumn(
                "share",
                F.col("count")
                / F.sum("count").over(
                    Window.partitionBy("cc_num_hash")
                ),
            )
            .groupBy("cc_num_hash")
            .agg(
                F.map_from_entries(
                    F.collect_list(F.struct("category", "share"))
                ).alias("category_shares")
            )
        )

        merchants = (
            history.groupBy("cc_num_hash", "merchant").count()
            .withColumn(
                "rank",
                F.row_number().over(
                    Window.partitionBy("cc_num_hash")
                    .orderBy(F.desc("count"), F.asc("merchant"))
                ),
            )
            .filter(F.col("rank") <= self._max_merchants)
            .groupBy("cc_num_hash")
            .agg(F.collect_list("merchant").alias("known_merchants"))
        )

        return base.join(category_shares, "cc_num_hash").join(merchants, "cc_num_hash")


class ProfileBuilderJob(SparkJob):
    """FR-18: build the profile store from the train-period warehouse."""

    def __init__(
        self,
        *,
        table: str = "fraud.transactions_raw",
        train_start: str = "2019-01-01",
        train_end: str = "2020-06-21",   # exclusive; matches the v1 test cutoff
        output_path: str = "hdfs://namenode:8020/data/profiles",
        max_merchants: int = 100,
        hive_metastore_uri: str = "thrift://metastore:9083",
    ) -> None:
        super().__init__(app_name="fraudpipe-profiles",
                         hive_metastore_uri=hive_metastore_uri)
        self._table = table
        self._train_start = train_start
        self._train_end = train_end
        self._output_path = output_path
        self._aggregator = ProfileAggregator(max_merchants=max_merchants)

    def run(self) -> None:
        history = self.spark.table(self._table).filter(
            (F.col("dt") >= self._train_start) & (F.col("dt") < self._train_end)
        )
        profiles = self._aggregator.build(history).cache()

        profiles.coalesce(1).write.mode("overwrite").parquet(
            self._output_path + "/parquet"
        )
        # one JSON object per line, for the console's mock profile endpoint
        profiles.coalesce(1).write.mode("overwrite").json(self._output_path + "/json")

        print(f"profiles built: {profiles.count()} cards "
              f"from [{self._train_start}, {self._train_end}) -> {self._output_path}")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", default="fraud.transactions_raw")
    parser.add_argument("--train-start", default="2019-01-01")
    parser.add_argument("--train-end", default="2020-06-21")
    parser.add_argument("--output-path", default="hdfs://namenode:8020/data/profiles")
    parser.add_argument("--max-merchants", type=int, default=100)
    parser.add_argument("--metastore-uri", default="thrift://metastore:9083")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    ProfileBuilderJob(
        table=args.table,
        train_start=args.train_start,
        train_end=args.train_end,
        output_path=args.output_path,
        max_merchants=args.max_merchants,
        hive_metastore_uri=args.metastore_uri,
    ).execute()
    return 0


if __name__ == "__main__":
    sys.exit(main())
