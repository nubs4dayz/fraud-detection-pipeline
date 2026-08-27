"""Spark smoke job: prove the cluster executes work; with --hdfs, prove parquet round-trip on HDFS."""
import sys

from pyspark.sql import SparkSession


def main() -> int:
    spark = SparkSession.builder.appName("smoke").getOrCreate()
    try:
        df = spark.createDataFrame([(i, i * i) for i in range(100)], ["n", "sq"])
        assert df.count() == 100
        if "--hdfs" in sys.argv:
            path = "hdfs://namenode:8020/smoke/parquet"
            df.write.mode("overwrite").parquet(path)
            back = spark.read.parquet(path)
            assert back.count() == 100, "HDFS parquet round-trip failed"
        print("SMOKE OK")
        return 0
    finally:
        spark.stop()


if __name__ == "__main__":
    sys.exit(main())
