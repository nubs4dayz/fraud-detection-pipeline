"""Base class shared by all Spark entry points (speed layer + batch layer).

Owns SparkSession construction so every job gets consistent configuration;
subclasses implement run() (template-method pattern).

Python 3.10-compatible: imported inside the apache/spark image.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

from pyspark.sql import SparkSession


class SparkJob(ABC):
    """Template for a submittable Spark application."""

    def __init__(self, *, app_name: str, hive_metastore_uri: str = "") -> None:
        self._app_name = app_name
        self._hive_metastore_uri = hive_metastore_uri
        self._spark: "SparkSession | None" = None

    @property
    def spark(self) -> SparkSession:
        if self._spark is None:
            builder = SparkSession.builder.appName(self._app_name)
            if self._hive_metastore_uri:
                builder = (
                    builder.config("hive.metastore.uris", self._hive_metastore_uri)
                    # Spark 3.5 bundles the Hive 2.3.9 client, whose thrift
                    # calls (get_table) no longer exist on a Hive 4 metastore;
                    # the 3.1.3 client speaks both dialects.
                    .config("spark.sql.hive.metastore.version", "3.1.3")
                    .config("spark.sql.hive.metastore.jars", "maven")
                    .enableHiveSupport()
                )
            self._spark = builder.getOrCreate()
        return self._spark

    def execute(self) -> None:
        """Run the job and always release the session."""
        try:
            self.run()
        finally:
            if self._spark is not None:
                self._spark.stop()

    @abstractmethod
    def run(self) -> None: ...
