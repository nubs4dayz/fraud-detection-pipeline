"""Stateless per-event features (FR-8, constrained by FR-11).

Every feature derives from a single transaction record, so streaming and
batch scoring compute *identical* values by construction — which is what
makes the FR-11 stream/batch consistency check provable rather than lucky.

NFR-5: nothing here reads or requires `is_fraud`.
Python 3.10-compatible: runs inside the Spark image.
"""
from __future__ import annotations

from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F

EARTH_RADIUS_KM = 6371.0088


class FeatureEngineer:
    """Adds the model's feature columns to any envelope-shaped DataFrame."""

    FEATURE_NAMES = [
        "log_amt",
        "geo_km",
        "hour",
        "day_of_week",
        "age_years",
        "log_city_pop",
    ]

    def with_features(self, df: DataFrame) -> DataFrame:
        ts = F.to_timestamp("ts")
        return (
            df.withColumn("log_amt", F.log1p(F.col("amt")))
            .withColumn("geo_km", self._haversine_km())
            .withColumn("hour", F.hour(ts))
            .withColumn("day_of_week", F.dayofweek(ts))
            .withColumn(
                "age_years",
                F.datediff(F.to_date(ts), F.to_date("dob")) / F.lit(365.25),
            )
            .withColumn("log_city_pop", F.log1p(F.col("city_pop")))
        )

    @staticmethod
    def _haversine_km() -> Column:
        lat1, lat2 = F.radians("lat"), F.radians("merch_lat")
        dlat = F.radians(F.col("merch_lat") - F.col("lat"))
        dlon = F.radians(F.col("merch_long") - F.col("long"))
        a = (
            F.pow(F.sin(dlat / 2), 2)
            + F.cos(lat1) * F.cos(lat2) * F.pow(F.sin(dlon / 2), 2)
        )
        return F.lit(2 * EARTH_RADIUS_KM) * F.asin(F.sqrt(a))
