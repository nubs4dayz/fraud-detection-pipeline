"""Context-enriched features (PRD v2 §3.4, FR-20).

ProfileJoiner attaches the customer profile (or neutral defaults +
profile_missing=1 for unseen cards); EnrichedFeatureEngineer then extends
the v1 stateless features with nine context features — including the
professor's distance correction: physical distance is zeroed for online
purchases, and location anomaly is measured against the profile's HOME,
not the transaction's own GPS.

Expects `amt_24h` (VelocityFeature) already present on the input.
NFR-5 holds: nothing here reads `is_fraud`.
Python 3.10-compatible: runs inside the Spark image.
"""
from __future__ import annotations

from fraudpipe.ml.features import EARTH_RADIUS_KM, FeatureEngineer
from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F

PROFILE_COLUMNS = [
    "category_shares", "known_merchants", "home_lat", "home_long",
    "amt_mean", "amt_std", "online_share", "tx_count",
]


class ProfileJoiner:
    """Left-joins the profile store onto envelope-shaped events.

    Unknown cards get neutral defaults and an explicit profile_missing=1 —
    absence of history is itself a signal the model may use."""

    def __init__(self, profiles: DataFrame) -> None:
        self._profiles = profiles

    def join(self, df: DataFrame) -> DataFrame:
        joined = df.join(
            F.broadcast(self._profiles.select("cc_num_hash", *PROFILE_COLUMNS)),
            "cc_num_hash",
            "left",
        )
        return (
            joined.withColumn(
                "profile_missing", F.col("amt_mean").isNull().cast("int")
            )
            .withColumn("home_lat", F.coalesce("home_lat", "lat"))
            .withColumn("home_long", F.coalesce("home_long", "long"))
            .withColumn("amt_mean", F.coalesce("amt_mean", F.lit(0.0)))
            .withColumn("amt_std", F.coalesce("amt_std", F.lit(0.0)))
            .withColumn("online_share", F.coalesce("online_share", F.lit(0.0)))
            .withColumn("tx_count", F.coalesce("tx_count", F.lit(0)))
        )


class EnrichedFeatureEngineer(FeatureEngineer):
    """v1 features + velocity + profile context (the v2 feature space)."""

    CONTEXT_FEATURES = [
        "amt_24h_log",
        "is_online",
        "geo_km_physical",
        "home_km",
        "category_affinity",
        "merchant_known",
        "amt_zscore",
        "online_affinity_gap",
        "profile_missing",
    ]
    FEATURE_NAMES = FeatureEngineer.FEATURE_NAMES + CONTEXT_FEATURES

    def with_features(self, df: DataFrame) -> DataFrame:
        base = super().with_features(df)
        is_online = F.col("category").endswith("_net").cast("int")
        return (
            base.withColumn("amt_24h_log", F.log1p(F.col("amt_24h")))
            .withColumn("is_online", is_online)
            .withColumn(
                "geo_km_physical",
                F.col("geo_km") * (F.lit(1) - F.col("is_online")),
            )
            .withColumn("home_km", self._haversine_between(
                "home_lat", "home_long", "merch_lat", "merch_long"))
            .withColumn(
                "category_affinity",
                F.coalesce(
                    F.element_at(F.col("category_shares"), F.col("category")),
                    F.lit(0.0),
                ),
            )
            .withColumn(
                "merchant_known",
                F.coalesce(
                    F.array_contains(F.col("known_merchants"), F.col("merchant")),
                    F.lit(False),
                ).cast("int"),
            )
            .withColumn(
                "amt_zscore",
                (F.col("amt") - F.col("amt_mean"))
                / F.when(F.col("amt_std") > 0, F.col("amt_std")).otherwise(F.lit(1.0)),
            )
            .withColumn(
                "online_affinity_gap",
                F.col("is_online").cast("double") - F.col("online_share"),
            )
        )

    @staticmethod
    def _haversine_between(lat1: str, lon1: str, lat2: str, lon2: str) -> Column:
        rlat1, rlat2 = F.radians(lat1), F.radians(lat2)
        dlat = F.radians(F.col(lat2) - F.col(lat1))
        dlon = F.radians(F.col(lon2) - F.col(lon1))
        a = (
            F.pow(F.sin(dlat / 2), 2)
            + F.cos(rlat1) * F.cos(rlat2) * F.pow(F.sin(dlon / 2), 2)
        )
        return F.lit(2 * EARTH_RADIUS_KM) * F.asin(F.sqrt(a))
