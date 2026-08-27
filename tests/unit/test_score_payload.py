import json

from typing import Iterator

import pytest
from pyspark.sql import SparkSession

from fraudpipe.streaming.score_payload import ScorePayloadSerializer


@pytest.fixture(scope="module")
def spark() -> Iterator[SparkSession]:
    session = (
        SparkSession.builder.master("local[2]")
        .appName("payload-tests")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    yield session
    session.stop()


class TestScorePayloadSerializer:
    def test_serializes_fr10_payload_with_latency(self, spark: SparkSession) -> None:
        scored = spark.createDataFrame(
            [("e-1", 0.93, 1, "2026-07-12T10:00:00+00:00")],
            ["event_id", "score", "is_fraud_pred", "produced_at"],
        )

        out = ScorePayloadSerializer(
            model_id="hdfs://namenode:8020/models/gbt"
        ).to_kafka_records(scored)

        assert set(out.columns) == {"key", "value"}
        record = out.collect()[0]
        assert record.key == "e-1"
        payload = json.loads(record.value)
        assert set(payload) == {"event_id", "score", "is_fraud_pred",
                                "latency_ms", "model"}
        assert payload["score"] == pytest.approx(0.93)
        assert payload["is_fraud_pred"] == 1
        assert payload["latency_ms"] >= 0
        # scores outlive model retrains — the consistency check must be able
        # to skip scores produced by a previous model generation
        assert payload["model"] == "hdfs://namenode:8020/models/gbt"
