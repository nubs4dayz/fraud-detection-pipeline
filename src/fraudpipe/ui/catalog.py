"""The demo UI's job catalog.

Every action wraps the corresponding documented `make` target — the UI shows
and runs exactly what the README tells a human to type, so the demo is
provably a thin face on the real pipeline.
"""
from __future__ import annotations

from typing import List, Mapping

from fraudpipe.ui.jobs import JobKind, JobRegistry, JobSpec


def _produce(params: Mapping[str, str]) -> List[str]:
    args = f"--limit {params.get('limit') or '2000'}"
    if params.get("malform_every"):
        args += f" --malform-every {params['malform_every']}"
    return ["make", "-s", "produce", f"RATE={params.get('rate') or '50'}", f"ARGS={args}"]


def _batch_summary(params: Mapping[str, str]) -> List[str]:
    return [
        "make", "-s", "batch-summary",
        f"START={params.get('start') or '2019-01-01'}",
        f"END={params.get('end') or '2099-12-31'}",
    ]


def _batch_score(params: Mapping[str, str]) -> List[str]:
    cmd = [
        "make", "-s", "batch-score",
        f"START={params.get('start') or '2019-01-01'}",
        f"END={params.get('end') or '2099-12-31'}",
    ]
    if params.get("compare"):
        cmd.append("COMPARE=1")
    return cmd


def _spark_driver_kill(pattern: str) -> List[str]:
    return [
        "docker", "compose", "exec", "-T", "spark-master",
        "pkill", "-f", pattern,
    ]


def build_registry() -> JobRegistry:
    registry = JobRegistry()
    registry.register(JobSpec(
        id="produce",
        panel="Ingestion",
        title="Replay transactions",
        description="Stream the dataset to Kafka as enveloped JSON, re-stamped "
                    "to now. Corrupt every Nth payload to exercise the dead-letter queue.",
        kind=JobKind.ONESHOT,
        build=_produce,
        params=["rate", "limit", "malform_every"],
    ))
    registry.register(JobSpec(
        id="backfill",
        panel="Ingestion",
        title="Backfill warehouse",
        description="Bulk-load the full CSVs into Hive with ORIGINAL 2019–2020 "
                    "dates (training prerequisite).",
        kind=JobKind.ONESHOT,
        build=lambda p: ["make", "-s", "backfill"],
    ))
    registry.register(JobSpec(
        id="stream",
        panel="Stream mode (speed layer)",
        title="Stream — ingest only",
        description="Stream mode without a model: validate, aggregate, "
                    "dead-letter, and land raw parquet in HDFS.",
        kind=JobKind.SERVICE,
        build=lambda p: ["make", "-s", "stream"],
        stop_build=lambda p: _spark_driver_kill("streaming/job.py"),
        exclusive_group="speed-layer",
    ))
    registry.register(JobSpec(
        id="stream-score",
        panel="Stream mode (speed layer)",
        title="Stream — live scoring",
        description="Stream mode with the trained model: scores every event in "
                    "flight and publishes to the fraud-scores topic.",
        kind=JobKind.SERVICE,
        build=lambda p: ["make", "-s", "stream-score"],
        stop_build=lambda p: _spark_driver_kill("streaming/scoring_job.py"),
        exclusive_group="speed-layer",
    ))
    registry.register(JobSpec(
        id="train",
        panel="Training & batch mode",
        title="Train model",
        description="Gradient-boosted trees with class weights on a leakage-free "
                    "time split; evaluates on held-out 2020-H2 and stores model + threshold.",
        kind=JobKind.ONESHOT,
        build=lambda p: ["make", "-s", "train"],
    ))
    registry.register(JobSpec(
        id="batch-summary",
        panel="Training & batch mode",
        title="Batch summary",
        description="Fraud rate, category volumes and amount distribution "
                    "over a Hive partition range.",
        kind=JobKind.ONESHOT,
        build=_batch_summary,
        params=["start", "end"],
    ))
    registry.register(JobSpec(
        id="batch-score",
        panel="Training & batch mode",
        title="Batch scoring — score a date range",
        description="Score a partition range with the same model the stream uses; "
                    "optionally verify stream and batch predictions agree exactly.",
        kind=JobKind.ONESHOT,
        build=_batch_score,
        params=["start", "end", "compare"],
    ))
    registry.register(JobSpec(
        id="build-profiles",
        panel="Context-enriched mode (v2)",
        title="Build customer profiles",
        description="Derive per-card context (favourite categories, known "
                    "merchants, home location, typical amounts) from "
                    "train-period history only.",
        kind=JobKind.ONESHOT,
        build=lambda p: ["make", "-s", "build-profiles"],
    ))
    registry.register(JobSpec(
        id="train-v2",
        panel="Context-enriched mode (v2)",
        title="Train context model (v2)",
        description="Same algorithm and split as v1; adds 24h spending "
                    "velocity and profile features. Report compares v1 and "
                    "v2 on the identical held-out period.",
        kind=JobKind.ONESHOT,
        build=lambda p: ["make", "-s", "train-v2"],
    ))
    registry.register(JobSpec(
        id="shap",
        panel="Context-enriched mode (v2)",
        title="Explain models (SHAP)",
        description="TreeExplainer attribution on both deployed models over "
                    "a seeded test-period sample — which features drive the "
                    "predictions.",
        kind=JobKind.ONESHOT,
        build=lambda p: ["make", "-s", "shap"],
    ))
    registry.register(JobSpec(
        id="stream-score-enriched",
        panel="Context-enriched mode (v2)",
        title="Stream — enriched scoring",
        description="Live scoring with the v2 model: per-batch 24h velocity "
                    "from the raw store plus the customer-profile broadcast "
                    "join; publishes to fraud-scores-enriched.",
        kind=JobKind.SERVICE,
        build=lambda p: ["make", "-s", "stream-score-v2"],
        stop_build=lambda p: _spark_driver_kill("streaming/enriched_scoring_job.py"),
        exclusive_group="speed-layer",
    ))
    return registry
