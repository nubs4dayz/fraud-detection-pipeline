"""Read-only views the demo UI renders: stack health, topic peeks, and the
trained model's evaluation report.

External effects are injected (a runner callable / consumer factory), so the
classes are unit-testable without Docker or Kafka.
"""
from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from typing import Any, Callable, List, Optional

Runner = Callable[[List[str]], str]


def _run(cmd: List[str]) -> str:
    return subprocess.run(
        cmd, capture_output=True, text=True, check=True, timeout=30
    ).stdout


@dataclass(frozen=True)
class ServiceState:
    name: str
    state: str
    health: str
    exit_code: int = 0

    @property
    def healthy(self) -> bool:
        # running + passing (or absent) healthcheck is healthy; a clean exit
        # is also healthy — one-shot init containers end that way by design
        if self.state == "running":
            return self.health in ("healthy", "")
        return self.state == "exited" and self.exit_code == 0


class StackHealth:
    def __init__(self, *, runner: Runner = _run) -> None:
        self._runner = runner

    def services(self) -> List[ServiceState]:
        try:
            output = self._runner(["docker", "compose", "ps", "-a", "--format", "json"])
        except Exception:
            return []
        services = []
        for line in output.splitlines():
            if not line.strip():
                continue
            info = json.loads(line)
            services.append(ServiceState(
                name=info.get("Service", "?"),
                state=info.get("State", "unknown"),
                health=info.get("Health", ""),
                exit_code=int(info.get("ExitCode", 0)),
            ))
        return services


class KafkaPeek:
    """Tails the last N messages of a topic via a real (or fake) consumer."""

    def __init__(
        self,
        *,
        consumer_factory: Optional[Callable[[], Any]] = None,
        bootstrap: str = "localhost:9092",
    ) -> None:
        self._consumer_factory = consumer_factory or (lambda: self._real_consumer(bootstrap))

    @staticmethod
    def _real_consumer(bootstrap: str) -> Any:
        from confluent_kafka import Consumer

        return Consumer({
            "bootstrap.servers": bootstrap,
            "group.id": "fraudpipe-ui-peek",
            "enable.auto.commit": False,
            "auto.offset.reset": "latest",
        })

    def tail(self, topic: str, *, limit: int = 10) -> List[str]:
        from confluent_kafka import TopicPartition

        consumer = self._consumer_factory()
        try:
            # partition count comes from broker metadata — topics differ (6/3/3)
            metadata = consumer.list_topics(topic, timeout=5)
            partition_count = len(metadata.topics[topic].partitions)
            if partition_count == 0:
                return []
            assignments = []
            expected = 0
            # unkeyed producers (e.g. the DLQ sink) batch whole writes onto a
            # single partition, so the newest `limit` messages may all live in
            # one place — read a full `limit` from EVERY partition's tail
            per_partition = limit
            for partition in range(partition_count):
                tp = TopicPartition(topic, partition)
                low, high = consumer.get_watermark_offsets(tp, timeout=5)
                start = max(low, high - per_partition)
                if high > start:
                    assignments.append(TopicPartition(topic, partition, start))
                    expected += high - start
            if expected == 0:
                return []
            consumer.assign(assignments)

            stamped: List[tuple[int, str]] = []
            polls_left = expected * 4  # generous poll budget, bounded
            while len(stamped) < expected and polls_left > 0:
                polls_left -= 1
                msg = consumer.poll(0.5)
                if msg is None or msg.error() is not None:
                    continue
                value = msg.value()
                if value is not None:
                    _, ts_ms = msg.timestamp()
                    stamped.append((ts_ms, value.decode("utf-8", errors="replace")))
            # poll order across partitions is arbitrary — sort by broker
            # timestamp so the feed reads newest-first
            stamped.sort(key=lambda pair: pair[0], reverse=True)
            return [value for _, value in stamped[:limit]]
        finally:
            consumer.close()


class ModelReport:
    """Loads the training metadata (threshold, split, evaluation metrics) from HDFS."""

    META_CAT = [
        "docker", "compose", "exec", "-T", "namenode",
        "bash", "-c", "hdfs dfs -cat /models/gbt_meta/part-*",
    ]

    def __init__(self, *, runner: Runner = _run) -> None:
        self._runner = runner

    def load(self) -> Optional[dict[str, Any]]:
        try:
            raw = self._runner(self.META_CAT)
            report: dict[str, Any] = json.loads(raw)
            return report
        except Exception:
            return None


class BatchScoreReport(ModelReport):
    """Loads the most recent batch-scoring report (counts + consistency)."""

    META_CAT = [
        "docker", "compose", "exec", "-T", "namenode",
        "bash", "-c", "hdfs dfs -cat /data/scores/batch_meta/part-*",
    ]


class V2Report(ModelReport):
    """Loads the v2 training report (v1-vs-v2 metrics, PRD v2 FR-21)."""

    META_CAT = [
        "docker", "compose", "exec", "-T", "namenode",
        "bash", "-c", "hdfs dfs -cat /models/gbt_v2_meta/part-*",
    ]


class ShapReport(ModelReport):
    """Loads the SHAP explainability summary (PRD v2 FR-16)."""

    META_CAT = [
        "docker", "compose", "exec", "-T", "namenode",
        "bash", "-c", "hdfs dfs -cat /models/shap_meta/part-*",
    ]


class ProfileStore:
    """Per-card profile lookup for the mock endpoint + inspector (FR-19).

    Reads the JSON-lines store the ProfileBuilder writes; absent store or
    unknown card degrade to None."""

    PROFILES_CAT = [
        "docker", "compose", "exec", "-T", "namenode",
        "bash", "-c", "hdfs dfs -cat /data/profiles/json/part-*",
    ]

    def __init__(self, *, runner: Runner = _run) -> None:
        self._runner = runner

    def get(self, cc_num_hash: str) -> Optional[dict[str, Any]]:
        try:
            raw = self._runner(self.PROFILES_CAT)
        except Exception:
            return None
        for line in raw.splitlines():
            if not line.strip():
                continue
            profile: dict[str, Any] = json.loads(line)
            if profile.get("cc_num_hash") == cc_num_hash:
                return profile
        return None

    def sample(self, n: int) -> list[str]:
        """First N card hashes — the inspector offers them as starting points."""
        try:
            raw = self._runner(self.PROFILES_CAT)
        except Exception:
            return []
        hashes: list[str] = []
        for line in raw.splitlines():
            if not line.strip():
                continue
            hashes.append(str(json.loads(line).get("cc_num_hash", "")))
            if len(hashes) >= n:
                break
        return hashes
