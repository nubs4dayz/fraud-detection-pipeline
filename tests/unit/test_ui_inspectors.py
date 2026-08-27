import json

from fraudpipe.ui.inspectors import BatchScoreReport, KafkaPeek, ModelReport, StackHealth


class TestStackHealth:
    def test_parses_compose_ps_json_lines(self) -> None:
        payload = "\n".join([
            json.dumps({"Service": "kafka", "State": "running", "Health": "healthy"}),
            json.dumps({"Service": "namenode", "State": "running", "Health": "healthy"}),
            json.dumps({"Service": "spark-worker", "State": "running", "Health": ""}),
        ])
        health = StackHealth(runner=lambda cmd: payload)

        services = health.services()

        assert [s.name for s in services] == ["kafka", "namenode", "spark-worker"]
        assert services[0].healthy is True
        assert services[2].healthy is True  # no healthcheck defined counts as ok when running

    def test_crashed_service_is_unhealthy(self) -> None:
        payload = json.dumps(
            {"Service": "hiveserver2", "State": "exited", "Health": "", "ExitCode": 137}
        )
        health = StackHealth(runner=lambda cmd: payload)

        assert health.services()[0].healthy is False

    def test_completed_init_container_counts_as_healthy(self) -> None:
        # one-shot containers (kafka-init) exit 0 by design — that is success
        payload = json.dumps(
            {"Service": "kafka-init", "State": "exited", "Health": "", "ExitCode": 0}
        )
        health = StackHealth(runner=lambda cmd: payload)

        service = health.services()[0]
        assert service.healthy is True
        assert service.state == "exited"

    def test_docker_failure_yields_empty_list(self) -> None:
        def broken(cmd: list[str]) -> str:
            raise RuntimeError("docker not running")

        assert StackHealth(runner=broken).services() == []


class FakeMessage:
    def __init__(self, value: bytes, ts_ms: int = 0) -> None:
        self._value = value
        self._ts_ms = ts_ms

    def value(self) -> bytes:
        return self._value

    def timestamp(self) -> tuple[int, int]:
        return (1, self._ts_ms)

    def error(self) -> None:
        return None


class FakePartitionMeta:
    pass


class FakeTopicMeta:
    def __init__(self, n_partitions: int) -> None:
        self.partitions = {i: FakePartitionMeta() for i in range(n_partitions)}


class FakeClusterMeta:
    def __init__(self, topic: str, n_partitions: int) -> None:
        self.topics = {topic: FakeTopicMeta(n_partitions)}


class FakeConsumer:
    def __init__(self, payloads: list[bytes], n_partitions: int = 1,
                 timestamps: list[int] | None = None) -> None:
        ts = timestamps or [0] * len(payloads)
        self._messages = [FakeMessage(p, t) for p, t in zip(payloads, ts)]
        self._n_partitions = n_partitions
        self.closed = False

    def list_topics(self, topic: str, timeout: float = 0) -> FakeClusterMeta:
        return FakeClusterMeta(topic, self._n_partitions)

    def get_watermark_offsets(self, tp: object, timeout: float = 0) -> tuple[int, int]:
        return (0, len(self._messages))

    def assign(self, tps: list[object]) -> None:
        pass

    def poll(self, timeout: float) -> "FakeMessage | None":
        return self._messages.pop(0) if self._messages else None

    def close(self) -> None:
        self.closed = True


class PartitionedFakeConsumer:
    """Fake with real per-partition message lists and offset-based assignment."""

    def __init__(self, partitions: dict[int, list[FakeMessage]]) -> None:
        self._partitions = partitions
        self._queue: list[FakeMessage] = []
        self.closed = False

    def list_topics(self, topic: str, timeout: float = 0) -> FakeClusterMeta:
        return FakeClusterMeta(topic, len(self._partitions))

    def get_watermark_offsets(self, tp: object, timeout: float = 0) -> tuple[int, int]:
        return (0, len(self._partitions[getattr(tp, "partition")]))

    def assign(self, tps: list[object]) -> None:
        for tp in tps:
            partition = getattr(tp, "partition")
            offset = getattr(tp, "offset")
            self._queue.extend(self._partitions[partition][offset:])

    def poll(self, timeout: float) -> "FakeMessage | None":
        return self._queue.pop(0) if self._queue else None

    def close(self) -> None:
        self.closed = True


class TestKafkaPeek:
    def test_returns_decoded_recent_messages(self) -> None:
        consumer = FakeConsumer([b'{"n":1}', b'{"n":2}'])
        peek = KafkaPeek(consumer_factory=lambda: consumer)

        messages = peek.tail("fraud-scores", limit=5)

        assert messages == ['{"n":1}', '{"n":2}']
        assert consumer.closed

    def test_empty_topic_returns_empty_list(self) -> None:
        peek = KafkaPeek(consumer_factory=lambda: FakeConsumer([]))
        assert peek.tail("transactions-dlq", limit=5) == []

    def test_newest_messages_come_first_across_partitions(self) -> None:
        # poll order across partitions is arbitrary — display order must be
        # by broker timestamp, newest first
        consumer = PartitionedFakeConsumer({
            0: [FakeMessage(b"a", ts_ms=100), FakeMessage(b"c", ts_ms=300)],
            1: [FakeMessage(b"b", ts_ms=200), FakeMessage(b"d", ts_ms=400)],
        })
        peek = KafkaPeek(consumer_factory=lambda: consumer)

        assert peek.tail("transactions-dlq", limit=3) == ["d", "c", "b"]

    def test_clustered_partition_is_fully_represented(self) -> None:
        # unkeyed producers (the DLQ sink) batch onto ONE partition — the
        # newest N messages may all live there, so the peek must read a full
        # `limit` from every partition, not limit/partitions
        consumer = PartitionedFakeConsumer({
            0: [FakeMessage(f"new-{i}".encode(), ts_ms=1000 + i) for i in range(5)],
            1: [FakeMessage(b"old-a", ts_ms=10)],
            2: [FakeMessage(b"old-b", ts_ms=20)],
        })
        peek = KafkaPeek(consumer_factory=lambda: consumer)

        assert peek.tail("transactions-dlq", limit=4) == [
            "new-4", "new-3", "new-2", "new-1",
        ]

    def test_partition_count_comes_from_broker_metadata(self) -> None:
        # topic with 3 partitions must not be probed for partition 3+
        consumer = FakeConsumer([b"a"], n_partitions=3)
        probed: list[int] = []
        original = consumer.get_watermark_offsets

        def spy(tp: object, timeout: float = 0) -> tuple[int, int]:
            probed.append(getattr(tp, "partition"))
            return original(tp, timeout)

        consumer.get_watermark_offsets = spy  # type: ignore[method-assign]
        KafkaPeek(consumer_factory=lambda: consumer).tail("fraud-scores", limit=5)

        assert probed == [0, 1, 2]


class TestModelReport:
    def test_parses_training_metadata_json(self) -> None:
        meta = {"threshold": 0.96, "metrics_on_test": {"auc_pr": 0.78}}
        report = ModelReport(runner=lambda cmd: json.dumps(meta))

        loaded = report.load()

        assert loaded is not None
        assert loaded["threshold"] == 0.96

    def test_missing_model_yields_none(self) -> None:
        def no_model(cmd: list[str]) -> str:
            raise RuntimeError("no such file")

        assert ModelReport(runner=no_model).load() is None


class TestBatchScoreReport:
    def test_reads_the_batch_report_not_the_model_meta(self) -> None:
        seen: list[list[str]] = []

        def runner(cmd: list[str]) -> str:
            seen.append(cmd)
            return json.dumps({"scored": 4988, "consistency": {"consistent": True}})

        loaded = BatchScoreReport(runner=runner).load()

        assert loaded is not None
        assert loaded["scored"] == 4988
        assert any("batch_meta" in part for part in seen[0])

    def test_no_run_yet_yields_none(self) -> None:
        def missing(cmd: list[str]) -> str:
            raise RuntimeError("no such file")

        assert BatchScoreReport(runner=missing).load() is None


class TestV2AndShapReports:
    def test_v2_report_reads_gbt_v2_meta(self) -> None:
        from fraudpipe.ui.inspectors import V2Report

        seen: list[list[str]] = []

        def runner(cmd: list[str]) -> str:
            seen.append(cmd)
            return json.dumps({"threshold": 0.9, "metrics_on_test": {"auc_pr": 0.8}})

        assert V2Report(runner=runner).load() is not None
        assert any("gbt_v2_meta" in part for part in seen[0])

    def test_shap_report_reads_shap_meta(self) -> None:
        from fraudpipe.ui.inspectors import ShapReport

        seen: list[list[str]] = []

        def runner(cmd: list[str]) -> str:
            seen.append(cmd)
            return json.dumps({"v1": [{"name": "log_amt", "mean_abs_shap": 1.0}]})

        loaded = ShapReport(runner=runner).load()
        assert loaded is not None and loaded["v1"][0]["name"] == "log_amt"
        assert any("shap_meta" in part for part in seen[0])


class TestProfileStore:
    PROFILES_JSONL = "\n".join([
        json.dumps({"cc_num_hash": "abc", "amt_mean": 40.0, "tx_count": 4}),
        json.dumps({"cc_num_hash": "def", "amt_mean": 10.0, "tx_count": 1}),
    ])

    def test_returns_profile_by_hash(self) -> None:
        from fraudpipe.ui.inspectors import ProfileStore

        store = ProfileStore(runner=lambda cmd: self.PROFILES_JSONL)

        profile = store.get("abc")
        assert profile is not None and profile["amt_mean"] == 40.0

    def test_unknown_hash_returns_none(self) -> None:
        from fraudpipe.ui.inspectors import ProfileStore

        assert ProfileStore(runner=lambda cmd: self.PROFILES_JSONL).get("zzz") is None

    def test_unbuilt_store_degrades_to_none(self) -> None:
        from fraudpipe.ui.inspectors import ProfileStore

        def missing(cmd: list[str]) -> str:
            raise RuntimeError("no such file")

        assert ProfileStore(runner=missing).get("abc") is None

    def test_sample_returns_first_hashes_for_the_inspector(self) -> None:
        from fraudpipe.ui.inspectors import ProfileStore

        store = ProfileStore(runner=lambda cmd: self.PROFILES_JSONL)

        assert store.sample(1) == ["abc"]
        assert store.sample(5) == ["abc", "def"]

    def test_sample_degrades_to_empty_without_store(self) -> None:
        from fraudpipe.ui.inspectors import ProfileStore

        def missing(cmd: list[str]) -> str:
            raise RuntimeError("no store")

        assert ProfileStore(runner=missing).sample(3) == []
