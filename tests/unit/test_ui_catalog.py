from fraudpipe.ui.catalog import build_registry
from fraudpipe.ui.jobs import JobKind


class TestPipelineCatalog:
    def setup_method(self) -> None:
        self.registry = build_registry()
        self.by_id = {j.spec.id: j.spec for j in self.registry.all()}

    def test_every_pipeline_action_is_present(self) -> None:
        assert set(self.by_id) >= {
            "produce", "backfill", "stream", "stream-score",
            "train", "batch-summary", "batch-score",
        }

    def test_commands_wrap_the_documented_make_targets(self) -> None:
        # transparency: buttons run exactly what the README documents
        for spec in self.by_id.values():
            assert spec.build({})[:2] == ["make", "-s"]

    def test_produce_params_reach_the_command(self) -> None:
        cmd = self.by_id["produce"].build(
            {"rate": "250", "limit": "5000", "malform_every": "100"}
        )
        joined = " ".join(cmd)
        assert "RATE=250" in joined
        assert "--limit 5000" in joined
        assert "--malform-every 100" in joined

    def test_produce_omits_malform_flag_when_blank(self) -> None:
        cmd = self.by_id["produce"].build({"rate": "50", "limit": "1000", "malform_every": ""})
        assert "--malform-every" not in " ".join(cmd)

    def test_streaming_jobs_are_stoppable_services_with_container_teardown(self) -> None:
        for job_id in ("stream", "stream-score"):
            spec = self.by_id[job_id]
            assert spec.kind is JobKind.SERVICE
            assert spec.stop_build is not None
            assert "pkill" in " ".join(spec.stop_build({}))

    def test_batch_score_range_and_compare_flag(self) -> None:
        cmd = self.by_id["batch-score"].build(
            {"start": "2026-07-12", "end": "2026-07-12", "compare": "on"}
        )
        joined = " ".join(cmd)
        assert "START=2026-07-12" in joined
        assert "COMPARE=1" in joined

        no_compare = self.by_id["batch-score"].build(
            {"start": "2026-07-12", "end": "2026-07-12"}
        )
        assert "COMPARE" not in " ".join(no_compare)

    def test_stream_modes_are_mutually_exclusive(self) -> None:
        assert self.by_id["stream"].exclusive_group == "speed-layer"
        assert self.by_id["stream-score"].exclusive_group == "speed-layer"

    def test_v2_jobs_present_in_enriched_panel(self) -> None:
        for job_id in ("build-profiles", "train-v2", "shap", "stream-score-enriched"):
            assert job_id in self.by_id, f"missing {job_id}"
            assert self.by_id[job_id].panel == "Context-enriched mode (v2)"
            assert self.by_id[job_id].build({})[:2] == ["make", "-s"]

    def test_enriched_stream_is_exclusive_stoppable_service(self) -> None:
        spec = self.by_id["stream-score-enriched"]
        assert spec.kind is JobKind.SERVICE
        assert spec.exclusive_group == "speed-layer"
        assert spec.stop_build is not None
        assert "enriched_scoring_job" in " ".join(spec.stop_build({}))
