import time
from typing import Any, Optional

from fastapi.testclient import TestClient

from fraudpipe.ui.app import create_app
from fraudpipe.ui.inspectors import BatchScoreReport, KafkaPeek, ModelReport, ServiceState, StackHealth
from fraudpipe.ui.jobs import JobKind, JobRegistry, JobSpec


class FakeHealth(StackHealth):
    def __init__(self, services: list[ServiceState]) -> None:
        self._services = services

    def services(self) -> list[ServiceState]:
        return self._services


class FakePeek(KafkaPeek):
    def __init__(self, messages: dict[str, list[str]]) -> None:
        self._messages = messages

    def tail(self, topic: str, *, limit: int = 10) -> list[str]:
        return self._messages.get(topic, [])[-limit:]


class FakeReport(ModelReport):
    def __init__(self, report: Optional[dict[str, Any]]) -> None:
        self._report = report

    def load(self) -> Optional[dict[str, Any]]:
        return self._report


def demo_registry() -> JobRegistry:
    registry = JobRegistry()
    registry.register(JobSpec(
        id="produce", title="Replay transactions", description="demo",
        kind=JobKind.ONESHOT,
        build=lambda p: ["echo", f"produced rate={p.get('rate', '50')}"],
        params=["rate"],
    ))
    registry.register(JobSpec(
        id="stream", title="Speed layer", description="demo",
        kind=JobKind.SERVICE,
        build=lambda p: ["sh", "-c", "sleep 20"],
    ))
    registry.register(JobSpec(
        id="batch-score", title="Batch scoring", description="demo",
        kind=JobKind.ONESHOT,
        build=lambda p: ["echo", "scored"],
        params=["start", "end", "compare"],
    ))
    return registry


class FakeBatchReport(BatchScoreReport):
    def __init__(self, report: Optional[dict[str, Any]]) -> None:
        self._report = report

    def load(self) -> Optional[dict[str, Any]]:
        return self._report


def make_client(
    report: Optional[dict[str, Any]] = None,
    services: Optional[list[ServiceState]] = None,
    batch_report: Optional[dict[str, Any]] = None,
) -> TestClient:
    app = create_app(
        registry=demo_registry(),
        health=FakeHealth(services or [ServiceState("kafka", "running", "healthy")]),
        peek=FakePeek({"fraud-scores": ['{"event_id":"e1","score":0.9}']}),
        report=FakeReport(report),
        batch_report=FakeBatchReport(batch_report),
    )
    return TestClient(app)


class TestIndexPage:
    def test_renders_all_job_cards_with_their_commands(self) -> None:
        response = make_client().get("/")

        assert response.status_code == 200
        assert "Replay transactions" in response.text
        assert "echo" in response.text          # command shown for transparency
        assert "Speed layer" in response.text

    def test_health_fragment_shows_service_badge(self) -> None:
        response = make_client().get("/fragments/health")

        assert response.status_code == 200
        assert "kafka" in response.text
        assert "healthy" in response.text


class TestJobEndpoints:
    def test_start_runs_job_and_card_reflects_result(self) -> None:
        client = make_client()
        response = client.post("/jobs/produce/start", data={"rate": "300"})
        assert response.status_code == 200

        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            card = client.get("/jobs/produce/card").text
            if "succeeded" in card:
                break
            time.sleep(0.05)
        assert "succeeded" in card
        assert "produced rate=300" in card      # log tail rendered

    def test_stop_terminates_a_service(self) -> None:
        client = make_client()
        client.post("/jobs/stream/start", data={})
        response = client.post("/jobs/stream/stop")
        assert response.status_code == 200

        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            card = client.get("/jobs/stream/card").text
            if "stopped" in card:
                break
            time.sleep(0.05)
        assert "stopped" in card

    def test_unknown_job_is_404(self) -> None:
        assert make_client().post("/jobs/nope/start", data={}).status_code == 404

    def test_busy_job_start_renders_error_in_card(self) -> None:
        client = make_client()
        client.post("/jobs/stream/start", data={})
        response = client.post("/jobs/stream/start", data={})
        assert response.status_code == 200
        assert "already running" in response.text
        client.post("/jobs/stream/stop")


class TestDateParams:
    def test_start_end_render_as_date_inputs_defaulting_to_today(self) -> None:
        from datetime import date

        html = make_client().get("/").text

        assert 'type="date" name="start"' in html
        assert 'type="date" name="end"' in html
        assert f'value="{date.today().isoformat()}"' in html


class TestFragments:
    def test_topic_fragment_lists_messages(self) -> None:
        response = make_client().get("/fragments/topic/fraud-scores")

        assert response.status_code == 200
        assert "e1" in response.text

    def test_report_fragment_renders_metrics_table(self) -> None:
        report = {
            "threshold": 0.96,
            "split": {"train": ["2019-01-01", "2020-05-01"],
                      "validation": ["2020-05-01", "2020-06-21"],
                      "test": ["2020-06-21", "2020-12-31"]},
            "metrics_on_test": {"auc_pr": 0.783, "auc_roc": 0.996, "precision_at_100": 1.0},
        }
        response = make_client(report=report).get("/fragments/report")

        assert "0.783" in response.text
        assert "auc_pr" in response.text

    def test_report_fragment_handles_untrained_state(self) -> None:
        response = make_client(report=None).get("/fragments/report")

        assert response.status_code == 200
        assert "No trained model" in response.text


class TestBatchReportFragment:
    def test_renders_consistency_verdict_and_counts(self) -> None:
        report = {
            "range": ["2026-07-20", "2026-07-20"],
            "scored": 4988,
            "flagged_fraud": 14,
            "consistency": {"compared": 4988, "prediction_mismatches": 0,
                            "max_score_delta": 0.0, "stream_only": 17988,
                            "batch_only": 0, "consistent": True},
        }
        html = make_client(batch_report=report).get("/fragments/batch-report").text

        assert "4988" in html
        assert "14" in html
        assert "CONSISTENT" in html

    def test_inconsistent_run_shows_alarm(self) -> None:
        report = {
            "range": ["2026-07-20", "2026-07-20"], "scored": 10, "flagged_fraud": 1,
            "consistency": {"compared": 10, "prediction_mismatches": 3,
                            "max_score_delta": 0.4, "stream_only": 0,
                            "batch_only": 0, "consistent": False},
        }
        html = make_client(batch_report=report).get("/fragments/batch-report").text

        assert "MISMATCH" in html

    def test_run_without_compare_still_renders_counts(self) -> None:
        report = {"range": ["2026-07-01", "2026-07-20"], "scored": 5000,
                  "flagged_fraud": 12}
        html = make_client(batch_report=report).get("/fragments/batch-report").text

        assert "5000" in html
        assert "consistency not requested" in html

    def test_no_run_yet(self) -> None:
        html = make_client(batch_report=None).get("/fragments/batch-report").text

        assert "No batch scoring run yet" in html


class TestV2Panels:
    def _client(self) -> TestClient:
        from typing import Any as _Any

        from fraudpipe.ui.inspectors import ProfileStore, ShapReport, V2Report

        class FakeV2(V2Report):
            def __init__(self) -> None: pass
            def load(self) -> Optional[dict[str, _Any]]:
                return {
                    "threshold": 0.9,
                    "metrics_on_test": {"auc_pr": 0.81, "auc_roc": 0.99},
                    "v1_metrics_on_test": {"auc_pr": 0.78, "auc_roc": 0.99},
                }

        class FakeShap(ShapReport):
            def __init__(self) -> None: pass
            def load(self) -> Optional[dict[str, _Any]]:
                return {"sample_size": 2000,
                        "v1": [{"name": "log_amt", "mean_abs_shap": 1.2, "mean_shap": 0.8}],
                        "v2": [{"name": "amt_24h_log", "mean_abs_shap": 0.9, "mean_shap": 0.5},
                               {"name": "home_km", "mean_abs_shap": 0.4, "mean_shap": -0.1}]}

        class FakeProfiles(ProfileStore):
            def __init__(self) -> None: pass
            def get(self, cc_num_hash: str) -> Optional[dict[str, _Any]]:
                if cc_num_hash == "abc123":
                    return {"cc_num_hash": "abc123", "amt_mean": 40.0,
                            "tx_count": 4, "online_share": 0.25,
                            "category_shares": {"grocery_pos": 0.75},
                            "known_merchants": ["m1"],
                            "home_lat": 41.0, "home_long": 21.0, "amt_std": 20.0}
                return None

        app = create_app(
            registry=demo_registry(),
            health=FakeHealth([ServiceState("kafka", "running", "healthy")]),
            peek=FakePeek({"fraud-scores-enriched": ['{"event_id":"en-1","score":0.4}']}),
            report=FakeReport(None),
            batch_report=FakeBatchReport(None),
            v2_report=FakeV2(),
            shap_report=FakeShap(),
            profile_store=FakeProfiles(),
        )
        return TestClient(app)

    def test_profile_endpoint_serves_json(self) -> None:
        response = self._client().get("/profile/abc123")
        assert response.status_code == 200
        assert response.json()["amt_mean"] == 40.0

    def test_profile_endpoint_404_for_unknown_card(self) -> None:
        assert self._client().get("/profile/nope").status_code == 404

    def test_profile_inspector_fragment_renders_profile(self) -> None:
        html = self._client().get("/fragments/profile?hash=abc123").text
        assert "grocery_pos" in html
        assert "curl" in html            # command transparency

    def test_profile_inspector_handles_missing(self) -> None:
        html = self._client().get("/fragments/profile?hash=zzz").text
        assert "No profile" in html

    def test_shap_fragment_renders_bars_for_both_models(self) -> None:
        html = self._client().get("/fragments/shap").text
        assert "log_amt" in html and "amt_24h_log" in html
        assert 'class="shap-bar"' in html

    def test_v2_report_fragment_compares_models(self) -> None:
        html = self._client().get("/fragments/v2-report").text
        assert "0.81" in html and "0.78" in html   # v2 and v1 side by side
