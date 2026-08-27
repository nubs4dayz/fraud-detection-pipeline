"""Demo console: a thin FastAPI + Jinja face over the pipeline's CLI.

Run with:  make ui   →  http://localhost:8500

Every collaborator (job registry, health, topic peek, model report) is
injected, so routes are unit-testable with fakes and the app builds without
Docker or Kafka present.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from fraudpipe.ui.catalog import build_registry
from fraudpipe.ui.inspectors import (
    BatchScoreReport,
    KafkaPeek,
    ModelReport,
    ProfileStore,
    ShapReport,
    StackHealth,
    V2Report,
)
from fraudpipe.ui.jobs import JobBusyError, JobRegistry, ManagedJob

_HERE = Path(__file__).parent

BUILTIN_UIS = [
    ("HDFS NameNode", "http://localhost:9870"),
    ("Spark Master", "http://localhost:8180"),
    ("HiveServer2", "http://localhost:10002"),
]

def panels_of(registry: JobRegistry) -> list[tuple[str, list[ManagedJob]]]:
    """Group jobs by their spec's panel, preserving registration order."""
    grouped: dict[str, list[ManagedJob]] = {}
    for job in registry.all():
        grouped.setdefault(job.spec.panel, []).append(job)
    return list(grouped.items())


def create_app(
    *,
    registry: JobRegistry | None = None,
    health: StackHealth | None = None,
    peek: KafkaPeek | None = None,
    report: ModelReport | None = None,
    batch_report: BatchScoreReport | None = None,
    v2_report: V2Report | None = None,
    shap_report: ShapReport | None = None,
    profile_store: ProfileStore | None = None,
) -> FastAPI:
    registry = registry if registry is not None else build_registry()
    health = health if health is not None else StackHealth()
    peek = peek if peek is not None else KafkaPeek()
    report = report if report is not None else ModelReport()
    batch_report = batch_report if batch_report is not None else BatchScoreReport()
    v2_report = v2_report if v2_report is not None else V2Report()
    shap_report = shap_report if shap_report is not None else ShapReport()
    profile_store = profile_store if profile_store is not None else ProfileStore()

    app = FastAPI(title="fraudpipe demo console")
    templates = Jinja2Templates(directory=str(_HERE / "templates"))
    app.mount("/static", StaticFiles(directory=str(_HERE / "static")), name="static")

    def job_or_404(job_id: str) -> ManagedJob:
        try:
            return registry.get(job_id)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"unknown job '{job_id}'")

    def render_card(
        request: Request, job: ManagedJob, error: str | None = None
    ) -> HTMLResponse:
        return templates.TemplateResponse(
            request, "fragments/job_card.html",
            {"job": job, "today": date.today().isoformat(), "error": error},
        )

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(
            request, "index.html",
            {"panels": panels_of(registry), "builtin_uis": BUILTIN_UIS,
             "today": date.today().isoformat()},
        )

    @app.post("/jobs/{job_id}/start", response_class=HTMLResponse)
    async def start_job(request: Request, job_id: str) -> HTMLResponse:
        job = job_or_404(job_id)
        form = await request.form()
        params = {key: str(value) for key, value in form.items()}
        try:
            registry.start(job_id, params)
        except JobBusyError as exc:
            # render the conflict in the card — htmx ignores 4xx bodies, and a
            # silently dead button is the worst possible on-stage behavior
            return render_card(request, job, error=str(exc))
        return render_card(request, job)

    @app.post("/jobs/{job_id}/stop", response_class=HTMLResponse)
    def stop_job(request: Request, job_id: str) -> HTMLResponse:
        job = job_or_404(job_id)
        job.stop()
        return render_card(request, job)

    @app.get("/jobs/{job_id}/card", response_class=HTMLResponse)
    def job_card(request: Request, job_id: str) -> HTMLResponse:
        return render_card(request, job_or_404(job_id))

    @app.get("/fragments/health", response_class=HTMLResponse)
    def health_fragment(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(
            request, "fragments/health.html",
            {"services": health.services(), "builtin_uis": BUILTIN_UIS},
        )

    @app.get("/fragments/topic/{topic}", response_class=HTMLResponse)
    def topic_fragment(request: Request, topic: str, limit: int = 8) -> HTMLResponse:
        try:
            messages = peek.tail(topic, limit=limit)
        except Exception:
            messages = []
        return templates.TemplateResponse(
            request, "fragments/topic.html", {"topic": topic, "messages": messages}
        )

    @app.get("/fragments/report", response_class=HTMLResponse)
    def report_fragment(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(
            request, "fragments/report.html", {"report": report.load()}
        )

    @app.get("/fragments/batch-report", response_class=HTMLResponse)
    def batch_report_fragment(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(
            request, "fragments/batch_report.html", {"report": batch_report.load()}
        )

    @app.get("/profile/{cc_num_hash}")
    def profile_endpoint(cc_num_hash: str) -> dict[str, object]:
        """The mock customer-profile service (PRD v2 FR-19)."""
        profile = profile_store.get(cc_num_hash)
        if profile is None:
            raise HTTPException(status_code=404,
                                detail=f"no profile for '{cc_num_hash}'")
        return profile

    @app.get("/fragments/profile", response_class=HTMLResponse)
    def profile_fragment(request: Request, hash: str = "") -> HTMLResponse:
        profile = profile_store.get(hash) if hash else None
        samples = profile_store.sample(3) if not hash else []
        return templates.TemplateResponse(
            request, "fragments/profile.html",
            {"hash": hash, "profile": profile, "samples": samples},
        )

    @app.get("/fragments/shap", response_class=HTMLResponse)
    def shap_fragment(request: Request) -> HTMLResponse:
        report = shap_report.load()
        max_abs = 1.0
        if report:
            values = [f["mean_abs_shap"]
                      for key in ("v1", "v2") if report.get(key)
                      for f in report[key]]
            max_abs = max(values) if values else 1.0
        return templates.TemplateResponse(
            request, "fragments/shap.html", {"report": report, "max_abs": max_abs}
        )

    @app.get("/fragments/v2-report", response_class=HTMLResponse)
    def v2_report_fragment(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(
            request, "fragments/v2_report.html", {"report": v2_report.load()}
        )

    return app


def main() -> None:
    import uvicorn

    uvicorn.run(create_app(), host="127.0.0.1", port=8500)


if __name__ == "__main__":
    main()
