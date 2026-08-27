import time
from pathlib import Path

import pytest

from fraudpipe.ui.jobs import (
    JobBusyError,
    JobKind,
    JobRegistry,
    JobSpec,
    JobStatus,
    ManagedJob,
)


def wait_for(job: ManagedJob, status: JobStatus, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if job.status is status:
            return
        time.sleep(0.05)
    raise AssertionError(f"job never reached {status}, stuck at {job.status}")


def echo_spec(job_id: str = "echo") -> JobSpec:
    return JobSpec(
        id=job_id,
        title="Echo",
        description="prints a greeting",
        kind=JobKind.ONESHOT,
        build=lambda params: ["echo", f"hello {params.get('name', 'world')}"],
    )


class TestManagedJobLifecycle:
    def test_oneshot_succeeds_and_captures_output(self) -> None:
        job = ManagedJob(echo_spec())
        assert job.status is JobStatus.IDLE

        job.start({"name": "professor"})
        wait_for(job, JobStatus.SUCCEEDED)

        assert job.exit_code == 0
        assert any("hello professor" in line for line in job.log_tail(10))

    def test_failing_command_reports_failed(self) -> None:
        spec = JobSpec(
            id="boom", title="Boom", description="fails",
            kind=JobKind.ONESHOT,
            build=lambda params: ["sh", "-c", "echo doomed; exit 3"],
        )
        job = ManagedJob(spec)
        job.start({})
        wait_for(job, JobStatus.FAILED)

        assert job.exit_code == 3
        assert any("doomed" in line for line in job.log_tail(10))

    def test_service_runs_until_stopped(self) -> None:
        spec = JobSpec(
            id="svc", title="Service", description="runs forever",
            kind=JobKind.SERVICE,
            build=lambda params: ["sh", "-c", "echo up; sleep 30"],
        )
        job = ManagedJob(spec)
        job.start({})
        wait_for(job, JobStatus.RUNNING)

        job.stop()
        wait_for(job, JobStatus.STOPPED)

    def test_starting_a_running_job_raises_busy(self) -> None:
        spec = JobSpec(
            id="slow", title="Slow", description="",
            kind=JobKind.ONESHOT,
            build=lambda params: ["sleep", "5"],
        )
        job = ManagedJob(spec)
        job.start({})
        wait_for(job, JobStatus.RUNNING)

        with pytest.raises(JobBusyError):
            job.start({})
        job.stop()

    def test_displays_the_exact_command_it_ran(self) -> None:
        job = ManagedJob(echo_spec())
        job.start({"name": "audience"})
        wait_for(job, JobStatus.SUCCEEDED)

        assert job.command_line == "echo 'hello audience'"

    def test_restart_after_completion_is_allowed(self) -> None:
        job = ManagedJob(echo_spec())
        job.start({})
        wait_for(job, JobStatus.SUCCEEDED)

        job.start({"name": "again"})
        wait_for(job, JobStatus.SUCCEEDED)
        assert any("hello again" in line for line in job.log_tail(10))


class TestJobRegistry:
    def test_registers_and_retrieves_jobs_in_order(self) -> None:
        registry = JobRegistry()
        registry.register(echo_spec("a"))
        registry.register(echo_spec("b"))

        assert [j.spec.id for j in registry.all()] == ["a", "b"]
        assert registry.get("b").spec.title == "Echo"

    def test_unknown_id_raises_key_error(self) -> None:
        with pytest.raises(KeyError):
            JobRegistry().get("nope")

    def test_duplicate_registration_rejected(self) -> None:
        registry = JobRegistry()
        registry.register(echo_spec("a"))
        with pytest.raises(ValueError):
            registry.register(echo_spec("a"))


class TestServiceStopCommand:
    def test_stop_runs_the_spec_stop_command(self, tmp_path: Path) -> None:
        marker = tmp_path / "stopped.marker"
        spec = JobSpec(
            id="stream", title="Stream", description="",
            kind=JobKind.SERVICE,
            build=lambda params: ["sleep", "30"],
            stop_build=lambda params: ["touch", str(marker)],
        )
        job = ManagedJob(spec)
        job.start({})
        wait_for(job, JobStatus.RUNNING)

        job.stop()
        wait_for(job, JobStatus.STOPPED)
        assert marker.exists()


class TestExclusiveGroups:
    def _speed_layer_pair(self) -> JobRegistry:
        registry = JobRegistry()
        for job_id in ("stream", "stream-score"):
            registry.register(JobSpec(
                id=job_id, title=job_id, description="",
                kind=JobKind.SERVICE,
                build=lambda params: ["sleep", "20"],
                exclusive_group="speed-layer",
            ))
        return registry

    def test_second_group_member_cannot_start_while_first_runs(self) -> None:
        registry = self._speed_layer_pair()
        registry.start("stream", {})
        wait_for(registry.get("stream"), JobStatus.RUNNING)

        with pytest.raises(JobBusyError, match="stream"):
            registry.start("stream-score", {})
        registry.get("stream").stop()

    def test_group_member_can_start_after_other_stops(self) -> None:
        registry = self._speed_layer_pair()
        registry.start("stream", {})
        wait_for(registry.get("stream"), JobStatus.RUNNING)
        registry.get("stream").stop()
        wait_for(registry.get("stream"), JobStatus.STOPPED)

        registry.start("stream-score", {})
        wait_for(registry.get("stream-score"), JobStatus.RUNNING)
        registry.get("stream-score").stop()

    def test_ungrouped_jobs_are_unaffected(self) -> None:
        registry = self._speed_layer_pair()
        registry.register(JobSpec(
            id="train", title="Train", description="",
            kind=JobKind.ONESHOT, build=lambda params: ["echo", "ok"],
        ))
        registry.start("stream", {})
        wait_for(registry.get("stream"), JobStatus.RUNNING)

        registry.start("train", {})  # different concern — must not raise
        registry.get("stream").stop()
