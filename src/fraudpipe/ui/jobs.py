"""Job engine for the demo UI.

The UI never re-implements pipeline logic: every button launches the same
CLI command a human would type, as a tracked subprocess. ManagedJob owns the
process lifecycle and a bounded log buffer; JobRegistry is the catalog the
web layer renders.
"""
from __future__ import annotations

import shlex
import subprocess
import threading
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Deque, Dict, List, Mapping, Optional


class JobKind(Enum):
    ONESHOT = "oneshot"    # runs to completion (train, backfill, batch score)
    SERVICE = "service"    # runs until stopped (streaming jobs)


class JobStatus(Enum):
    IDLE = "idle"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    STOPPED = "stopped"


class JobBusyError(RuntimeError):
    """Raised when starting a job that is already running."""


CommandBuilder = Callable[[Mapping[str, str]], List[str]]


@dataclass(frozen=True)
class JobSpec:
    """Declarative description of one launchable action."""

    id: str
    title: str
    description: str
    kind: JobKind
    build: CommandBuilder
    params: List[str] = field(default_factory=list)  # form fields the UI offers
    panel: str = "General"                           # UI section this card lives in
    # services need out-of-band teardown (e.g. pkill the in-container Spark
    # driver — terminating the compose exec client alone leaves it running)
    stop_build: Optional[CommandBuilder] = None
    # jobs sharing a group are mutually exclusive (e.g. both stream modes
    # share Spark checkpoints — running them together corrupts the offsets)
    exclusive_group: Optional[str] = None


class ManagedJob:
    """One spec, at most one live process, with captured output."""

    LOG_LIMIT = 500

    def __init__(self, spec: JobSpec) -> None:
        self._spec = spec
        self._process: Optional[subprocess.Popen[str]] = None
        self._log: Deque[str] = deque(maxlen=self.LOG_LIMIT)
        self._status = JobStatus.IDLE
        self._command_line = ""
        self._stopped_by_user = False
        self._lock = threading.Lock()

    @property
    def spec(self) -> JobSpec:
        return self._spec

    @property
    def status(self) -> JobStatus:
        with self._lock:
            self._reap_locked()
            return self._status

    @property
    def exit_code(self) -> Optional[int]:
        return self._process.poll() if self._process else None

    @property
    def command_line(self) -> str:
        return self._command_line

    def start(self, params: Mapping[str, str]) -> None:
        with self._lock:
            self._reap_locked()
            if self._status is JobStatus.RUNNING:
                raise JobBusyError(f"job '{self._spec.id}' is already running")
            command = self._spec.build(params)
            self._command_line = shlex.join(command)
            self._log.clear()
            self._log.append(f"$ {self._command_line}")
            self._stopped_by_user = False
            self._process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            self._status = JobStatus.RUNNING
            threading.Thread(target=self._pump_output, daemon=True).start()

    def stop(self) -> None:
        with self._lock:
            if self._process is None or self._process.poll() is not None:
                return
            self._stopped_by_user = True
            if self._spec.stop_build is not None:
                stop_cmd = self._spec.stop_build({})
                self._log.append(f"$ {shlex.join(stop_cmd)}")
                subprocess.run(stop_cmd, capture_output=True, check=False)
            self._process.terminate()

    def log_tail(self, n: int = 50) -> List[str]:
        with self._lock:
            return list(self._log)[-n:]

    def _pump_output(self) -> None:
        process = self._process
        assert process is not None and process.stdout is not None
        for line in process.stdout:
            with self._lock:
                self._log.append(line.rstrip("\n"))
        process.wait()
        with self._lock:
            self._reap_locked()

    def _reap_locked(self) -> None:
        """Fold the process exit state into status (caller holds the lock)."""
        if self._status is not JobStatus.RUNNING or self._process is None:
            return
        code = self._process.poll()
        if code is None:
            return
        if self._stopped_by_user:
            self._status = JobStatus.STOPPED
        elif code == 0:
            self._status = JobStatus.SUCCEEDED
        else:
            self._status = JobStatus.FAILED


class JobRegistry:
    """Ordered catalog of ManagedJobs, keyed by spec id."""

    def __init__(self) -> None:
        self._jobs: Dict[str, ManagedJob] = {}

    def register(self, spec: JobSpec) -> None:
        if spec.id in self._jobs:
            raise ValueError(f"duplicate job id '{spec.id}'")
        self._jobs[spec.id] = ManagedJob(spec)

    def get(self, job_id: str) -> ManagedJob:
        return self._jobs[job_id]

    def all(self) -> List[ManagedJob]:
        return list(self._jobs.values())

    def start(self, job_id: str, params: Mapping[str, str]) -> ManagedJob:
        """Start a job, enforcing exclusive groups across the registry."""
        job = self.get(job_id)
        group = job.spec.exclusive_group
        if group is not None:
            for other in self._jobs.values():
                if (
                    other.spec.id != job_id
                    and other.spec.exclusive_group == group
                    and other.status is JobStatus.RUNNING
                ):
                    raise JobBusyError(
                        f"'{other.spec.title}' is running and conflicts with "
                        f"'{job.spec.title}' — stop it first (they share "
                        f"streaming checkpoints)"
                    )
        job.start(params)
        return job
