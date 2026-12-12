"""One running kernel job id at a time for a given task."""

from __future__ import annotations


class DuplicateExecution(RuntimeError):
    """This job id is already inside the kernel."""


class Scheduler:
    def __init__(self) -> None:
        self._running: set[str] = set()

    def begin(self, job_id: str) -> None:
        if not job_id:
            raise DuplicateExecution("job id is required")
        if job_id in self._running:
            raise DuplicateExecution(f"job {job_id} is already running")
        self._running.add(job_id)

    def end(self, job_id: str) -> None:
        self._running.discard(job_id)

    def running(self) -> tuple[str, ...]:
        return tuple(sorted(self._running))
