"""Background job execution (thread pool) + an observer that persists progress."""

from __future__ import annotations

import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor

from app.core.logging import get_logger, request_id_var
from app.domain.models import JobStatus
from app.infra.repositories import JobRepository
from app.pipeline.events import EventType, PipelineEvent

log = get_logger(__name__)


class JobRunner:
    """Runs jobs on a bounded thread pool. Each job's log lines carry its id."""

    def __init__(self, max_workers: int) -> None:
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="ingest")

    def submit(self, job_id: str, fn: Callable[[], None]) -> Future[None]:
        def wrapped() -> None:
            token = request_id_var.set(f"job:{job_id[:8]}")
            try:
                fn()
            except Exception:
                log.exception("Job %s crashed", job_id)
            finally:
                request_id_var.reset(token)

        return self._pool.submit(wrapped)

    def shutdown(self, wait: bool = False) -> None:
        self._pool.shutdown(wait=wait, cancel_futures=True)


class JobProgressObserver:
    """Writes pipeline events to the jobs table, throttled so a fast stream of
    progress events does not hammer the database."""

    def __init__(
        self,
        jobs: JobRepository,
        job_id: str,
        min_interval_s: float = 0.3,
        *,
        mark_succeeded: bool = True,
    ) -> None:
        self.jobs = jobs
        self.job_id = job_id
        self.min_interval_s = min_interval_s
        #: False when the caller still has work after the pipeline (it then sets SUCCEEDED)
        self.mark_succeeded = mark_succeeded
        self._last_write = 0.0

    def __call__(self, event: PipelineEvent) -> None:
        now = time.monotonic()
        if event.type == EventType.STAGE_PROGRESS and now - self._last_write < self.min_interval_s:
            return
        self._last_write = now
        fields: dict = {"progress": round(event.progress, 4)}
        if event.stage:
            fields["stage"] = event.stage
        if event.message:
            fields["message"] = event.message
        if event.type == EventType.PIPELINE_STARTED:
            fields["status"] = JobStatus.RUNNING
        elif event.type == EventType.PIPELINE_COMPLETED:
            fields.update(
                stage="done",
                message="Completed" if self.mark_succeeded else "Finishing",
                timings_ms=event.data.get("timings_ms", {}),
            )
            if self.mark_succeeded:
                fields["status"] = JobStatus.SUCCEEDED
        elif event.type == EventType.PIPELINE_FAILED:
            fields.update(status=JobStatus.FAILED, error=event.message)
            fields.pop("progress")
        self.jobs.update(self.job_id, **fields)
