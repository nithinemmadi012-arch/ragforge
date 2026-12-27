"""Background job execution (thread pool) + an observer that persists progress."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import timedelta

from app.core.logging import get_logger, request_id_var
from app.domain.models import JobStatus
from app.infra.eval_repositories import EvalRunRepository
from app.infra.repositories import DocumentRepository, JobRepository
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


class StaleWorkSweeper:
    """Fails jobs, documents and evaluation runs whose worker died (restart,
    out-of-memory kill), so nothing spins forever. Runs at startup and then
    every ``interval_s``; only work idle for ``stale_after`` is touched, which
    keeps it safe while an old instance finishes its jobs during a deploy."""

    REASON = "Interrupted: the server restarted while this ran"

    def __init__(
        self,
        jobs: JobRepository,
        documents: DocumentRepository,
        eval_runs: EvalRunRepository,
        stale_after: timedelta,
        interval_s: float = 120.0,
    ) -> None:
        self.jobs = jobs
        self.documents = documents
        self.eval_runs = eval_runs
        self.stale_after = stale_after
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def sweep(self) -> dict[str, int]:
        counts = {
            "jobs": self.jobs.fail_unfinished(self.REASON, older_than=self.stale_after),
            "eval_runs": self.eval_runs.fail_unfinished(self.REASON, older_than=self.stale_after),
        }
        # after the jobs: a document is orphaned once its job is no longer live
        counts["documents"] = self.documents.fail_orphaned(
            self.REASON, older_than=timedelta(minutes=1)
        )
        if any(counts.values()):
            log.warning("Marked interrupted work as failed: %s", counts)
        return counts

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            try:
                self.sweep()
            except Exception:
                log.warning("Stale-work sweep failed", exc_info=True)

    def start(self) -> None:
        try:
            self.sweep()
        except Exception:
            log.warning("Startup sweep failed", exc_info=True)
        self._thread = threading.Thread(target=self._loop, name="sweeper", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
