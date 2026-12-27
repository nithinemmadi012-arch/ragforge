"""Composition root: the one place where concrete classes are wired together
(Dependency Injection). Tests build a Container with their own Settings."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from app.components.registry import ComponentRegistry, registry
from app.core.config import Settings
from app.core.logging import get_logger
from app.infra.archive import build_archive
from app.infra.db import Database
from app.infra.eval_repositories import EvalDatasetRepository, EvalRunRepository
from app.infra.repositories import (
    CollectionRepository,
    DocumentRepository,
    JobRepository,
    QueryLogRepository,
)
from app.infra.storage import UploadStorage
from app.services.collections import CollectionService
from app.services.evaluation import EvaluationService
from app.services.idp import IdpService
from app.services.ingestion import IngestionService
from app.services.jobs import JobRunner, StaleWorkSweeper
from app.services.parsing import ParsingService
from app.services.query import QueryService

log = get_logger(__name__)


@dataclass
class Container:
    settings: Settings
    registry: ComponentRegistry
    db: Database
    collections_repo: CollectionRepository
    documents_repo: DocumentRepository
    jobs_repo: JobRepository
    query_logs: QueryLogRepository
    eval_datasets: EvalDatasetRepository
    eval_runs: EvalRunRepository
    storage: UploadStorage
    runner: JobRunner
    #: Evaluations get their own worker so a long run never blocks uploads
    eval_runner: JobRunner
    sweeper: StaleWorkSweeper
    collections: CollectionService
    ingestion: IngestionService
    query: QueryService
    parsing: ParsingService
    evaluation: EvaluationService
    idp: IdpService

    @classmethod
    def build(
        cls, settings: Settings, component_registry: ComponentRegistry | None = None
    ) -> Container:
        settings.ensure_dirs()
        reg = component_registry or registry
        reg.discover()
        db = Database(settings.resolved_database_url)
        db.create_all()
        collections_repo = CollectionRepository(db)
        documents_repo = DocumentRepository(db)
        jobs_repo = JobRepository(db)
        query_logs = QueryLogRepository(db)
        eval_datasets = EvalDatasetRepository(db)
        eval_runs = EvalRunRepository(db)
        storage = UploadStorage(
            settings.upload_dir, settings.max_upload_bytes, archive=build_archive(settings)
        )
        runner = JobRunner(settings.ingest_workers)
        eval_runner = JobRunner(1)

        sweeper = StaleWorkSweeper(
            jobs_repo,
            documents_repo,
            eval_runs,
            stale_after=timedelta(minutes=settings.stale_job_minutes),
        )
        sweeper.start()

        return cls(
            settings=settings,
            registry=reg,
            db=db,
            collections_repo=collections_repo,
            documents_repo=documents_repo,
            jobs_repo=jobs_repo,
            query_logs=query_logs,
            eval_datasets=eval_datasets,
            eval_runs=eval_runs,
            storage=storage,
            runner=runner,
            eval_runner=eval_runner,
            sweeper=sweeper,
            collections=CollectionService(collections_repo, reg, storage, settings),
            ingestion=IngestionService(
                collections_repo, documents_repo, jobs_repo, storage, runner, reg, settings
            ),
            query=QueryService(collections_repo, query_logs, reg, settings),
            parsing=ParsingService(reg, storage, settings),
            evaluation=EvaluationService(
                eval_datasets, eval_runs, collections_repo, reg, settings, eval_runner
            ),
            idp=IdpService(reg, storage, settings),
        )

    def close(self) -> None:
        self.runner.shutdown(wait=False)
        self.eval_runner.shutdown(wait=False)
        self.sweeper.stop()
        self.db.dispose()
