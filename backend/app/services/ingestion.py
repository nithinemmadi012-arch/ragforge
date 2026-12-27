"""Document upload + asynchronous ingestion."""

from __future__ import annotations

import functools
from dataclasses import dataclass
from pathlib import Path

from app.components.registry import ComponentRegistry
from app.core.config import Settings
from app.core.exceptions import RAGForgeError
from app.core.logging import get_logger
from app.domain.models import DocumentRecord, DocumentStatus, Job, JobStatus, new_id
from app.infra.repositories import CollectionRepository, DocumentRepository, JobRepository
from app.infra.storage import UploadStorage
from app.pipeline.builder import PipelineBuilder
from app.pipeline.events import EventBus, logging_observer
from app.pipeline.ingestion import IngestionContext
from app.services.jobs import JobProgressObserver, JobRunner

log = get_logger(__name__)


@dataclass(frozen=True)
class UploadedFile:
    filename: str
    data: bytes


class IngestionService:
    def __init__(
        self,
        collections: CollectionRepository,
        documents: DocumentRepository,
        jobs: JobRepository,
        storage: UploadStorage,
        runner: JobRunner,
        registry: ComponentRegistry,
        settings: Settings,
    ) -> None:
        self.collections = collections
        self.documents = documents
        self.jobs = jobs
        self.storage = storage
        self.runner = runner
        self.registry = registry
        self.settings = settings

    def upload(self, collection_id: str, files: list[UploadedFile]) -> list[Job]:
        """Validate + store every file first (all-or-nothing), then queue one job per file."""
        self.collections.get(collection_id)  # 404 early
        staged: list[DocumentRecord] = []
        try:
            for f in files:
                doc_id = new_id()
                path, kind = self.storage.save(
                    f.data, f.filename, folder=collection_id, file_id=doc_id, keep=True
                )
                staged.append(
                    DocumentRecord(
                        id=doc_id,
                        collection_id=collection_id,
                        filename=Path(f.filename).name,
                        stored_path=str(path),
                        content_type=kind.content_type,
                        size_bytes=len(f.data),
                    )
                )
        except RAGForgeError:
            for doc in staged:
                self.storage.delete_file(Path(doc.stored_path), folder=collection_id)
            raise

        jobs = []
        for doc in staged:
            self.documents.add(doc)
            job = self.jobs.add(
                Job(collection_id=collection_id, document_id=doc.id, message="Queued")
            )
            self.runner.submit(job.id, functools.partial(self._run, job, doc))
            jobs.append(job)
            log.info(
                "Queued ingestion job %s for %r (%d bytes)", job.id, doc.filename, doc.size_bytes
            )
        return jobs

    def _run(self, job: Job, doc: DocumentRecord) -> None:
        collection = self.collections.get(job.collection_id)
        self.documents.update(doc.id, status=DocumentStatus.PROCESSING)
        bus = EventBus()
        bus.subscribe(JobProgressObserver(self.jobs, job.id))
        bus.subscribe(logging_observer(f"[ingest {doc.filename}]"))
        try:
            pipeline = (
                PipelineBuilder(self.registry, self.settings)
                .for_collection(collection)
                .with_events(bus)
                .build_ingestion()
            )
            ctx = pipeline.run(
                IngestionContext(
                    document_id=doc.id,
                    file_path=Path(doc.stored_path),
                    filename=doc.filename,
                    index=collection.index_name,
                )
            )
        except Exception as exc:
            message = (
                exc.message if isinstance(exc, RAGForgeError) else f"{type(exc).__name__}: {exc}"
            )
            if not isinstance(exc, RAGForgeError):
                log.exception("Unexpected ingestion failure for %s", doc.filename)
            self.documents.update(doc.id, status=DocumentStatus.FAILED, error=message)
            # The pipeline normally reports failure itself; this covers build errors
            self.jobs.update(job.id, status=JobStatus.FAILED, error=message)
            return
        assert ctx.parsed is not None
        self.documents.update(
            doc.id,
            status=DocumentStatus.READY,
            page_count=ctx.parsed.page_count,
            chunk_count=len(ctx.chunks),
        )
        self.collections.refresh_counts(collection.id)

    def delete_document(self, collection_id: str, document_id: str) -> None:
        collection = self.collections.get(collection_id)
        doc = self.documents.get(document_id)
        vs = collection.config.vector_store
        store = self.registry.vector_store(vs.name, vs.params, settings=self.settings)
        store.delete_document(collection.index_name, document_id)
        self.storage.delete_file(Path(doc.stored_path), folder=collection_id)
        self.documents.delete(document_id)
        self.collections.refresh_counts(collection_id)
