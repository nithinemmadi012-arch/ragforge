"""Repository pattern: persistence behind small, domain-typed interfaces.

Services only see pydantic domain models; SQLAlchemy rows never leak out.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Any

from sqlalchemy import delete, func, select, update

from app.core.exceptions import ConflictError, NotFoundError
from app.domain.models import (
    Answer,
    Collection,
    CollectionConfig,
    DocumentRecord,
    DocumentStatus,
    Job,
    JobStatus,
    new_id,
    utcnow,
)
from app.infra.db import CollectionRow, Database, DocumentRow, JobRow, QueryLogRow


class CollectionRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    @staticmethod
    def _to_domain(row: CollectionRow) -> Collection:
        return Collection(
            id=row.id,
            name=row.name,
            description=row.description,
            config=CollectionConfig.model_validate(row.config),
            dimension=row.dimension,
            document_count=row.document_count,
            chunk_count=row.chunk_count,
            created_at=row.created_at,
        )

    def add(self, collection: Collection) -> Collection:
        with self.db.session.begin() as s:
            if s.scalar(select(CollectionRow.id).where(CollectionRow.name == collection.name)):
                raise ConflictError(f"A collection named '{collection.name}' already exists")
            s.add(
                CollectionRow(
                    id=collection.id,
                    name=collection.name,
                    description=collection.description,
                    config=collection.config.model_dump(mode="json"),
                    dimension=collection.dimension,
                    created_at=collection.created_at,
                )
            )
        return collection

    def get(self, collection_id: str) -> Collection:
        with self.db.session() as s:
            row = s.get(CollectionRow, collection_id)
            if row is None:
                raise NotFoundError(f"Collection '{collection_id}' not found")
            return self._to_domain(row)

    def list(self) -> list[Collection]:
        with self.db.session() as s:
            rows = s.scalars(select(CollectionRow).order_by(CollectionRow.created_at.desc()))
            return [self._to_domain(r) for r in rows]

    def delete(self, collection_id: str) -> None:
        with self.db.session.begin() as s:
            result = s.execute(delete(CollectionRow).where(CollectionRow.id == collection_id))
            if result.rowcount == 0:  # type: ignore[attr-defined]
                raise NotFoundError(f"Collection '{collection_id}' not found")

    def refresh_counts(self, collection_id: str) -> None:
        """Recompute document/chunk totals from the documents table."""
        with self.db.session.begin() as s:
            docs, chunks = s.execute(
                select(
                    func.count(DocumentRow.id), func.coalesce(func.sum(DocumentRow.chunk_count), 0)
                ).where(
                    DocumentRow.collection_id == collection_id,
                    DocumentRow.status == DocumentStatus.READY.value,
                )
            ).one()
            s.execute(
                update(CollectionRow)
                .where(CollectionRow.id == collection_id)
                .values(document_count=docs, chunk_count=chunks)
            )


class DocumentRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    @staticmethod
    def _to_domain(row: DocumentRow) -> DocumentRecord:
        return DocumentRecord.model_validate(row, from_attributes=True)

    def add(self, doc: DocumentRecord) -> DocumentRecord:
        with self.db.session.begin() as s:
            s.add(DocumentRow(**doc.model_dump(mode="python")))
        return doc

    def get(self, document_id: str) -> DocumentRecord:
        with self.db.session() as s:
            row = s.get(DocumentRow, document_id)
            if row is None:
                raise NotFoundError(f"Document '{document_id}' not found")
            return self._to_domain(row)

    def list_for_collection(self, collection_id: str) -> list[DocumentRecord]:
        with self.db.session() as s:
            rows = s.scalars(
                select(DocumentRow)
                .where(DocumentRow.collection_id == collection_id)
                .order_by(DocumentRow.created_at.desc())
            )
            return [self._to_domain(r) for r in rows]

    def update(self, document_id: str, **fields: Any) -> None:
        if "status" in fields:
            fields["status"] = DocumentStatus(fields["status"]).value
        with self.db.session.begin() as s:
            s.execute(update(DocumentRow).where(DocumentRow.id == document_id).values(**fields))

    def delete(self, document_id: str) -> None:
        with self.db.session.begin() as s:
            s.execute(delete(DocumentRow).where(DocumentRow.id == document_id))

    def exists(self, document_id: str) -> bool:
        with self.db.session() as s:
            return s.get(DocumentRow, document_id) is not None

    def fail_orphaned(self, reason: str, *, older_than: timedelta) -> int:
        """Fail documents stuck pending/processing with no live job behind them
        (their worker died). Recent rows are skipped: upload adds the document
        a moment before its job."""
        unfinished = [DocumentStatus.PENDING.value, DocumentStatus.PROCESSING.value]
        active = [JobStatus.QUEUED.value, JobStatus.RUNNING.value]
        live_job = (
            select(JobRow.id)
            .where(JobRow.document_id == DocumentRow.id, JobRow.status.in_(active))
            .exists()
        )
        with self.db.session.begin() as s:
            result = s.execute(
                update(DocumentRow)
                .where(
                    DocumentRow.status.in_(unfinished),
                    DocumentRow.created_at < utcnow() - older_than,
                    ~live_job,
                )
                .values(status=DocumentStatus.FAILED.value, error=reason)
                .execution_options(synchronize_session=False)
            )
            return int(result.rowcount or 0)  # type: ignore[attr-defined]


class JobRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    @staticmethod
    def _to_domain(row: JobRow) -> Job:
        return Job.model_validate(row, from_attributes=True)

    def add(self, job: Job) -> Job:
        with self.db.session.begin() as s:
            s.add(JobRow(**job.model_dump(mode="python")))
        return job

    def get(self, job_id: str) -> Job:
        with self.db.session() as s:
            row = s.get(JobRow, job_id)
            if row is None:
                raise NotFoundError(f"Job '{job_id}' not found")
            return self._to_domain(row)

    def update(self, job_id: str, **fields: Any) -> None:
        if "status" in fields:
            fields["status"] = JobStatus(fields["status"]).value
        fields["updated_at"] = utcnow()
        with self.db.session.begin() as s:
            s.execute(update(JobRow).where(JobRow.id == job_id).values(**fields))

    def fail_unfinished(self, reason: str, *, older_than: timedelta) -> int:
        """Fail queued/running jobs with no progress for ``older_than``: their
        process died. Not every unfinished job: during a zero-downtime deploy
        the old instance is still working on its jobs when the new one starts."""
        with self.db.session.begin() as s:
            result = s.execute(
                update(JobRow)
                .where(
                    JobRow.status.in_([JobStatus.QUEUED.value, JobStatus.RUNNING.value]),
                    JobRow.updated_at < utcnow() - older_than,
                )
                .values(status=JobStatus.FAILED.value, error=reason, updated_at=utcnow())
            )
            return int(result.rowcount or 0)  # type: ignore[attr-defined]


class QueryLogRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    def add(
        self,
        collection_id: str,
        answer: Answer | None,
        *,
        question: str,
        options: dict[str, Any],
        error: str | None = None,
    ) -> str:
        log_id = new_id()
        with self.db.session.begin() as s:
            s.add(
                QueryLogRow(
                    id=log_id,
                    collection_id=collection_id,
                    question=question,
                    answer=answer.answer if answer else None,
                    options=options,
                    timings_ms=answer.timings_ms if answer else {},
                    context_chunk_ids=[c.chunk.id for c in answer.contexts] if answer else [],
                    error=error,
                )
            )
        return log_id

    def recent(self, collection_id: str, limit: int = 50) -> list[dict[str, Any]]:
        with self.db.session() as s:
            rows = s.scalars(
                select(QueryLogRow)
                .where(QueryLogRow.collection_id == collection_id)
                .order_by(QueryLogRow.created_at.desc())
                .limit(limit)
            )
            return [
                {
                    "id": r.id,
                    "question": r.question,
                    "answer": r.answer,
                    "options": r.options,
                    "timings_ms": r.timings_ms,
                    "error": r.error,
                    "created_at": r.created_at,
                }
                for r in rows
            ]
