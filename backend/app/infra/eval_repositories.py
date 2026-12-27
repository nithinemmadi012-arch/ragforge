"""Repositories for evaluation datasets and benchmark runs."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

from sqlalchemy import delete, select, update

from app.core.exceptions import ConflictError, NotFoundError
from app.domain.evaluation import (
    CellResult,
    EvalDataset,
    EvalDatasetSummary,
    EvalRun,
    EvalRunRequest,
    EvalRunSummary,
)
from app.domain.models import JobStatus, utcnow
from app.infra.db import Database, EvalDatasetRow, EvalRunRow


class EvalDatasetRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    def add(self, dataset: EvalDataset) -> EvalDataset:
        with self.db.session.begin() as s:
            if s.scalar(select(EvalDatasetRow.id).where(EvalDatasetRow.name == dataset.name)):
                raise ConflictError(f"A dataset named '{dataset.name}' already exists")
            s.add(
                EvalDatasetRow(
                    id=dataset.id,
                    name=dataset.name,
                    description=dataset.description,
                    cases=[c.model_dump(mode="json") for c in dataset.cases],
                    created_at=dataset.created_at,
                )
            )
        return dataset

    def get(self, dataset_id: str) -> EvalDataset:
        with self.db.session() as s:
            row = s.get(EvalDatasetRow, dataset_id)
            if row is None:
                raise NotFoundError(f"Dataset '{dataset_id}' not found")
            return EvalDataset(
                id=row.id,
                name=row.name,
                description=row.description,
                cases=row.cases,
                created_at=row.created_at,
            )

    def list(self) -> list[EvalDatasetSummary]:
        with self.db.session() as s:
            rows = s.scalars(select(EvalDatasetRow).order_by(EvalDatasetRow.created_at.desc()))
            return [
                EvalDatasetSummary(
                    id=r.id,
                    name=r.name,
                    description=r.description,
                    case_count=len(r.cases),
                    created_at=r.created_at,
                )
                for r in rows
            ]

    def delete(self, dataset_id: str) -> None:
        with self.db.session.begin() as s:
            result = s.execute(delete(EvalDatasetRow).where(EvalDatasetRow.id == dataset_id))
            if result.rowcount == 0:  # type: ignore[attr-defined]
                raise NotFoundError(f"Dataset '{dataset_id}' not found")


class EvalRunRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    @staticmethod
    def _to_domain(row: EvalRunRow) -> EvalRun:
        return EvalRun(
            id=row.id,
            dataset_id=row.dataset_id,
            dataset_name=row.dataset_name,
            request=EvalRunRequest.model_validate(row.request),
            status=JobStatus(row.status),
            progress=row.progress,
            message=row.message,
            error=row.error,
            results=[CellResult.model_validate(r) for r in row.results],
            created_at=row.created_at,
            updated_at=row.updated_at,
        )

    def add(self, run: EvalRun) -> EvalRun:
        with self.db.session.begin() as s:
            s.add(
                EvalRunRow(
                    id=run.id,
                    dataset_id=run.dataset_id,
                    dataset_name=run.dataset_name,
                    request=run.request.model_dump(mode="json"),
                    status=run.status.value,
                    progress=run.progress,
                    message=run.message,
                    results=[],
                    created_at=run.created_at,
                    updated_at=run.updated_at,
                )
            )
        return run

    def get(self, run_id: str) -> EvalRun:
        with self.db.session() as s:
            row = s.get(EvalRunRow, run_id)
            if row is None:
                raise NotFoundError(f"Evaluation run '{run_id}' not found")
            return self._to_domain(row)

    def list(self, limit: int = 50) -> list[EvalRunSummary]:
        with self.db.session() as s:
            rows = s.scalars(select(EvalRunRow).order_by(EvalRunRow.created_at.desc()).limit(limit))
            return [
                EvalRunSummary(
                    id=r.id,
                    dataset_id=r.dataset_id,
                    dataset_name=r.dataset_name,
                    status=JobStatus(r.status),
                    progress=r.progress,
                    message=r.message,
                    error=r.error,
                    cells=len(r.results),
                    created_at=r.created_at,
                    updated_at=r.updated_at,
                )
                for r in rows
            ]

    def update(self, run_id: str, **fields: Any) -> None:
        if "status" in fields:
            fields["status"] = JobStatus(fields["status"]).value
        if "results" in fields:
            fields["results"] = [
                r.model_dump(mode="json") if isinstance(r, CellResult) else r
                for r in fields["results"]
            ]
        fields["updated_at"] = utcnow()
        with self.db.session.begin() as s:
            s.execute(update(EvalRunRow).where(EvalRunRow.id == run_id).values(**fields))

    def delete(self, run_id: str) -> None:
        with self.db.session.begin() as s:
            result = s.execute(delete(EvalRunRow).where(EvalRunRow.id == run_id))
            if result.rowcount == 0:  # type: ignore[attr-defined]
                raise NotFoundError(f"Evaluation run '{run_id}' not found")

    def fail_unfinished(self, reason: str, *, older_than: timedelta) -> int:
        """Fail runs with no progress for ``older_than`` (see JobRepository)."""
        with self.db.session.begin() as s:
            result = s.execute(
                update(EvalRunRow)
                .where(
                    EvalRunRow.status.in_([JobStatus.QUEUED.value, JobStatus.RUNNING.value]),
                    EvalRunRow.updated_at < utcnow() - older_than,
                )
                .values(status=JobStatus.FAILED.value, error=reason, updated_at=utcnow())
            )
            return int(result.rowcount or 0)  # type: ignore[attr-defined]
