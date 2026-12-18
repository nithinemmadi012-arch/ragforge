"""Evaluation entities: QA datasets, benchmark requests and their results.

Ground truth is chunk-independent on purpose. Each case carries *evidence*:
short text spans the right passage must contain. A retrieved chunk is relevant
if it contains a span. Because collections with different parsers or chunkers
produce different chunks, chunk ids could never be compared across them, but
evidence spans can.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

from app.domain.models import ComponentChoice, JobStatus, new_id, utcnow

# --------------------------------------------------------------------------- datasets


class EvalCase(BaseModel):
    id: str = Field(default_factory=new_id)
    question: str = Field(min_length=1, max_length=2000)
    reference_answer: str | None = Field(default=None, max_length=4000)
    #: Text spans a relevant passage must contain. Defaults to the reference answer.
    evidence: list[str] = Field(default_factory=list)
    #: Free-form provenance, e.g. {"source": "generated", "document_id": ...}
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("question")
    @classmethod
    def _strip_question(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question must not be blank")
        return value

    @model_validator(mode="after")
    def _default_evidence(self) -> EvalCase:
        self.evidence = [e.strip() for e in self.evidence if e and e.strip()]
        if not self.evidence and self.reference_answer and self.reference_answer.strip():
            self.evidence = [self.reference_answer.strip()]
        if not self.evidence:
            raise ValueError("each case needs evidence text or a reference_answer to judge against")
        return self


class EvalDataset(BaseModel):
    id: str = Field(default_factory=new_id)
    name: str = Field(min_length=1, max_length=120)
    description: str = ""
    cases: list[EvalCase] = Field(min_length=1, max_length=500)
    created_at: datetime = Field(default_factory=utcnow)


class EvalDatasetSummary(BaseModel):
    id: str
    name: str
    description: str
    case_count: int
    created_at: datetime


# --------------------------------------------------------------------------- runs


class EvalConfig(BaseModel):
    """One query-time configuration to benchmark (applied to every collection)."""

    label: str = Field(default="", max_length=80)
    retriever: ComponentChoice = Field(default_factory=lambda: ComponentChoice(name="dense"))
    reranker: ComponentChoice = Field(default_factory=lambda: ComponentChoice(name="none"))
    top_k: int = Field(default=20, ge=1, le=200)
    top_n: int = Field(default=5, ge=1, le=50)

    @model_validator(mode="after")
    def _default_label(self) -> EvalConfig:
        if not self.label.strip():
            self.label = f"{self.retriever.name} + {self.reranker.name}"
        return self


class EvalRunRequest(BaseModel):
    dataset_id: str
    collection_ids: list[str] = Field(min_length=1, max_length=10)
    configs: list[EvalConfig] = Field(min_length=1, max_length=10)
    k_values: list[int] = Field(default_factory=lambda: [1, 3, 5, 10], min_length=1, max_length=6)
    #: When set, answers are generated and scored against each reference answer.
    llm: ComponentChoice | None = None
    #: Fraction of an evidence span's tokens a chunk must contain to count as a match.
    match_threshold: float = Field(default=0.8, gt=0, le=1)

    @field_validator("k_values")
    @classmethod
    def _sorted_unique_k(cls, values: list[int]) -> list[int]:
        if any(k < 1 or k > 200 for k in values):
            raise ValueError("k values must be between 1 and 200")
        return sorted(set(values))

    @field_validator("collection_ids")
    @classmethod
    def _unique_collections(cls, values: list[str]) -> list[str]:
        return list(dict.fromkeys(values))


class CaseResult(BaseModel):
    case_id: str
    question: str
    #: 1-based ranks (in the final ranking) of the chunks judged relevant
    relevant_ranks: list[int] = Field(default_factory=list)
    #: How many evidence spans the top-k results cover, per k
    evidence_found: dict[str, int] = Field(default_factory=dict)
    metrics: dict[str, float] = Field(default_factory=dict)
    timings_ms: dict[str, float] = Field(default_factory=dict)
    answer: str | None = None
    top_chunk: str | None = None
    error: str | None = None


class CellResult(BaseModel):
    """Aggregated results for one (collection, config) pair of the grid."""

    collection_id: str
    collection_name: str
    #: parser/chunker/embedder/vector_store names: what makes collections differ
    pipeline: dict[str, str]
    config: EvalConfig
    metrics: dict[str, float] = Field(default_factory=dict)
    #: per stage: {"mean": .., "p50": .., "p95": ..}
    latency_ms: dict[str, dict[str, float]] = Field(default_factory=dict)
    cases: list[CaseResult] = Field(default_factory=list)
    errors: int = 0
    error: str | None = None  # the whole cell failed (e.g. component unavailable)


class EvalRun(BaseModel):
    id: str = Field(default_factory=new_id)
    dataset_id: str
    dataset_name: str
    request: EvalRunRequest
    status: JobStatus = JobStatus.QUEUED
    progress: float = 0.0
    message: str = ""
    error: str | None = None
    results: list[CellResult] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)

    @property
    def finished(self) -> bool:
        return self.status in (JobStatus.SUCCEEDED, JobStatus.FAILED)


class EvalRunSummary(BaseModel):
    """List view: no per-case details."""

    id: str
    dataset_id: str
    dataset_name: str
    status: JobStatus
    progress: float
    message: str
    error: str | None
    cells: int
    created_at: datetime
    updated_at: datetime
