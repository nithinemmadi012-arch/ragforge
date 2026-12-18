"""Core domain entities shared by every component.

All parsers return a :class:`ParsedDocument`, all chunkers produce :class:`Chunk`,
all retrievers/rerankers return :class:`ScoredChunk`. A single vocabulary is what
lets any component be swapped for any other (Liskov substitution).
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field, computed_field


def new_id() -> str:
    return uuid4().hex


def utcnow() -> datetime:
    return datetime.now(UTC)


# --------------------------------------------------------------------------- parsing


class BlockType(StrEnum):
    TEXT = "text"
    TITLE = "title"
    TABLE = "table"
    LIST = "list"
    FIGURE = "figure"


class Block(BaseModel):
    """A positioned piece of content on a page (paragraph, OCR line, table...)."""

    text: str
    type: BlockType = BlockType.TEXT
    bbox: tuple[float, float, float, float] | None = None  # x0, y0, x1, y1 in page units
    confidence: float | None = None


class Page(BaseModel):
    number: int  # 1-based
    text: str
    blocks: list[Block] = Field(default_factory=list)
    width: float | None = None
    height: float | None = None
    ocr: bool = False  # True if the text came from OCR


class ParsedDocument(BaseModel):
    source: str  # original filename
    parser: str
    pages: list[Page]
    tables: list[str] = Field(default_factory=list)  # tables rendered as markdown
    metadata: dict[str, Any] = Field(default_factory=dict)
    elapsed_ms: float = 0.0

    @computed_field  # type: ignore[prop-decorator]
    @property
    def text(self) -> str:
        return "\n\n".join(p.text for p in self.pages if p.text.strip())

    @property
    def page_count(self) -> int:
        return len(self.pages)


# --------------------------------------------------------------------------- chunks


class Chunk(BaseModel):
    id: str = Field(default_factory=new_id)
    document_id: str
    text: str
    index: int  # position of the chunk inside its document
    page: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ScoredChunk(BaseModel):
    chunk: Chunk
    score: float
    #: score/rank history, e.g. {"dense": 0.81, "dense_rank": 3, "rerank": 7.2}
    scores: dict[str, float] = Field(default_factory=dict)


# --------------------------------------------------------------------------- collections


class ComponentChoice(BaseModel):
    """A component picked by the user: registry name + parameter overrides."""

    name: str
    params: dict[str, Any] = Field(default_factory=dict)


class CollectionConfig(BaseModel):
    """Ingestion-time choices. Fixed for the life of a collection, because the
    vector dimension and the index layout depend on them."""

    parser: ComponentChoice
    chunker: ComponentChoice
    embedder: ComponentChoice
    vector_store: ComponentChoice


class Collection(BaseModel):
    id: str = Field(default_factory=new_id)
    name: str
    description: str = ""
    config: CollectionConfig
    dimension: int
    document_count: int = 0
    chunk_count: int = 0
    created_at: datetime = Field(default_factory=utcnow)

    @property
    def index_name(self) -> str:
        """Name used inside the vector database (safe for every backend)."""
        return f"rf_{self.id}"


class DocumentStatus(StrEnum):
    PENDING = "pending"
    PROCESSING = "processing"
    READY = "ready"
    FAILED = "failed"


class DocumentRecord(BaseModel):
    id: str = Field(default_factory=new_id)
    collection_id: str
    filename: str
    stored_path: str
    content_type: str
    size_bytes: int
    status: DocumentStatus = DocumentStatus.PENDING
    page_count: int = 0
    chunk_count: int = 0
    error: str | None = None
    created_at: datetime = Field(default_factory=utcnow)


# --------------------------------------------------------------------------- jobs


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class Job(BaseModel):
    id: str = Field(default_factory=new_id)
    kind: str = "ingest"
    collection_id: str
    document_id: str | None = None
    status: JobStatus = JobStatus.QUEUED
    stage: str | None = None
    progress: float = 0.0  # 0..1
    message: str = ""
    timings_ms: dict[str, float] = Field(default_factory=dict)
    error: str | None = None
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)

    @property
    def finished(self) -> bool:
        return self.status in (JobStatus.SUCCEEDED, JobStatus.FAILED)


# --------------------------------------------------------------------------- querying


class ChatMessage(BaseModel):
    role: str  # "system" | "user" | "assistant"
    content: str


class QueryOptions(BaseModel):
    """Query-time choices, which may differ on every request."""

    retriever: ComponentChoice = Field(default_factory=lambda: ComponentChoice(name="dense"))
    reranker: ComponentChoice = Field(default_factory=lambda: ComponentChoice(name="none"))
    llm: ComponentChoice | None = Field(
        default_factory=lambda: ComponentChoice(name="ollama", params={"model": "llama3.2:3b"})
    )
    top_k: int = Field(default=20, ge=1, le=200)  # candidates from the retriever
    top_n: int = Field(default=5, ge=1, le=50)  # chunks kept after reranking (sent to the LLM)


class Answer(BaseModel):
    question: str
    answer: str | None  # None when no LLM was requested (retrieval-only)
    contexts: list[ScoredChunk]  # what the LLM saw (post-rerank)
    retrieved: list[ScoredChunk]  # raw retriever output (pre-rerank)
    timings_ms: dict[str, float]
    options: QueryOptions
