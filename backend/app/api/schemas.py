"""Request/response models of the HTTP API (kept separate from domain models)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from app.domain.models import CollectionConfig, ComponentChoice, QueryOptions


class CreateCollectionRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    description: str = Field("", max_length=2000)
    config: CollectionConfig = Field(
        default_factory=lambda: CollectionConfig(
            parser=ComponentChoice(name="pymupdf"),
            chunker=ComponentChoice(name="recursive"),
            embedder=ComponentChoice(name="bge-small-en-v1.5"),
            vector_store=ComponentChoice(name="in-memory"),
        )
    )


class QueryRequest(QueryOptions):
    question: str = Field(..., min_length=1, max_length=4000)


class HealthResponse(BaseModel):
    status: str
    app: str
    version: str
    profile: str
    components: dict[str, int]


class ErrorResponse(BaseModel):
    error: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)
    request_id: str | None = None


class QueryLogEntry(BaseModel):
    id: str
    question: str
    answer: str | None
    options: dict[str, Any]
    timings_ms: dict[str, Any]
    error: str | None
    created_at: datetime
