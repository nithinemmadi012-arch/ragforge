"""Chunk <-> flat payload conversion shared by the vector DB adapters.

Most vector databases store scalar metadata only (no nested objects) and some
need integer fields to be non-null, so chunks are flattened the same way for
every backend.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

from app.domain.models import Chunk

NO_PAGE = -1


def point_id(chunk_id: str) -> str:
    """Our chunk ids are uuid4 hex; several DBs require the canonical UUID form."""
    return str(uuid.UUID(hex=chunk_id))


def to_payload(chunk: Chunk) -> dict[str, Any]:
    return {
        "chunk_id": chunk.id,
        "document_id": chunk.document_id,
        "text": chunk.text,
        "chunk_index": chunk.index,
        "page": chunk.page if chunk.page is not None else NO_PAGE,
        "metadata_json": json.dumps(chunk.metadata, ensure_ascii=False, default=str),
    }


def from_payload(payload: dict[str, Any]) -> Chunk:
    page = payload.get("page", NO_PAGE)
    return Chunk(
        id=payload["chunk_id"],
        document_id=payload["document_id"],
        text=payload["text"],
        index=int(payload.get("chunk_index", 0)),
        page=None if page in (None, NO_PAGE) else int(page),
        metadata=json.loads(payload.get("metadata_json") or "{}"),
    )
