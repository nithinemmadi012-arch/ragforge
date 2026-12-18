"""Milvus adapter (MilvusClient API, pymilvus >= 2.4).

Uses the quick-setup schema: string primary key + float vector + a dynamic
JSON field that holds the chunk payload. Strong consistency so that a search
right after an insert sees the new chunks.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from app.components.base import VectorStore
from app.components.registry import registry
from app.components.vectorstores._payload import from_payload, to_payload
from app.core.exceptions import ExternalServiceError, InvalidInputError
from app.domain.models import Chunk, ScoredChunk

_FIELDS = ["chunk_id", "document_id", "text", "chunk_index", "page", "metadata_json"]
_QUERY_PAGE = 1000
_QUERY_WINDOW = 16_384  # Milvus caps offset + limit for plain queries


class MilvusParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    uri: str | None = Field(
        None, description="Override RAGFORGE_MILVUS_URI (e.g. ./milvus.db for Milvus Lite)"
    )
    batch_size: int = Field(256, ge=1, le=4096)


@registry.register(
    "milvus",
    label="Milvus",
    description="Distributed, GPU-capable vector DB (LF AI). Standalone via docker or Zilliz Cloud.",
    requires=("pymilvus",),
    tags=("hnsw", "self-hosted", "cloud"),
)
class MilvusVectorStore(VectorStore):
    Params = MilvusParams
    params: MilvusParams

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._client_obj: Any = None
        self._lock = threading.Lock()

    @property
    def _client(self) -> Any:
        if self._client_obj is None:
            with self._lock:
                if self._client_obj is None:
                    from pymilvus import MilvusClient

                    token = self.settings.secret("milvus_token") or ""
                    self._client_obj = MilvusClient(
                        uri=self.params.uri or self.settings.milvus_uri, token=token
                    )
        return self._client_obj

    def _call(self, what: str, fn: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            raise ExternalServiceError(f"Milvus {what} failed: {exc}") from exc

    def create_index(self, index: str, dimension: int) -> None:
        if self.index_exists(index):
            return
        self._call(
            "create_collection",
            self._client.create_collection,
            collection_name=index,
            dimension=dimension,
            metric_type="COSINE",
            id_type="string",
            max_length=64,
            auto_id=False,
            enable_dynamic_field=True,
            consistency_level="Strong",
        )

    def drop_index(self, index: str) -> None:
        if self.index_exists(index):
            self._call("drop_collection", self._client.drop_collection, index)

    def index_exists(self, index: str) -> bool:
        return bool(self._call("has_collection", self._client.has_collection, index))

    def upsert(self, index: str, chunks: Sequence[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != len(vectors):
            raise InvalidInputError("chunks and vectors must have the same length")
        size = self.params.batch_size
        for start in range(0, len(chunks), size):
            rows = [
                {"id": c.id, "vector": v.tolist(), **to_payload(c)}
                for c, v in zip(
                    chunks[start : start + size], vectors[start : start + size], strict=True
                )
            ]
            self._call("upsert", self._client.upsert, collection_name=index, data=rows)

    def delete_document(self, index: str, document_id: str) -> None:
        safe = document_id.replace("\\", "\\\\").replace('"', '\\"')
        self._call(
            "delete", self._client.delete, collection_name=index, filter=f'document_id == "{safe}"'
        )

    def search(self, index: str, vector: np.ndarray, k: int) -> list[ScoredChunk]:
        hits = self._call(
            "search",
            self._client.search,
            collection_name=index,
            data=[vector.tolist()],
            limit=k,
            output_fields=_FIELDS,
            search_params={"metric_type": "COSINE"},
        )
        # COSINE metric: "distance" is the similarity, higher = better
        return [
            ScoredChunk(chunk=from_payload(h["entity"]), score=float(h["distance"]))
            for h in hits[0]
        ]

    def iter_chunks(self, index: str) -> Iterator[Chunk]:
        offset = 0
        while offset < _QUERY_WINDOW:
            limit = min(_QUERY_PAGE, _QUERY_WINDOW - offset)
            rows = self._call(
                "query",
                self._client.query,
                collection_name=index,
                filter='id != ""',
                output_fields=_FIELDS,
                offset=offset,
                limit=limit,
            )
            for row in rows:
                yield from_payload(row)
            if len(rows) < limit:
                return
            offset += limit

    def count(self, index: str) -> int:
        rows = self._call(
            "count",
            self._client.query,
            collection_name=index,
            filter="",
            output_fields=["count(*)"],
        )
        return int(rows[0]["count(*)"])
