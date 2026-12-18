"""Pinecone adapter (serverless).

Design choices driven by Pinecone's model:
* One physical index per vector dimension (``ragforge-384``, ...) and one
  *namespace* per collection, so many collections fit in the free tier's
  index limit.
* Serverless indexes cannot delete by metadata filter, so vector ids are
  ``{document_id}#{chunk_id}`` and a document is deleted by listing its id prefix.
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
from app.core.exceptions import ExternalServiceError, InvalidInputError, NotFoundError
from app.domain.models import Chunk, ScoredChunk


class PineconeParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    index_prefix: str = Field("ragforge", pattern=r"^[a-z0-9-]{1,30}$")
    cloud: str = "aws"
    region: str = "us-east-1"
    batch_size: int = Field(100, ge=1, le=1000)


@registry.register(
    "pinecone",
    label="Pinecone (serverless)",
    description="Fully managed serverless vector DB. One namespace per collection.",
    requires=("pinecone",),
    secrets=("pinecone_api_key",),
    demo_safe=True,
    tags=("managed", "cloud"),
)
class PineconeVectorStore(VectorStore):
    Params = PineconeParams
    params: PineconeParams

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._pc: Any = None
        self._lock = threading.Lock()
        self._namespace_dims: dict[str, int] = {}  # collection -> dimension (index locator cache)

    @property
    def _client(self) -> Any:
        if self._pc is None:
            with self._lock:
                if self._pc is None:
                    from pinecone import Pinecone

                    self._pc = Pinecone(api_key=self.settings.secret("pinecone_api_key"))
        return self._pc

    def _index_name(self, dimension: int) -> str:
        return f"{self.params.index_prefix}-{dimension}"

    def _call(self, what: str, fn: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except (InvalidInputError, NotFoundError):
            raise
        except Exception as exc:
            raise ExternalServiceError(f"Pinecone {what} failed: {exc}") from exc

    def _ragforge_indexes(self) -> list[str]:
        names = self._call("list_indexes", self._client.list_indexes).names()
        return [n for n in names if n.startswith(f"{self.params.index_prefix}-")]

    def _locate(self, namespace: str) -> Any | None:
        """Find the physical index holding a namespace (cached)."""
        if namespace not in self._namespace_dims:
            for name in self._ragforge_indexes():
                stats = self._call(
                    "describe_index_stats", self._client.Index(name).describe_index_stats
                )
                if namespace in (stats.namespaces or {}):
                    self._namespace_dims[namespace] = int(name.rsplit("-", 1)[1])
                    break
            else:
                return None
        return self._client.Index(self._index_name(self._namespace_dims[namespace]))

    def _require(self, namespace: str) -> Any:
        index = self._locate(namespace)
        if index is None:
            raise NotFoundError(f"Pinecone namespace '{namespace}' not found")
        return index

    # ------------------------------------------------------------------ interface
    def create_index(self, index: str, dimension: int) -> None:
        from pinecone import ServerlessSpec

        name = self._index_name(dimension)
        if name not in self._ragforge_indexes():
            self._call(
                "create_index",
                self._client.create_index,
                name=name,
                dimension=dimension,
                metric="cosine",
                spec=ServerlessSpec(cloud=self.params.cloud, region=self.params.region),
            )
        self._namespace_dims[index] = dimension  # namespaces appear on first upsert

    def drop_index(self, index: str) -> None:
        target = self._locate(index)
        if target is not None:
            self._call("delete namespace", target.delete, delete_all=True, namespace=index)
        self._namespace_dims.pop(index, None)

    def index_exists(self, index: str) -> bool:
        return index in self._namespace_dims or self._locate(index) is not None

    def upsert(self, index: str, chunks: Sequence[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != len(vectors):
            raise InvalidInputError("chunks and vectors must have the same length")
        if not len(chunks):
            return
        dimension = vectors.shape[1]
        self._namespace_dims.setdefault(index, dimension)
        target = self._client.Index(self._index_name(self._namespace_dims[index]))
        size = self.params.batch_size
        for start in range(0, len(chunks), size):
            batch = [
                {"id": f"{c.document_id}#{c.id}", "values": v.tolist(), "metadata": to_payload(c)}
                for c, v in zip(
                    chunks[start : start + size], vectors[start : start + size], strict=True
                )
            ]
            self._call("upsert", target.upsert, vectors=batch, namespace=index)

    def delete_document(self, index: str, document_id: str) -> None:
        target = self._locate(index)
        if target is None:
            return
        for ids in target.list(prefix=f"{document_id}#", namespace=index):
            if ids:
                self._call("delete", target.delete, ids=list(ids), namespace=index)

    def search(self, index: str, vector: np.ndarray, k: int) -> list[ScoredChunk]:
        target = self._locate(index)
        if target is None:
            return []
        result = self._call(
            "query",
            target.query,
            vector=vector.tolist(),
            top_k=k,
            include_metadata=True,
            namespace=index,
        )
        return [
            ScoredChunk(chunk=from_payload(m.metadata), score=float(m.score))
            for m in result.matches
        ]

    def iter_chunks(self, index: str) -> Iterator[Chunk]:
        target = self._locate(index)
        if target is None:
            return
        for ids in target.list(namespace=index):
            if not ids:
                continue
            fetched = self._call("fetch", target.fetch, ids=list(ids), namespace=index)
            for vec in fetched.vectors.values():
                yield from_payload(vec.metadata)

    def count(self, index: str) -> int:
        target = self._locate(index)
        if target is None:
            return 0
        stats = self._call("describe_index_stats", target.describe_index_stats)
        ns = (stats.namespaces or {}).get(index)
        return int(ns.vector_count) if ns else 0
