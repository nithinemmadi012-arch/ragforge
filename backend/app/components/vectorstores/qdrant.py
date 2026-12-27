"""Qdrant adapter (HNSW, payload filtering).

``location=":memory:"`` runs Qdrant's embedded local mode inside the process.
The contract tests use it, so this adapter is tested in CI without Docker.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from app.components.base import VectorStore
from app.components.registry import registry
from app.components.vectorstores._payload import from_payload, point_id, to_payload
from app.core.config import DeployProfile, Settings
from app.core.exceptions import ExternalServiceError, InvalidInputError
from app.core.logging import get_logger
from app.domain.models import Chunk, ScoredChunk

log = get_logger(__name__)


class QdrantParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    location: str | None = Field(
        None, description="':memory:' for embedded mode; empty = RAGFORGE_QDRANT_URL"
    )
    batch_size: int = Field(256, ge=1, le=4096)
    hnsw_ef: int | None = Field(None, ge=4, le=4096, description="Search-time HNSW ef")


def _needs_server_on_cloud(settings: Settings) -> str | None:
    """A cloud host has no Qdrant next to it: require Qdrant Cloud to be configured."""
    local = "localhost" in settings.qdrant_url or "127.0.0.1" in settings.qdrant_url
    if settings.deploy_profile == DeployProfile.CLOUD and local:
        return "Missing configuration: RAGFORGE_QDRANT_URL (e.g. a Qdrant Cloud cluster)"
    return None


@registry.register(
    "qdrant",
    label="Qdrant",
    description="Rust vector DB with HNSW + payload filters. Local (docker) or Qdrant Cloud.",
    requires=("qdrant_client",),
    demo_safe=True,
    tags=("hnsw", "self-hosted", "cloud"),
    check=_needs_server_on_cloud,
)
class QdrantVectorStore(VectorStore):
    Params = QdrantParams
    params: QdrantParams

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._client_obj: Any = None
        self._lock = threading.Lock()

    @property
    def _client(self) -> Any:
        if self._client_obj is None:
            with self._lock:
                if self._client_obj is None:
                    from qdrant_client import QdrantClient

                    if self.params.location:
                        self._client_obj = QdrantClient(location=self.params.location)
                    else:
                        self._client_obj = QdrantClient(
                            url=self.settings.qdrant_url,
                            api_key=self.settings.secret("qdrant_api_key"),
                            timeout=30,
                        )
        return self._client_obj

    def _call(self, what: str, fn: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except (InvalidInputError, ExternalServiceError):
            raise
        except Exception as exc:
            raise ExternalServiceError(f"Qdrant {what} failed: {exc}") from exc

    # ------------------------------------------------------------------ interface
    def create_index(self, index: str, dimension: int) -> None:
        from qdrant_client import models

        if self.index_exists(index):
            return
        self._call(
            "create_collection",
            self._client.create_collection,
            collection_name=index,
            vectors_config=models.VectorParams(size=dimension, distance=models.Distance.COSINE),
        )
        if not self.params.location:  # payload indexes are a no-op in embedded mode
            self._call(
                "create_payload_index",
                self._client.create_payload_index,
                collection_name=index,
                field_name="document_id",
                field_schema=models.PayloadSchemaType.KEYWORD,
            )

    def drop_index(self, index: str) -> None:
        if self.index_exists(index):
            self._call("delete_collection", self._client.delete_collection, index)

    def index_exists(self, index: str) -> bool:
        return bool(self._call("collection_exists", self._client.collection_exists, index))

    def upsert(self, index: str, chunks: Sequence[Chunk], vectors: np.ndarray) -> None:
        from qdrant_client import models

        if len(chunks) != len(vectors):
            raise InvalidInputError("chunks and vectors must have the same length")
        size = self.params.batch_size
        for start in range(0, len(chunks), size):
            points = [
                models.PointStruct(id=point_id(c.id), vector=v.tolist(), payload=to_payload(c))
                for c, v in zip(
                    chunks[start : start + size], vectors[start : start + size], strict=True
                )
            ]
            self._call(
                "upsert", self._client.upsert, collection_name=index, points=points, wait=True
            )

    def delete_document(self, index: str, document_id: str) -> None:
        from qdrant_client import models

        selector = models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id", match=models.MatchValue(value=document_id)
                    )
                ]
            )
        )
        self._call(
            "delete",
            self._client.delete,
            collection_name=index,
            points_selector=selector,
            wait=True,
        )

    def search(self, index: str, vector: np.ndarray, k: int) -> list[ScoredChunk]:
        from qdrant_client import models

        search_params = (
            models.SearchParams(hnsw_ef=self.params.hnsw_ef) if self.params.hnsw_ef else None
        )
        result = self._call(
            "query_points",
            self._client.query_points,
            collection_name=index,
            query=vector.tolist(),
            limit=k,
            with_payload=True,
            search_params=search_params,
        )
        return [
            ScoredChunk(chunk=from_payload(p.payload), score=float(p.score)) for p in result.points
        ]

    def iter_chunks(self, index: str) -> Iterator[Chunk]:
        offset = None
        while True:
            points, offset = self._call(
                "scroll",
                self._client.scroll,
                collection_name=index,
                limit=self.params.batch_size,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for p in points:
                yield from_payload(p.payload)
            if offset is None:
                break

    def count(self, index: str) -> int:
        return int(self._call("count", self._client.count, collection_name=index, exact=True).count)
