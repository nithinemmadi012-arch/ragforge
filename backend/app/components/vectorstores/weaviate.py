"""Weaviate adapter (weaviate-client v4, gRPC).

Vectors are supplied by us (no Weaviate vectorizer module), and collection
names are capitalised because Weaviate class names must start upper-case.
"""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Iterator, Sequence
from typing import Any
from urllib.parse import urlparse

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from app.components.base import VectorStore
from app.components.registry import registry
from app.components.vectorstores._payload import from_payload, point_id, to_payload
from app.core.exceptions import ExternalServiceError, InvalidInputError
from app.domain.models import Chunk, ScoredChunk


class WeaviateParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    grpc_port: int = Field(50051, ge=1, le=65535)
    batch_size: int = Field(200, ge=1, le=5000)


@registry.register(
    "weaviate",
    label="Weaviate",
    description="Open-source vector DB with HNSW and GraphQL/gRPC APIs. Local docker or Weaviate Cloud.",
    requires=("weaviate",),
    tags=("hnsw", "self-hosted", "cloud"),
)
class WeaviateVectorStore(VectorStore):
    Params = WeaviateParams
    params: WeaviateParams

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._client_obj: Any = None
        self._lock = threading.Lock()

    @staticmethod
    def _name(index: str) -> str:
        return index[:1].upper() + index[1:]

    @property
    def _client(self) -> Any:
        if self._client_obj is None:
            with self._lock:
                if self._client_obj is None:
                    self._client_obj = self._connect()
        return self._client_obj

    def _connect(self) -> Any:
        import weaviate
        from weaviate.classes.init import Auth

        url = self.settings.weaviate_url
        key = self.settings.secret("weaviate_api_key")
        try:
            if "weaviate.cloud" in url or "weaviate.network" in url:
                return weaviate.connect_to_weaviate_cloud(
                    cluster_url=url, auth_credentials=Auth.api_key(key or "")
                )
            parsed = urlparse(url)
            return weaviate.connect_to_local(
                host=parsed.hostname or "localhost",
                port=parsed.port or 8080,
                grpc_port=self.params.grpc_port,
                auth_credentials=Auth.api_key(key) if key else None,
            )
        except Exception as exc:
            raise ExternalServiceError(f"Cannot connect to Weaviate at {url}: {exc}") from exc

    def _call(self, what: str, fn: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except (InvalidInputError, ExternalServiceError):
            raise
        except Exception as exc:
            raise ExternalServiceError(f"Weaviate {what} failed: {exc}") from exc

    def _collection(self, index: str) -> Any:
        return self._client.collections.get(self._name(index))

    # ------------------------------------------------------------------ interface
    def create_index(self, index: str, dimension: int) -> None:
        from weaviate.classes.config import Configure, DataType, Property, VectorDistances

        if self.index_exists(index):
            return
        props = [
            Property(name="chunk_id", data_type=DataType.TEXT),
            Property(name="document_id", data_type=DataType.TEXT),
            Property(name="text", data_type=DataType.TEXT),
            Property(name="chunk_index", data_type=DataType.INT),
            Property(name="page", data_type=DataType.INT),
            Property(name="metadata_json", data_type=DataType.TEXT),
        ]
        self._call(
            "create collection",
            self._client.collections.create,
            name=self._name(index),
            properties=props,
            vectorizer_config=Configure.Vectorizer.none(),
            vector_index_config=Configure.VectorIndex.hnsw(distance_metric=VectorDistances.COSINE),
        )

    def drop_index(self, index: str) -> None:
        if self.index_exists(index):
            self._call("delete collection", self._client.collections.delete, self._name(index))

    def index_exists(self, index: str) -> bool:
        return bool(self._call("exists", self._client.collections.exists, self._name(index)))

    def upsert(self, index: str, chunks: Sequence[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != len(vectors):
            raise InvalidInputError("chunks and vectors must have the same length")
        collection = self._collection(index)
        # Batch import overwrites objects with an existing uuid, i.e. an upsert
        with collection.batch.fixed_size(batch_size=self.params.batch_size) as batch:
            for chunk, vec in zip(chunks, vectors, strict=True):
                batch.add_object(
                    properties=to_payload(chunk), uuid=point_id(chunk.id), vector=vec.tolist()
                )
        failed = collection.batch.failed_objects
        if failed:
            raise ExternalServiceError(
                f"Weaviate rejected {len(failed)} object(s): {failed[0].message}"
            )

    def delete_document(self, index: str, document_id: str) -> None:
        from weaviate.classes.query import Filter

        self._call(
            "delete_many",
            self._collection(index).data.delete_many,
            where=Filter.by_property("document_id").equal(document_id),
        )

    def search(self, index: str, vector: np.ndarray, k: int) -> list[ScoredChunk]:
        from weaviate.classes.query import MetadataQuery

        result = self._call(
            "near_vector",
            self._collection(index).query.near_vector,
            near_vector=vector.tolist(),
            limit=k,
            return_metadata=MetadataQuery(distance=True),
        )
        # cosine distance = 1 - cosine similarity
        return [
            ScoredChunk(chunk=from_payload(o.properties), score=1.0 - float(o.metadata.distance))
            for o in result.objects
        ]

    def iter_chunks(self, index: str) -> Iterator[Chunk]:
        for obj in self._collection(index).iterator():
            yield from_payload(obj.properties)

    def count(self, index: str) -> int:
        result = self._call(
            "aggregate", self._collection(index).aggregate.over_all, total_count=True
        )
        return int(result.total_count or 0)

    def __del__(self) -> None:
        client = getattr(self, "_client_obj", None)
        if client is not None:
            with contextlib.suppress(Exception):
                client.close()
