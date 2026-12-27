"""Numpy-backed vector store with optional on-disk persistence.

Brute-force exact search: one matrix-vector product, O(n*d), then top-k
selection (O(n + k log k)). That is fast enough for tens of thousands of chunks
and needs zero infrastructure, so it is the default for local dev, tests and
the hosted demo. Production-scale backends (Qdrant, Milvus...) implement the
same interface.
"""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from app.algorithms.topk import top_k_indices
from app.components.base import VectorStore
from app.components.registry import registry
from app.core.config import DeployProfile, Settings
from app.core.exceptions import InvalidInputError, NotFoundError
from app.core.logging import get_logger
from app.domain.models import Chunk, ScoredChunk

log = get_logger(__name__)
_SAFE_NAME = re.compile(r"^[A-Za-z0-9_\-]+$")


@dataclass
class _Index:
    dimension: int
    chunks: list[Chunk] = field(default_factory=list)
    positions: dict[str, int] = field(default_factory=dict)  # chunk id -> row
    matrix: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float32))

    def __post_init__(self) -> None:
        if self.matrix.size == 0:
            self.matrix = np.zeros((0, self.dimension), dtype=np.float32)


class InMemoryParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    persist: bool = Field(True, description="Save indexes under data_dir/vectors")


def _not_on_ephemeral_host(settings: Settings) -> str | None:
    if settings.deploy_profile == DeployProfile.CLOUD:
        return "Not on the hosted demo: the free server's disk is wiped on restart. Use pgvector"
    return None


@registry.register(
    "in-memory",
    label="In-memory (numpy)",
    description="Exact cosine search in numpy, persisted to disk. Zero setup.",
    demo_safe=True,
    tags=("local", "exact"),
    check=_not_on_ephemeral_host,
)
class InMemoryVectorStore(VectorStore):
    Params = InMemoryParams
    params: InMemoryParams

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._indexes: dict[str, _Index] = {}
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ persistence
    @property
    def _dir(self) -> Path:
        return Path(self.settings.vector_dir) / "in_memory"

    def _paths(self, index: str) -> tuple[Path, Path]:
        return self._dir / f"{index}.npy", self._dir / f"{index}.jsonl"

    def _save(self, index: str) -> None:
        if not self.params.persist:
            return
        idx = self._indexes[index]
        self._dir.mkdir(parents=True, exist_ok=True)
        matrix_path, chunks_path = self._paths(index)
        np.save(matrix_path, idx.matrix)
        with chunks_path.open("w", encoding="utf-8") as fh:
            fh.write(json.dumps({"dimension": idx.dimension}) + "\n")
            for chunk in idx.chunks:
                fh.write(chunk.model_dump_json() + "\n")

    def _load(self, index: str) -> _Index | None:
        matrix_path, chunks_path = self._paths(index)
        if not (self.params.persist and matrix_path.exists() and chunks_path.exists()):
            return None
        with chunks_path.open(encoding="utf-8") as fh:
            header = json.loads(fh.readline())
            chunks = [Chunk.model_validate_json(line) for line in fh if line.strip()]
        idx = _Index(
            dimension=header["dimension"],
            chunks=chunks,
            positions={c.id: i for i, c in enumerate(chunks)},
            matrix=np.load(matrix_path).astype(np.float32),
        )
        log.debug("Loaded in-memory index %s (%d vectors)", index, len(chunks))
        return idx

    def _get(self, index: str) -> _Index:
        with self._lock:
            if index not in self._indexes:
                loaded = self._load(index)
                if loaded is None:
                    raise NotFoundError(f"Vector index '{index}' does not exist")
                self._indexes[index] = loaded
            return self._indexes[index]

    # ------------------------------------------------------------------ interface
    def create_index(self, index: str, dimension: int) -> None:
        if not _SAFE_NAME.match(index):
            raise InvalidInputError(f"Invalid index name: {index!r}")
        with self._lock:
            if self.index_exists(index):
                return
            self._indexes[index] = _Index(dimension=dimension)
            self._save(index)

    def drop_index(self, index: str) -> None:
        with self._lock:
            self._indexes.pop(index, None)
            for path in self._paths(index):
                path.unlink(missing_ok=True)

    def index_exists(self, index: str) -> bool:
        with self._lock:
            return index in self._indexes or self._load(index) is not None

    def upsert(self, index: str, chunks: Sequence[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != len(vectors):
            raise InvalidInputError("chunks and vectors must have the same length")
        with self._lock:
            idx = self._get(index)
            if len(chunks) and vectors.shape[1] != idx.dimension:
                raise InvalidInputError(
                    f"Vector dimension {vectors.shape[1]} != index dimension {idx.dimension}"
                )
            new_rows: list[tuple[Chunk, np.ndarray]] = []
            for chunk, vec in zip(chunks, vectors, strict=True):
                if chunk.id in idx.positions:  # update in place
                    row = idx.positions[chunk.id]
                    idx.chunks[row] = chunk
                    idx.matrix[row] = vec
                else:
                    idx.positions[chunk.id] = len(idx.chunks) + len(new_rows)
                    new_rows.append((chunk, vec))
            if new_rows:
                idx.chunks.extend(c for c, _ in new_rows)
                idx.matrix = np.vstack([idx.matrix, np.stack([v for _, v in new_rows])]).astype(
                    np.float32
                )
            self._save(index)

    def delete_document(self, index: str, document_id: str) -> None:
        with self._lock:
            idx = self._get(index)
            keep = [i for i, c in enumerate(idx.chunks) if c.document_id != document_id]
            idx.chunks = [idx.chunks[i] for i in keep]
            idx.matrix = idx.matrix[keep] if keep else np.zeros((0, idx.dimension), np.float32)
            idx.positions = {c.id: i for i, c in enumerate(idx.chunks)}
            self._save(index)

    def search(self, index: str, vector: np.ndarray, k: int) -> list[ScoredChunk]:
        with self._lock:
            idx = self._get(index)
            matrix, chunks = idx.matrix, list(idx.chunks)
        if matrix.shape[0] == 0:
            return []
        scores = matrix @ vector.astype(np.float32)  # cosine: vectors are L2-normalised
        return [
            ScoredChunk(chunk=chunks[i], score=float(scores[i])) for i in top_k_indices(scores, k)
        ]

    def iter_chunks(self, index: str) -> Iterator[Chunk]:
        with self._lock:
            chunks = list(self._get(index).chunks)
        yield from chunks

    def count(self, index: str) -> int:
        with self._lock:
            return len(self._get(index).chunks)
