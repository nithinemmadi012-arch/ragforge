"""Abstract interfaces for every pipeline stage (Strategy pattern).

Design notes
------------
* Each stage has a small, focused interface (Interface Segregation); services
  depend only on these abstractions, never on concrete classes (Dependency
  Inversion).
* Every component declares a pydantic ``Params`` model. The registry validates
  user-supplied parameters against it and publishes its JSON schema, so the
  frontend can render a settings form for any component automatically.
* Components are cached and shared between requests, so implementations must
  be thread-safe (or guard mutable state with a lock).
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import numpy as np
from pydantic import BaseModel, ConfigDict

from app.core.exceptions import UnsupportedFileError
from app.domain.models import ChatMessage, Chunk, ParsedDocument, ScoredChunk

if TYPE_CHECKING:
    from app.core.config import Settings


class ComponentKind(StrEnum):
    PARSER = "parser"
    CHUNKER = "chunker"
    EMBEDDER = "embedder"
    VECTOR_STORE = "vector_store"
    RETRIEVER = "retriever"
    RERANKER = "reranker"
    LLM = "llm"


class NoParams(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Component(ABC):
    """Common base: holds validated params, settings and the registered name."""

    kind: ClassVar[ComponentKind]
    Params: ClassVar[type[BaseModel]] = NoParams

    def __init__(
        self,
        params: BaseModel | None = None,
        *,
        settings: Settings | None = None,
        name: str | None = None,
    ) -> None:
        from app.core.config import get_settings

        self.params = params if params is not None else self.Params()
        self.settings = settings or get_settings()
        self.name = name or type(self).__name__

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r}, params={self.params!r})"


# --------------------------------------------------------------------------- parser


class Parser(Component):
    """Turns a file into a :class:`ParsedDocument` (Template Method: ``parse``
    validates + times; subclasses implement ``_parse``)."""

    kind = ComponentKind.PARSER
    supported_extensions: ClassVar[frozenset[str]] = frozenset({".pdf"})

    def supports(self, path: Path) -> bool:
        return path.suffix.lower() in self.supported_extensions

    def parse(self, path: str | Path) -> ParsedDocument:
        path = Path(path)
        if not self.supports(path):
            raise UnsupportedFileError(
                f"Parser '{self.name}' does not support '{path.suffix}' files",
                details={"supported": sorted(self.supported_extensions)},
            )
        started = time.perf_counter()
        document = self._parse(path)
        elapsed = (time.perf_counter() - started) * 1000
        return document.model_copy(update={"elapsed_ms": round(elapsed, 2), "parser": self.name})

    @abstractmethod
    def _parse(self, path: Path) -> ParsedDocument: ...


# --------------------------------------------------------------------------- chunker


class Chunker(Component):
    kind = ComponentKind.CHUNKER

    @abstractmethod
    def chunk(self, document: ParsedDocument, document_id: str) -> list[Chunk]: ...


class TextSplitterChunker(Chunker):
    """Template Method: splits each page independently so every chunk keeps its
    page number (needed for citations). Subclasses only implement ``split_text``."""

    @abstractmethod
    def split_text(self, text: str) -> list[str]: ...

    def chunk(self, document: ParsedDocument, document_id: str) -> list[Chunk]:
        chunks: list[Chunk] = []
        for page in document.pages:
            for piece in self.split_text(page.text):
                if not piece.strip():
                    continue
                chunks.append(
                    Chunk(
                        document_id=document_id,
                        text=piece.strip(),
                        index=len(chunks),
                        page=page.number,
                        metadata={"source": document.source, "chunker": self.name},
                    )
                )
        return chunks


# --------------------------------------------------------------------------- embedder


class Embedder(Component):
    """Maps text to dense vectors. Implementations return L2-normalised float32
    arrays, so cosine similarity == dot product everywhere downstream."""

    kind = ComponentKind.EMBEDDER

    @property
    @abstractmethod
    def dimension(self) -> int: ...

    @abstractmethod
    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Return an array of shape (len(texts), dimension)."""

    @abstractmethod
    def embed_query(self, text: str) -> np.ndarray:
        """Return an array of shape (dimension,)."""


# --------------------------------------------------------------------------- vector store


class VectorStore(Component):
    """Adapter interface over a vector database. ``index`` = one collection."""

    kind = ComponentKind.VECTOR_STORE

    @abstractmethod
    def create_index(self, index: str, dimension: int) -> None: ...

    @abstractmethod
    def drop_index(self, index: str) -> None: ...

    @abstractmethod
    def index_exists(self, index: str) -> bool: ...

    @abstractmethod
    def upsert(self, index: str, chunks: Sequence[Chunk], vectors: np.ndarray) -> None: ...

    @abstractmethod
    def delete_document(self, index: str, document_id: str) -> None: ...

    @abstractmethod
    def search(self, index: str, vector: np.ndarray, k: int) -> list[ScoredChunk]: ...

    @abstractmethod
    def iter_chunks(self, index: str) -> Iterator[Chunk]:
        """Yield every stored chunk (used by lexical retrievers such as BM25)."""

    @abstractmethod
    def count(self, index: str) -> int: ...


# --------------------------------------------------------------------------- retriever


@dataclass(frozen=True)
class RetrievalContext:
    """Everything a retriever may need about the collection being queried."""

    index: str
    embedder: Embedder
    store: VectorStore
    llm: LLM | None = None  # for LLM-assisted retrievers (multi-query, HyDE)


class Retriever(Component):
    kind = ComponentKind.RETRIEVER

    @abstractmethod
    def retrieve(self, query: str, ctx: RetrievalContext, k: int) -> list[ScoredChunk]: ...


# --------------------------------------------------------------------------- reranker


class Reranker(Component):
    """Re-orders retriever candidates and keeps the best ``top_n``.

    ``ctx`` is optional: most rerankers only need the texts, but some (MMR)
    need the collection's embedder, and LLM-based ones need an LLM.
    """

    kind = ComponentKind.RERANKER

    @abstractmethod
    def rerank(
        self,
        query: str,
        candidates: Sequence[ScoredChunk],
        top_n: int,
        ctx: RetrievalContext | None = None,
    ) -> list[ScoredChunk]: ...


# --------------------------------------------------------------------------- llm


class LLM(Component):
    kind = ComponentKind.LLM

    @abstractmethod
    def complete(self, messages: Sequence[ChatMessage]) -> str: ...

    def stream(self, messages: Sequence[ChatMessage]) -> Iterator[str]:
        """Default: no real streaming, yield the full completion once."""
        yield self.complete(messages)
