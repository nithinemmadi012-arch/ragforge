"""Chunking strategies. Each is a thin component around a pure algorithm in
``app.algorithms.splitters`` (the logic is unit-tested there)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.algorithms import splitters
from app.components.base import TextSplitterChunker
from app.components.registry import registry
from app.core.exceptions import ComponentUnavailableError


class _SizeParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    chunk_size: int = Field(800, ge=50, le=8000, description="Max characters per chunk")
    chunk_overlap: int = Field(120, ge=0, le=4000, description="Characters shared by neighbours")

    @model_validator(mode="after")
    def _overlap_smaller(self) -> _SizeParams:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self


@registry.register(
    "fixed",
    label="Fixed-size window",
    description="Sliding character window. Fast and predictable; may cut sentences.",
    demo_safe=True,
)
class FixedSizeChunker(TextSplitterChunker):
    Params = _SizeParams
    params: _SizeParams

    def split_text(self, text: str) -> list[str]:
        p = self.params
        return splitters.fixed_size_split(text, p.chunk_size, p.chunk_overlap)


@registry.register(
    "recursive",
    label="Recursive character",
    description="Splits on paragraphs, then lines, sentences, words. A good default.",
    demo_safe=True,
)
class RecursiveChunker(TextSplitterChunker):
    Params = _SizeParams
    params: _SizeParams

    def split_text(self, text: str) -> list[str]:
        p = self.params
        return splitters.recursive_split(text, p.chunk_size, p.chunk_overlap)


class SentenceParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    chunk_size: int = Field(800, ge=50, le=8000)
    overlap_sentences: int = Field(1, ge=0, le=10)


@registry.register(
    "sentence",
    label="Sentence packing",
    description="Packs whole sentences into chunks; never cuts mid-sentence.",
    demo_safe=True,
)
class SentenceChunker(TextSplitterChunker):
    Params = SentenceParams
    params: SentenceParams

    def split_text(self, text: str) -> list[str]:
        p = self.params
        return splitters.sentence_split(text, p.chunk_size, p.overlap_sentences)


class MarkdownParams(_SizeParams):
    max_header_level: int = Field(3, ge=1, le=6)
    include_header_path: bool = Field(True, description="Prefix chunks with 'H1 > H2' breadcrumb")


@registry.register(
    "markdown",
    label="Markdown headers",
    description="Splits at markdown headers and keeps the header path as context. Best with Docling.",
    demo_safe=True,
)
class MarkdownHeaderChunker(TextSplitterChunker):
    Params = MarkdownParams
    params: MarkdownParams

    def split_text(self, text: str) -> list[str]:
        p = self.params
        out: list[str] = []
        for path, body in splitters.markdown_sections(text, p.max_header_level):
            prefix = (" > ".join(path) + "\n") if (path and p.include_header_path) else ""
            budget = max(p.chunk_size - len(prefix), 50)
            overlap = min(p.chunk_overlap, budget - 1)
            out.extend(prefix + piece for piece in splitters.recursive_split(body, budget, overlap))
        return out


AUTO_EMBEDDER = "auto"
# Local model first (free, fast), then the hosted APIs
SEMANTIC_EMBEDDER_PREFERENCE = ("bge-small-en-v1.5", "jina-embed", "cohere-embed", "openai-embed")


class SemanticParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    embedder: str = Field(
        AUTO_EMBEDDER,
        description="Embedder used to detect topic shifts; 'auto' = first available of "
        + ", ".join(SEMANTIC_EMBEDDER_PREFERENCE),
    )
    breakpoint_percentile: float = Field(90.0, ge=50.0, le=99.0)
    max_chunk_size: int = Field(1500, ge=100, le=8000)


@registry.register(
    "semantic",
    label="Semantic (embedding breakpoints)",
    description="Starts a new chunk where consecutive sentences change topic (cosine distance spike).",
    demo_safe=True,
)
class SemanticChunker(TextSplitterChunker):
    Params = SemanticParams
    params: SemanticParams

    def split_text(self, text: str) -> list[str]:
        p = self.params
        sentences = splitters.split_sentences(text)
        if len(sentences) < 3:
            return [text] if text.strip() else []
        embedder = registry.embedder(self._embedder_name(), settings=self.settings)
        vectors = embedder.embed_documents(sentences)
        breaks = splitters.semantic_breakpoints(vectors, p.breakpoint_percentile)
        groups = splitters.group_by_breakpoints(sentences, breaks)
        # Topic groups can still be too long, so enforce the size cap
        out: list[str] = []
        for group in groups:
            if len(group) <= p.max_chunk_size:
                out.append(group)
            else:
                out.extend(splitters.recursive_split(group, p.max_chunk_size, 0))
        return out

    def _embedder_name(self) -> str:
        if self.params.embedder != AUTO_EMBEDDER:
            return self.params.embedder
        for name in SEMANTIC_EMBEDDER_PREFERENCE:
            if registry.spec("embedder", name).unavailable_reason(self.settings) is None:
                return name
        raise ComponentUnavailableError(
            "The semantic chunker needs an embedder: install the 'ml' extra or set "
            "RAGFORGE_JINA_API_KEY / RAGFORGE_COHERE_API_KEY"
        )
