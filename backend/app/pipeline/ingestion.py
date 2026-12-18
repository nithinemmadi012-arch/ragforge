"""Ingestion pipeline: parse -> chunk -> embed -> index.

Each stage is a small class with a single responsibility. The pipeline runs
them in order, times them, and reports weighted overall progress through the
event bus (Observer). New stages (e.g. PII redaction, table extraction) slot
in without touching the others.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from app.components.base import Chunker, Embedder, Parser, VectorStore
from app.core.exceptions import PipelineError, RAGForgeError
from app.domain.models import Chunk, ParsedDocument
from app.pipeline.events import EventBus, EventType, PipelineEvent

ProgressFn = Callable[[float, str], None]  # (fraction of this stage done, message)


@dataclass
class IngestionContext:
    document_id: str
    file_path: Path
    filename: str
    index: str  # vector-store index name of the target collection
    parsed: ParsedDocument | None = None
    chunks: list[Chunk] = field(default_factory=list)
    vectors: np.ndarray | None = None
    timings_ms: dict[str, float] = field(default_factory=dict)


class Stage(ABC):
    name: str = "stage"
    weight: float = 1.0  # relative share of total runtime, for the progress bar

    @abstractmethod
    def run(self, ctx: IngestionContext, report: ProgressFn) -> None: ...


class ParseStage(Stage):
    name, weight = "parse", 3.0

    def __init__(self, parser: Parser) -> None:
        self.parser = parser

    def run(self, ctx: IngestionContext, report: ProgressFn) -> None:
        report(0.0, f"Parsing with {self.parser.name}")
        ctx.parsed = self.parser.parse(ctx.file_path)
        ctx.parsed = ctx.parsed.model_copy(update={"source": ctx.filename})
        if not ctx.parsed.text.strip():
            raise PipelineError(
                f"Parser '{self.parser.name}' extracted no text from '{ctx.filename}'. "
                "For scanned documents, choose an OCR parser."
            )
        report(1.0, f"{ctx.parsed.page_count} page(s) parsed")


class ChunkStage(Stage):
    name, weight = "chunk", 0.5

    def __init__(self, chunker: Chunker) -> None:
        self.chunker = chunker

    def run(self, ctx: IngestionContext, report: ProgressFn) -> None:
        assert ctx.parsed is not None
        ctx.chunks = self.chunker.chunk(ctx.parsed, ctx.document_id)
        if not ctx.chunks:
            raise PipelineError("Chunking produced no chunks")
        report(1.0, f"{len(ctx.chunks)} chunk(s)")


class EmbedStage(Stage):
    name, weight = "embed", 4.0

    def __init__(self, embedder: Embedder, batch_size: int = 64) -> None:
        self.embedder = embedder
        self.batch_size = batch_size

    def run(self, ctx: IngestionContext, report: ProgressFn) -> None:
        texts = [c.text for c in ctx.chunks]
        batches = []
        for start in range(0, len(texts), self.batch_size):
            batches.append(self.embedder.embed_documents(texts[start : start + self.batch_size]))
            done = min(start + self.batch_size, len(texts))
            report(done / len(texts), f"Embedded {done}/{len(texts)}")
        ctx.vectors = np.vstack(batches).astype(np.float32)


class IndexStage(Stage):
    name, weight = "index", 1.0

    def __init__(self, store: VectorStore) -> None:
        self.store = store

    def run(self, ctx: IngestionContext, report: ProgressFn) -> None:
        assert ctx.vectors is not None
        self.store.delete_document(ctx.index, ctx.document_id)  # idempotent re-ingest
        self.store.upsert(ctx.index, ctx.chunks, ctx.vectors)
        report(1.0, f"Indexed {len(ctx.chunks)} vectors into {self.store.name}")


class IngestionPipeline:
    def __init__(self, stages: list[Stage], bus: EventBus | None = None) -> None:
        if not stages:
            raise ValueError("A pipeline needs at least one stage")
        self.stages = stages
        self.bus = bus or EventBus()
        total = sum(s.weight for s in stages)
        # cumulative start offset of each stage on the 0..1 progress scale
        self._offsets, acc = [], 0.0
        for stage in stages:
            self._offsets.append(acc / total)
            acc += stage.weight
        self._shares = [s.weight / total for s in stages]

    def run(self, ctx: IngestionContext) -> IngestionContext:
        bus = self.bus
        bus.publish(PipelineEvent(EventType.PIPELINE_STARTED, message=ctx.filename))
        started = time.perf_counter()
        current: Stage | None = None
        try:
            for stage, offset, share in zip(self.stages, self._offsets, self._shares, strict=True):
                current = stage
                bus.publish(PipelineEvent(EventType.STAGE_STARTED, stage.name, offset))

                def report(
                    fraction: float,
                    message: str,
                    _stage: Stage = stage,
                    _offset: float = offset,
                    _share: float = share,
                ) -> None:
                    overall = _offset + _share * max(0.0, min(1.0, fraction))
                    bus.publish(
                        PipelineEvent(EventType.STAGE_PROGRESS, _stage.name, overall, message)
                    )

                t0 = time.perf_counter()
                stage.run(ctx, report)
                ctx.timings_ms[stage.name] = round((time.perf_counter() - t0) * 1000, 2)
                bus.publish(
                    PipelineEvent(
                        EventType.STAGE_COMPLETED,
                        stage.name,
                        offset + share,
                        data={"elapsed_ms": ctx.timings_ms[stage.name]},
                    )
                )
        except Exception as exc:
            message = (
                exc.message if isinstance(exc, RAGForgeError) else f"{type(exc).__name__}: {exc}"
            )
            bus.publish(
                PipelineEvent(
                    EventType.PIPELINE_FAILED, current.name if current else None, message=message
                )
            )
            raise
        ctx.timings_ms["total"] = round((time.perf_counter() - started) * 1000, 2)
        bus.publish(
            PipelineEvent(
                EventType.PIPELINE_COMPLETED,
                progress=1.0,
                data={"timings_ms": ctx.timings_ms, "chunks": len(ctx.chunks)},
            )
        )
        return ctx
