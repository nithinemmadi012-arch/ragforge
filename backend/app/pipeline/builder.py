"""Builder pattern: assemble validated pipelines from user choices."""

from __future__ import annotations

from app.components.base import (
    LLM,
    Chunker,
    Embedder,
    Parser,
    Reranker,
    RetrievalContext,
    Retriever,
    VectorStore,
)
from app.components.embedders.cached import with_cache
from app.components.registry import ComponentRegistry
from app.core.config import Settings
from app.core.exceptions import InvalidInputError
from app.domain.models import Collection, ComponentChoice, QueryOptions
from app.pipeline.events import EventBus
from app.pipeline.ingestion import (
    ChunkStage,
    EmbedStage,
    IndexStage,
    IngestionPipeline,
    ParseStage,
)
from app.pipeline.query import QueryPipeline


class PipelineBuilder:
    """Fluent builder::

    pipeline = (PipelineBuilder(registry, settings)
                .for_collection(collection)
                .with_events(bus)
                .build_ingestion())
    """

    def __init__(self, registry: ComponentRegistry, settings: Settings) -> None:
        self._registry = registry
        self._settings = settings
        self._collection: Collection | None = None
        self._parser: Parser | None = None
        self._chunker: Chunker | None = None
        self._embedder: Embedder | None = None
        self._store: VectorStore | None = None
        self._bus: EventBus | None = None

    # -------------------------------------------------------------- shared parts
    def for_collection(self, collection: Collection) -> PipelineBuilder:
        cfg = collection.config
        self._collection = collection
        self._embedder = self.make_embedder(cfg.embedder)
        self._store = self._registry.vector_store(
            cfg.vector_store.name, cfg.vector_store.params, settings=self._settings
        )
        return self

    def with_parser(self, choice: ComponentChoice) -> PipelineBuilder:
        self._parser = self._registry.parser(choice.name, choice.params, settings=self._settings)
        return self

    def with_chunker(self, choice: ComponentChoice) -> PipelineBuilder:
        self._chunker = self._registry.chunker(choice.name, choice.params, settings=self._settings)
        return self

    def with_events(self, bus: EventBus) -> PipelineBuilder:
        self._bus = bus
        return self

    def make_embedder(self, choice: ComponentChoice) -> Embedder:
        return with_cache(
            self._registry.embedder(choice.name, choice.params, settings=self._settings)
        )

    # -------------------------------------------------------------- ingestion
    def build_ingestion(self) -> IngestionPipeline:
        collection = self._require_collection()
        cfg = collection.config
        parser = self._parser or self._registry.parser(
            cfg.parser.name, cfg.parser.params, settings=self._settings
        )
        chunker = self._chunker or self._registry.chunker(
            cfg.chunker.name, cfg.chunker.params, settings=self._settings
        )
        assert self._embedder is not None and self._store is not None
        if self._embedder.dimension != collection.dimension:
            raise InvalidInputError(
                f"Embedder '{self._embedder.name}' produces {self._embedder.dimension}-d vectors "
                f"but collection '{collection.name}' expects {collection.dimension}-d"
            )
        return IngestionPipeline(
            [
                ParseStage(parser),
                ChunkStage(chunker),
                EmbedStage(self._embedder),
                IndexStage(self._store),
            ],
            self._bus,
        )

    # -------------------------------------------------------------- query
    def build_query(self, options: QueryOptions) -> QueryPipeline:
        collection = self._require_collection()
        assert self._embedder is not None and self._store is not None
        retriever: Retriever = self._registry.retriever(
            options.retriever.name, options.retriever.params, settings=self._settings
        )
        reranker: Reranker = self._registry.reranker(
            options.reranker.name, options.reranker.params, settings=self._settings
        )
        llm: LLM | None = (
            self._registry.llm(options.llm.name, options.llm.params, settings=self._settings)
            if options.llm
            else None
        )
        if options.top_n > options.top_k:
            raise InvalidInputError("top_n (kept after reranking) cannot exceed top_k")
        ctx = RetrievalContext(
            index=collection.index_name, embedder=self._embedder, store=self._store, llm=llm
        )
        return QueryPipeline(retriever, reranker, llm, ctx, options)

    def _require_collection(self) -> Collection:
        if self._collection is None:
            raise ValueError("Call for_collection() before building a pipeline")
        return self._collection
