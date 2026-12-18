"""Question answering over a collection (Facade over the query pipeline)."""

from __future__ import annotations

from collections.abc import Iterator

from app.components.registry import ComponentRegistry
from app.core.config import Settings
from app.core.exceptions import RAGForgeError
from app.core.logging import get_logger
from app.domain.models import Answer, QueryOptions
from app.infra.repositories import CollectionRepository, QueryLogRepository
from app.pipeline.builder import PipelineBuilder
from app.pipeline.query import QueryEvent, QueryPipeline

log = get_logger(__name__)


class QueryService:
    def __init__(
        self,
        collections: CollectionRepository,
        logs: QueryLogRepository,
        registry: ComponentRegistry,
        settings: Settings,
    ) -> None:
        self.collections = collections
        self.logs = logs
        self.registry = registry
        self.settings = settings

    def _pipeline(self, collection_id: str, options: QueryOptions) -> QueryPipeline:
        collection = self.collections.get(collection_id)
        return (
            PipelineBuilder(self.registry, self.settings)
            .for_collection(collection)
            .build_query(options)
        )

    def ask(self, collection_id: str, question: str, options: QueryOptions) -> Answer:
        answer: Answer | None = None
        for event in self.stream(collection_id, question, options):
            if event.type == "done":
                answer = event.data
        assert answer is not None
        return answer

    def stream(
        self, collection_id: str, question: str, options: QueryOptions
    ) -> Iterator[QueryEvent]:
        question = question.strip()
        pipeline = self._pipeline(collection_id, options)
        opts = options.model_dump(mode="json")
        try:
            for event in pipeline.stream(question):
                if event.type == "done":
                    answer: Answer = event.data
                    self.logs.add(collection_id, answer, question=question, options=opts)
                    log.info(
                        "Answered in %.0f ms (retriever=%s reranker=%s llm=%s, %d contexts)",
                        answer.timings_ms.get("total", 0),
                        options.retriever.name,
                        options.reranker.name,
                        options.llm.name if options.llm else "-",
                        len(answer.contexts),
                    )
                yield event
        except RAGForgeError as exc:
            self.logs.add(collection_id, None, question=question, options=opts, error=exc.message)
            raise
