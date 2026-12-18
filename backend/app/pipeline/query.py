"""Query pipeline: retrieve -> rerank -> prompt -> generate, with per-stage timings."""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from app.components.base import LLM, Reranker, RetrievalContext, Retriever
from app.domain.models import Answer, QueryOptions, ScoredChunk
from app.pipeline.prompts import build_messages


@dataclass(frozen=True)
class QueryEvent:
    """Streamed to clients: 'retrieved', 'reranked', 'token', 'done'."""

    type: str
    data: Any


class QueryPipeline:
    def __init__(
        self,
        retriever: Retriever,
        reranker: Reranker,
        llm: LLM | None,
        ctx: RetrievalContext,
        options: QueryOptions,
    ) -> None:
        self.retriever = retriever
        self.reranker = reranker
        self.llm = llm
        self.ctx = ctx
        self.options = options

    def _retrieve_and_rerank(
        self, question: str, timings: dict[str, float]
    ) -> tuple[list[ScoredChunk], list[ScoredChunk]]:
        t0 = time.perf_counter()
        retrieved = self.retriever.retrieve(question, self.ctx, self.options.top_k)
        timings["retrieve"] = _ms(t0)
        t0 = time.perf_counter()
        contexts = self.reranker.rerank(question, retrieved, self.options.top_n, self.ctx)
        timings["rerank"] = _ms(t0)
        return retrieved, contexts

    def run(self, question: str) -> Answer:
        answer: Answer | None = None
        for event in self.stream(question):
            if event.type == "done":
                answer = event.data
        assert answer is not None
        return answer

    def stream(self, question: str) -> Iterator[QueryEvent]:
        started = time.perf_counter()
        timings: dict[str, float] = {}
        retrieved, contexts = self._retrieve_and_rerank(question, timings)
        yield QueryEvent("retrieved", retrieved)
        yield QueryEvent("reranked", contexts)

        text: str | None = None
        if self.llm is not None:
            t0 = time.perf_counter()
            first_token_at: float | None = None
            parts: list[str] = []
            for token in self.llm.stream(build_messages(question, contexts)):
                if first_token_at is None:
                    first_token_at = time.perf_counter()
                parts.append(token)
                yield QueryEvent("token", token)
            text = "".join(parts).strip()
            timings["generate"] = _ms(t0)
            if first_token_at is not None:
                timings["time_to_first_token"] = round((first_token_at - t0) * 1000, 2)
        timings["total"] = _ms(started)
        yield QueryEvent(
            "done",
            Answer(
                question=question,
                answer=text,
                contexts=contexts,
                retrieved=retrieved,
                timings_ms=timings,
                options=self.options,
            ),
        )


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 2)
