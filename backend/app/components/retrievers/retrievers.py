"""Retrieval strategies: dense, BM25 (lexical), hybrid (RRF), MMR."""

from __future__ import annotations

import threading

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from app.algorithms.bm25 import BM25Index
from app.algorithms.fusion import maximal_marginal_relevance, reciprocal_rank_fusion
from app.components.base import RetrievalContext, Retriever
from app.components.registry import registry
from app.domain.models import Chunk, ScoredChunk


def annotate(results: list[ScoredChunk], label: str) -> list[ScoredChunk]:
    """Record each result's score and rank under ``label`` for the UI's rank-shift view."""
    for rank, item in enumerate(results, start=1):
        item.scores[label] = round(item.score, 6)
        item.scores[f"{label}_rank"] = rank
    return results


@registry.register(
    "dense",
    label="Dense (vector similarity)",
    description="Embeds the query and returns the nearest chunks by cosine similarity.",
    demo_safe=True,
)
class DenseRetriever(Retriever):
    def retrieve(self, query: str, ctx: RetrievalContext, k: int) -> list[ScoredChunk]:
        vector = ctx.embedder.embed_query(query)
        return annotate(ctx.store.search(ctx.index, vector, k), "dense")


class BM25Params(BaseModel):
    model_config = ConfigDict(extra="forbid")
    k1: float = Field(1.5, ge=0.0, le=3.0, description="Term-frequency saturation")
    b: float = Field(0.75, ge=0.0, le=1.0, description="Document-length normalisation")


class _BM25Cache:
    """Per-collection BM25 index, rebuilt only when the chunk count changes."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: dict[tuple[str, float, float], tuple[int, BM25Index, list[Chunk]]] = {}

    def get(self, ctx: RetrievalContext, k1: float, b: float) -> tuple[BM25Index, list[Chunk]]:
        key = (ctx.index, k1, b)
        count = ctx.store.count(ctx.index)
        with self._lock:
            entry = self._entries.get(key)
            if entry is None or entry[0] != count:
                chunks = list(ctx.store.iter_chunks(ctx.index))
                index = BM25Index(k1=k1, b=b).fit([c.text for c in chunks])
                entry = (count, index, chunks)
                self._entries[key] = entry
        return entry[1], entry[2]


@registry.register(
    "bm25",
    label="BM25 (keyword)",
    description="Okapi BM25 over an inverted index. Great for exact terms, IDs, amounts.",
    demo_safe=True,
)
class BM25Retriever(Retriever):
    Params = BM25Params
    params: BM25Params

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._cache = _BM25Cache()

    def retrieve(self, query: str, ctx: RetrievalContext, k: int) -> list[ScoredChunk]:
        index, chunks = self._cache.get(ctx, self.params.k1, self.params.b)
        hits = index.search(query, k)
        return annotate([ScoredChunk(chunk=chunks[i], score=s) for i, s in hits], "bm25")


class HybridParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rrf_k: int = Field(60, ge=1, le=1000, description="RRF damping constant")
    dense_weight: float = Field(1.0, ge=0.0, le=5.0)
    bm25_weight: float = Field(1.0, ge=0.0, le=5.0)
    candidates_multiplier: int = Field(
        2, ge=1, le=10, description="Each retriever fetches k * multiplier"
    )


@registry.register(
    "hybrid",
    label="Hybrid (dense + BM25, RRF)",
    description="Runs dense and BM25 retrieval, fuses the rankings with Reciprocal Rank Fusion.",
    demo_safe=True,
)
class HybridRetriever(Retriever):
    Params = HybridParams
    params: HybridParams

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._dense = DenseRetriever(settings=self.settings, name="dense")
        self._bm25 = BM25Retriever(settings=self.settings, name="bm25")

    def retrieve(self, query: str, ctx: RetrievalContext, k: int) -> list[ScoredChunk]:
        p = self.params
        fetch = k * p.candidates_multiplier
        dense = self._dense.retrieve(query, ctx, fetch)
        lexical = self._bm25.retrieve(query, ctx, fetch)
        by_id: dict[str, ScoredChunk] = {}
        for item in [*dense, *lexical]:
            if item.chunk.id in by_id:
                by_id[item.chunk.id].scores.update(item.scores)  # merge score history
            else:
                by_id[item.chunk.id] = item
        fused = reciprocal_rank_fusion(
            [[r.chunk.id for r in dense], [r.chunk.id for r in lexical]],
            k=p.rrf_k,
            weights=[p.dense_weight, p.bm25_weight],
        )[:k]
        results = [by_id[cid].model_copy(update={"score": score}) for cid, score in fused]
        return annotate(results, "hybrid")


class MMRParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    lambda_mult: float = Field(0.5, ge=0.0, le=1.0, description="1 = relevance, 0 = diversity")
    fetch_k: int = Field(50, ge=1, le=500, description="Dense candidates considered")


@registry.register(
    "mmr",
    label="MMR (diverse dense)",
    description="Dense retrieval re-ordered by Maximal Marginal Relevance to avoid near-duplicates.",
    demo_safe=True,
)
class MMRRetriever(Retriever):
    Params = MMRParams
    params: MMRParams

    def retrieve(self, query: str, ctx: RetrievalContext, k: int) -> list[ScoredChunk]:
        p = self.params
        query_vec = ctx.embedder.embed_query(query)
        candidates = ctx.store.search(ctx.index, query_vec, max(p.fetch_k, k))
        if not candidates:
            return []
        doc_vecs = ctx.embedder.embed_documents([c.chunk.text for c in candidates])
        order = maximal_marginal_relevance(query_vec, doc_vecs, k, p.lambda_mult)
        results = []
        for i in order:
            item = candidates[i]
            item.score = float(np.dot(doc_vecs[i], query_vec))
            results.append(item)
        return annotate(results, "mmr")
