"""Rerankers: re-score the retriever's candidates with a stronger (slower) model.

Retrieval is optimised for recall over millions of chunks; reranking applies an
expensive relevance model to only the top_k candidates, optimising precision
of the top_n that reach the LLM.
"""

from __future__ import annotations

from collections.abc import Sequence

import httpx
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.algorithms.fusion import maximal_marginal_relevance, reciprocal_rank_fusion
from app.components.base import Reranker, RetrievalContext
from app.components.registry import registry
from app.core.exceptions import ComponentUnavailableError, ExternalServiceError, InvalidInputError
from app.core.logging import get_logger
from app.core.model_cache import model_cache
from app.domain.models import ScoredChunk

log = get_logger(__name__)


def apply_scores(
    candidates: Sequence[ScoredChunk], scores: Sequence[float], label: str, top_n: int
) -> list[ScoredChunk]:
    """Attach new scores, sort descending, keep top_n, record score + rank under label."""
    rescored = [
        c.model_copy(update={"score": float(s), "scores": dict(c.scores)})
        for c, s in zip(candidates, scores, strict=True)
    ]
    rescored.sort(key=lambda c: c.score, reverse=True)
    out = rescored[:top_n]
    for rank, item in enumerate(out, start=1):
        item.scores[label] = round(item.score, 6)
        item.scores[f"{label}_rank"] = rank
    return out


# --------------------------------------------------------------------------- passthrough


@registry.register(
    "none",
    label="No reranking",
    description="Keep the retriever's order; just cut to top_n.",
    demo_safe=True,
)
class NoOpReranker(Reranker):
    def rerank(
        self,
        query: str,
        candidates: Sequence[ScoredChunk],
        top_n: int,
        ctx: RetrievalContext | None = None,
    ) -> list[ScoredChunk]:
        return list(candidates[:top_n])


# --------------------------------------------------------------------------- cross-encoder


class CrossEncoderParams(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())
    model_name: str
    batch_size: int = Field(16, ge=1, le=256)
    max_length: int = Field(512, ge=64, le=8192)


_CE_REQ, _CE_TAGS = ("sentence_transformers",), ("local", "cross-encoder")


@registry.register(
    "cross-encoder-minilm",
    label="Cross-encoder MiniLM-L6",
    description="cross-encoder/ms-marco-MiniLM-L-6-v2: fast, trained on MS MARCO.",
    defaults={"model_name": "cross-encoder/ms-marco-MiniLM-L-6-v2"},
    demo_safe=True,
    requires=_CE_REQ,
    tags=_CE_TAGS,
)
@registry.register(
    "bge-reranker-base",
    label="BGE reranker base",
    description="BAAI/bge-reranker-base: stronger cross-encoder, ~280M params.",
    defaults={"model_name": "BAAI/bge-reranker-base"},
    requires=_CE_REQ,
    tags=_CE_TAGS,
)
@registry.register(
    "bge-reranker-v2-m3",
    label="BGE reranker v2-m3",
    description="BAAI/bge-reranker-v2-m3: multilingual, state of the art. GPU recommended.",
    defaults={"model_name": "BAAI/bge-reranker-v2-m3"},
    gpu_recommended=True,
    requires=_CE_REQ,
    tags=_CE_TAGS,
)
class CrossEncoderReranker(Reranker):
    """Jointly encodes (query, passage) pairs: full attention across both texts,
    so it is far more accurate than comparing two independent embeddings."""

    Params = CrossEncoderParams
    params: CrossEncoderParams

    def _model(self):
        p = self.params

        def load():
            from sentence_transformers import CrossEncoder

            log.info("Loading cross-encoder %s", p.model_name)
            return CrossEncoder(p.model_name, max_length=p.max_length)

        return model_cache.get_or_create(("cross-encoder", p.model_name, p.max_length), load)

    def rerank(
        self,
        query: str,
        candidates: Sequence[ScoredChunk],
        top_n: int,
        ctx: RetrievalContext | None = None,
    ) -> list[ScoredChunk]:
        if not candidates:
            return []
        pairs = [(query, c.chunk.text) for c in candidates]
        scores = self._model().predict(
            pairs, batch_size=self.params.batch_size, show_progress_bar=False
        )
        return apply_scores(candidates, np.asarray(scores).tolist(), self.name, top_n)


# --------------------------------------------------------------------------- flashrank


class FlashRankParams(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())
    model_name: str = Field(
        "ms-marco-MiniLM-L-12-v2",
        description="ms-marco-TinyBERT-L-2-v2 | ms-marco-MiniLM-L-12-v2 | rank-T5-flan",
    )


@registry.register(
    "flashrank",
    label="FlashRank",
    description="ONNX-quantised cross-encoders. No torch needed, very fast on CPU.",
    requires=("flashrank",),
    demo_safe=True,
    tags=("local", "onnx"),
)
class FlashRankReranker(Reranker):
    Params = FlashRankParams
    params: FlashRankParams

    def _ranker(self):
        name = self.params.model_name

        def load():
            from flashrank import Ranker

            cache = self.settings.data_dir / "models" / "flashrank"
            cache.mkdir(parents=True, exist_ok=True)
            return Ranker(model_name=name, cache_dir=str(cache))

        return model_cache.get_or_create(("flashrank", name), load)

    def rerank(
        self,
        query: str,
        candidates: Sequence[ScoredChunk],
        top_n: int,
        ctx: RetrievalContext | None = None,
    ) -> list[ScoredChunk]:
        if not candidates:
            return []
        from flashrank import RerankRequest

        passages = [{"id": i, "text": c.chunk.text} for i, c in enumerate(candidates)]
        ranked = self._ranker().rerank(RerankRequest(query=query, passages=passages))
        scores = [0.0] * len(candidates)
        for item in ranked:
            scores[int(item["id"])] = float(item["score"])
        return apply_scores(candidates, scores, self.name, top_n)


# --------------------------------------------------------------------------- bi-encoder


class BiEncoderParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    embedder: str = Field(
        "bge-base-en-v1.5", description="A (usually stronger) embedder used to re-score candidates"
    )


@registry.register(
    "bi-encoder",
    label="Bi-encoder re-scoring",
    description="Re-embeds query and candidates with a second embedder and re-ranks "
    "by cosine similarity. Cheaper than a cross-encoder.",
    requires=("sentence_transformers",),
    tags=("local",),
)
class BiEncoderReranker(Reranker):
    Params = BiEncoderParams
    params: BiEncoderParams

    def rerank(
        self,
        query: str,
        candidates: Sequence[ScoredChunk],
        top_n: int,
        ctx: RetrievalContext | None = None,
    ) -> list[ScoredChunk]:
        if not candidates:
            return []
        embedder = registry.embedder(self.params.embedder, settings=self.settings)
        q = embedder.embed_query(query)
        docs = embedder.embed_documents([c.chunk.text for c in candidates])
        return apply_scores(candidates, (docs @ q).tolist(), self.name, top_n)


# --------------------------------------------------------------------------- MMR


class MMRRerankParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    lambda_mult: float = Field(0.5, ge=0.0, le=1.0, description="1 = relevance, 0 = diversity")


@registry.register(
    "mmr",
    label="MMR (diversity)",
    description="Re-orders candidates with Maximal Marginal Relevance so the LLM "
    "context covers different facts instead of near-duplicates.",
    demo_safe=True,
)
class MMRReranker(Reranker):
    Params = MMRRerankParams
    params: MMRRerankParams

    def rerank(
        self,
        query: str,
        candidates: Sequence[ScoredChunk],
        top_n: int,
        ctx: RetrievalContext | None = None,
    ) -> list[ScoredChunk]:
        if not candidates:
            return []
        if ctx is None:
            raise InvalidInputError("The MMR reranker needs the collection's embedder (ctx)")
        q = ctx.embedder.embed_query(query)
        docs = ctx.embedder.embed_documents([c.chunk.text for c in candidates])
        order = maximal_marginal_relevance(q, docs, top_n, self.params.lambda_mult)
        # Convert the MMR order into descending pseudo-scores so apply_scores keeps it
        scores = [0.0] * len(candidates)
        for position, idx in enumerate(order):
            scores[idx] = float(len(order) - position)
        picked = apply_scores(candidates, scores, self.name, top_n)
        for item in picked:  # report real relevance, not the pseudo-score
            item.score = item.scores.get("dense", item.score)
        return picked


# --------------------------------------------------------------------------- RRF ensemble


AUTO_RERANKERS = "auto"
#: What 'auto' picks from, best first; it takes the first two available
ENSEMBLE_PREFERENCE = (
    "cross-encoder-minilm",
    "flashrank",
    "jina-rerank",
    "cohere-rerank",
    "bge-reranker-base",
)
AUTO_ENSEMBLE_SIZE = 2


class RRFEnsembleParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rerankers: list[str] = Field(
        default_factory=lambda: [AUTO_RERANKERS],
        description="Rerankers whose rankings are fused; 'auto' = the first two available of "
        + ", ".join(ENSEMBLE_PREFERENCE),
    )
    include_retriever_order: bool = Field(
        True, description="Also fuse the original retriever ranking"
    )
    rrf_k: int = Field(60, ge=1, le=1000)

    @field_validator("rerankers")
    @classmethod
    def _no_recursion(cls, value: list[str]) -> list[str]:
        if "rrf-ensemble" in value:
            raise ValueError("rrf-ensemble cannot contain itself")
        if not value:
            raise ValueError("at least one reranker is required")
        return value


@registry.register(
    "rrf-ensemble",
    label="RRF ensemble",
    description="Composite: runs several rerankers and fuses their rankings with "
    "Reciprocal Rank Fusion. Robust when no single model is best.",
    demo_safe=True,
)
class RRFEnsembleReranker(Reranker):
    """Composite pattern: a reranker built out of other rerankers."""

    Params = RRFEnsembleParams
    params: RRFEnsembleParams

    def _children(self) -> list[str]:
        """The configured rerankers, with 'auto' expanded to what this host can run."""
        names: list[str] = []
        for name in self.params.rerankers:
            if name != AUTO_RERANKERS:
                names.append(name)
                continue
            available = [
                n
                for n in ENSEMBLE_PREFERENCE
                if registry.spec("reranker", n).unavailable_reason(self.settings) is None
            ]
            if not available:
                raise ComponentUnavailableError(
                    "rrf-ensemble found no reranker to fuse: install the 'ml' extra or "
                    "set RAGFORGE_JINA_API_KEY / RAGFORGE_COHERE_API_KEY"
                )
            names.extend(available[:AUTO_ENSEMBLE_SIZE])
        return list(dict.fromkeys(names))

    def rerank(
        self,
        query: str,
        candidates: Sequence[ScoredChunk],
        top_n: int,
        ctx: RetrievalContext | None = None,
    ) -> list[ScoredChunk]:
        if not candidates:
            return []
        by_id = {c.chunk.id: c.model_copy(update={"scores": dict(c.scores)}) for c in candidates}
        rankings: list[list[str]] = []
        if self.params.include_retriever_order:
            rankings.append([c.chunk.id for c in candidates])
        for name in self._children():
            child = registry.reranker(name, settings=self.settings)
            ranked = child.rerank(query, candidates, len(candidates), ctx)
            rankings.append([r.chunk.id for r in ranked])
            for r in ranked:  # keep each child's score/rank for the UI
                by_id[r.chunk.id].scores.update(
                    {k: v for k, v in r.scores.items() if k.startswith(name)}
                )
        fused = reciprocal_rank_fusion(rankings, k=self.params.rrf_k)[:top_n]
        out = []
        for rank, (cid, score) in enumerate(fused, start=1):
            item = by_id[cid]
            item.score = score
            item.scores[self.name] = round(score, 6)
            item.scores[f"{self.name}_rank"] = rank
            out.append(item)
        return out


# --------------------------------------------------------------------------- hosted APIs


class APIRerankParams(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())
    model: str


def _post_rerank(url: str, api_key: str, payload: dict, provider: str) -> list[dict]:
    try:
        resp = httpx.post(
            url, json=payload, timeout=60, headers={"Authorization": f"Bearer {api_key}"}
        )
        resp.raise_for_status()
    except httpx.HTTPError as exc:
        raise ExternalServiceError(f"{provider} rerank call failed: {exc}") from exc
    return resp.json()["results"]


@registry.register(
    "cohere-rerank",
    label="Cohere Rerank (API)",
    description="Cohere rerank-v3.5 hosted reranker.",
    defaults={"model": "rerank-v3.5"},
    secrets=("cohere_api_key",),
    tags=("api",),
)
class CohereReranker(Reranker):
    Params = APIRerankParams
    params: APIRerankParams

    def rerank(
        self,
        query: str,
        candidates: Sequence[ScoredChunk],
        top_n: int,
        ctx: RetrievalContext | None = None,
    ) -> list[ScoredChunk]:
        if not candidates:
            return []
        results = _post_rerank(
            "https://api.cohere.com/v2/rerank",
            self.settings.secret("cohere_api_key") or "",
            {
                "model": self.params.model,
                "query": query,
                "documents": [c.chunk.text for c in candidates],
                "top_n": len(candidates),
            },
            "Cohere",
        )
        scores = [0.0] * len(candidates)
        for r in results:
            scores[r["index"]] = r["relevance_score"]
        return apply_scores(candidates, scores, self.name, top_n)


@registry.register(
    "jina-rerank",
    label="Jina Reranker (API)",
    description="jina-reranker-v2-base-multilingual hosted reranker.",
    defaults={"model": "jina-reranker-v2-base-multilingual"},
    secrets=("jina_api_key",),
    tags=("api",),
)
class JinaReranker(Reranker):
    Params = APIRerankParams
    params: APIRerankParams

    def rerank(
        self,
        query: str,
        candidates: Sequence[ScoredChunk],
        top_n: int,
        ctx: RetrievalContext | None = None,
    ) -> list[ScoredChunk]:
        if not candidates:
            return []
        results = _post_rerank(
            "https://api.jina.ai/v1/rerank",
            self.settings.secret("jina_api_key") or "",
            {
                "model": self.params.model,
                "query": query,
                "documents": [c.chunk.text for c in candidates],
                "top_n": len(candidates),
            },
            "Jina",
        )
        scores = [0.0] * len(candidates)
        for r in results:
            scores[r["index"]] = r["relevance_score"]
        return apply_scores(candidates, scores, self.name, top_n)
