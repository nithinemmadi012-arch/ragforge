"""Judge retrieved chunks against evidence spans and turn that into metrics.

Relevance is decided per chunk: a chunk is relevant when it contains one of the
case's evidence spans. Two tiers:

1. Exact: the normalised span is a substring of the normalised chunk text.
2. Fuzzy: at least ``threshold`` of the span's tokens (as a multiset) occur in
   the chunk. This tolerates OCR noise, hyphenation and line breaks that
   different parsers introduce.

Span-level recall ("how many evidence spans did the top-k cover?") does not
depend on how documents were chunked, so collections built with different
parsers, chunkers and embedders can be compared fairly.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from app.algorithms.metrics import (
    exact_match,
    hit_rate_at_k,
    mean,
    ndcg_binary_at_k,
    normalize_answer,
    percentile,
    precision_at_k,
    reciprocal_rank,
    token_f1,
)
from app.domain.evaluation import CaseResult, EvalCase
from app.domain.models import Answer, ScoredChunk


class EvidenceMatcher:
    """Decides whether a chunk contains an evidence span. Caches tokenised chunk
    texts, since every chunk is checked against every span of a case."""

    def __init__(self, threshold: float = 0.8) -> None:
        if not 0 < threshold <= 1:
            raise ValueError("threshold must be in (0, 1]")
        self.threshold = threshold
        self._cache: dict[str, tuple[str, Counter[str]]] = {}

    def _prepare(self, text: str) -> tuple[str, Counter[str]]:
        hit = self._cache.get(text)
        if hit is None:
            tokens = normalize_answer(text)
            hit = (" " + " ".join(tokens) + " ", Counter(tokens))
            if len(self._cache) > 10_000:  # bounded: one run never needs more
                self._cache.clear()
            self._cache[text] = hit
        return hit

    def matches(self, span: str, chunk_text: str) -> bool:
        span_joined, span_counts = self._prepare(span)
        if not span_counts:
            return False
        chunk_joined, chunk_counts = self._prepare(chunk_text)
        if span_joined in chunk_joined:  # padded with spaces: whole-token match
            return True
        overlap = sum(min(n, chunk_counts[tok]) for tok, n in span_counts.items())
        return overlap / sum(span_counts.values()) >= self.threshold


def final_ranking(answer: Answer) -> list[ScoredChunk]:
    """What a user effectively sees: the reranked contexts first, then the rest of
    the retriever's candidates in their original order. Lets metrics at k > top_n
    still credit the reranker for what it promoted."""
    seen = {c.chunk.id for c in answer.contexts}
    return [*answer.contexts, *(c for c in answer.retrieved if c.chunk.id not in seen)]


def score_case(
    case: EvalCase,
    answer: Answer,
    k_values: Sequence[int],
    matcher: EvidenceMatcher,
) -> CaseResult:
    ranking = final_ranking(answer)
    spans = case.evidence
    # flags[i]: result i contains at least one span; first_hit[s]: best rank covering span s
    flags: list[bool] = []
    first_hit: dict[int, int] = {}
    for rank, item in enumerate(ranking, start=1):
        hit = False
        for s_idx, span in enumerate(spans):
            if matcher.matches(span, item.chunk.text):
                hit = True
                first_hit.setdefault(s_idx, rank)
        flags.append(hit)

    ids = [item.chunk.id for item in ranking]
    relevant_ids = {cid for cid, hit in zip(ids, flags, strict=True) if hit}
    metrics: dict[str, float] = {"mrr": reciprocal_rank(ids, relevant_ids)}
    evidence_found: dict[str, int] = {}
    for k in k_values:
        covered = sum(1 for rank in first_hit.values() if rank <= k)
        evidence_found[str(k)] = covered
        metrics[f"recall@{k}"] = covered / len(spans)
        metrics[f"precision@{k}"] = precision_at_k(ids, relevant_ids, k)
        metrics[f"hit@{k}"] = hit_rate_at_k(ids, relevant_ids, k)
        metrics[f"ndcg@{k}"] = ndcg_binary_at_k(flags, len(spans), k)

    # Reranker lift: MRR of the raw retriever order vs. the final order
    raw_ids = [item.chunk.id for item in answer.retrieved]
    raw_relevant = {
        item.chunk.id
        for item in answer.retrieved
        if any(matcher.matches(span, item.chunk.text) for span in spans)
    }
    metrics["mrr_before_rerank"] = reciprocal_rank(raw_ids, raw_relevant)

    if answer.answer is not None and case.reference_answer:
        metrics["answer_f1"] = token_f1(answer.answer, case.reference_answer)
        metrics["answer_em"] = exact_match(answer.answer, case.reference_answer)

    return CaseResult(
        case_id=case.id,
        question=case.question,
        relevant_ranks=[i for i, hit in enumerate(flags, start=1) if hit],
        evidence_found=evidence_found,
        metrics={k: round(v, 4) for k, v in metrics.items()},
        timings_ms=answer.timings_ms,
        answer=answer.answer,
        top_chunk=ranking[0].chunk.text[:400] if ranking else None,
    )


def aggregate_metrics(cases: Sequence[CaseResult]) -> dict[str, float]:
    """Mean of every metric over the cases that ran without error."""
    ok = [c for c in cases if c.error is None]
    names = sorted({name for c in ok for name in c.metrics})
    return {
        name: round(mean([c.metrics[name] for c in ok if name in c.metrics]), 4) for name in names
    }


def aggregate_latency(cases: Sequence[CaseResult]) -> dict[str, dict[str, float]]:
    stages = sorted({stage for c in cases if c.error is None for stage in c.timings_ms})
    out: dict[str, dict[str, float]] = {}
    for stage in stages:
        values = [c.timings_ms[stage] for c in cases if c.error is None and stage in c.timings_ms]
        out[stage] = {
            "mean": round(mean(values), 2),
            "p50": round(percentile(values, 50), 2),
            "p95": round(percentile(values, 95), 2),
        }
    return out
