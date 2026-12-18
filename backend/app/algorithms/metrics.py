"""Information-retrieval metrics, implemented from their definitions.

``retrieved`` is a ranked list of ids (best first); ``relevant`` is the set of
ground-truth ids, or a dict id -> graded relevance for nDCG.
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Mapping, Sequence, Set


def precision_at_k(retrieved: Sequence[Hashable], relevant: Set[Hashable], k: int) -> float:
    if k <= 0:
        return 0.0
    top = retrieved[:k]
    return sum(1 for d in top if d in relevant) / k


def recall_at_k(retrieved: Sequence[Hashable], relevant: Set[Hashable], k: int) -> float:
    if not relevant:
        return 0.0
    return sum(1 for d in retrieved[:k] if d in relevant) / len(relevant)


def hit_rate_at_k(retrieved: Sequence[Hashable], relevant: Set[Hashable], k: int) -> float:
    return 1.0 if any(d in relevant for d in retrieved[:k]) else 0.0


def reciprocal_rank(retrieved: Sequence[Hashable], relevant: Set[Hashable]) -> float:
    """1 / rank of the first relevant result (0 if none). Averaged over queries = MRR."""
    for rank, doc in enumerate(retrieved, start=1):
        if doc in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    retrieved: Sequence[Hashable], relevance: Mapping[Hashable, float] | Set[Hashable], k: int
) -> float:
    """Normalised Discounted Cumulative Gain with gain ``2^rel - 1`` and a
    ``log2(rank + 1)`` discount. Binary relevance when a set is given."""
    if k <= 0:
        return 0.0
    grades: Mapping[Hashable, float] = (
        relevance if isinstance(relevance, Mapping) else dict.fromkeys(relevance, 1.0)
    )

    def dcg(gains: Sequence[float]) -> float:
        return sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(gains))

    actual = dcg([grades.get(d, 0.0) for d in retrieved[:k]])
    ideal = dcg(sorted(grades.values(), reverse=True)[:k])
    return actual / ideal if ideal > 0 else 0.0


def ndcg_binary_at_k(flags: Sequence[bool], n_relevant: int, k: int) -> float:
    """Binary nDCG when relevance is judged per result (``flags[i]`` = result i
    is relevant) and the number of relevant items is known separately.

    Used by evaluation, where relevance comes from evidence matching rather than
    a fixed id set: the ideal ranking puts ``min(k, n_relevant)`` hits first.
    """
    if k <= 0 or n_relevant <= 0:
        return 0.0
    actual = sum(1 / math.log2(i + 2) for i, hit in enumerate(flags[:k]) if hit)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, n_relevant)))
    return min(actual / ideal, 1.0)


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile (``q`` in 0..100), like ``numpy.percentile``.

    O(n log n) for the sort. Used for latency p50/p95.
    """
    if not values:
        return 0.0
    if not 0 <= q <= 100:
        raise ValueError("q must be between 0 and 100")
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q / 100
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(ordered[lo])
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


# --------------------------------------------------------------------------- answer quality

_ARTICLES = frozenset({"a", "an", "the"})


def normalize_answer(text: str) -> list[str]:
    """SQuAD-style normalisation: lowercase, drop punctuation and articles, split
    on whitespace. Unicode-aware, so currency symbols and digits survive as tokens."""
    cleaned = "".join(ch if ch.isalnum() or ch.isspace() else " " for ch in text.lower())
    return [tok for tok in cleaned.split() if tok not in _ARTICLES]


def exact_match(prediction: str, reference: str) -> float:
    return 1.0 if normalize_answer(prediction) == normalize_answer(reference) else 0.0


def token_f1(prediction: str, reference: str) -> float:
    """Harmonic mean of token precision and recall (multiset overlap, as in SQuAD)."""
    pred = normalize_answer(prediction)
    ref = normalize_answer(reference)
    if not pred or not ref:
        return 1.0 if pred == ref else 0.0
    remaining: dict[str, int] = {}
    for tok in ref:
        remaining[tok] = remaining.get(tok, 0) + 1
    common = 0
    for tok in pred:
        if remaining.get(tok, 0) > 0:
            remaining[tok] -= 1
            common += 1
    if common == 0:
        return 0.0
    precision = common / len(pred)
    recall = common / len(ref)
    return 2 * precision * recall / (precision + recall)
