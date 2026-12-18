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


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0
