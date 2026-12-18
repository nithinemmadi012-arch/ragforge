"""Result-fusion and diversification algorithms.

* Reciprocal Rank Fusion (Cormack et al., 2009) merges ranked lists from
  retrievers whose scores are not comparable (BM25 vs cosine), using ranks only.
* Maximal Marginal Relevance (Carbonell & Goldstein, 1998) re-orders candidates
  to balance relevance with novelty, so the LLM context isn't 5 near-duplicates.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Hashable, Sequence
from typing import TypeVar

import numpy as np

H = TypeVar("H", bound=Hashable)


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[H]],
    k: int = 60,
    weights: Sequence[float] | None = None,
) -> list[tuple[H, float]]:
    """Fuse ranked lists of ids: ``score(d) = sum_i w_i / (k + rank_i(d))``.

    ``k`` damps the advantage of the very top ranks (60 is the paper's
    default). O(total list length + u log u) for u unique ids.
    """
    if weights is not None and len(weights) != len(rankings):
        raise ValueError("weights must match the number of rankings")
    scores: dict[H, float] = defaultdict(float)
    first_seen: dict[H, int] = {}
    order = 0
    for list_idx, ranking in enumerate(rankings):
        w = 1.0 if weights is None else weights[list_idx]
        for rank, item in enumerate(ranking, start=1):
            scores[item] += w / (k + rank)
            if item not in first_seen:
                first_seen[item] = order
                order += 1
    return sorted(scores.items(), key=lambda kv: (-kv[1], first_seen[kv[0]]))


def maximal_marginal_relevance(
    query_vec: np.ndarray,
    doc_vecs: np.ndarray,
    k: int,
    lambda_mult: float = 0.5,
) -> list[int]:
    """Greedy MMR selection over L2-normalised vectors.

    At each step pick ``argmax_d  lambda * sim(q, d) - (1 - lambda) * max_{s in S} sim(d, s)``.
    ``lambda_mult = 1`` is pure relevance, ``0`` is pure diversity.

    Complexity: O(k * n) after an O(n * d) similarity pass, because we keep a
    running "max similarity to the selected set" vector instead of recomputing it.
    """
    n = doc_vecs.shape[0]
    if n == 0 or k <= 0:
        return []
    if not 0.0 <= lambda_mult <= 1.0:
        raise ValueError("lambda_mult must be in [0, 1]")
    k = min(k, n)
    relevance = doc_vecs @ query_vec  # (n,)
    max_sim_to_selected = np.full(n, -np.inf)
    selected: list[int] = []
    available = np.ones(n, dtype=bool)
    for _ in range(k):
        redundancy = np.where(np.isfinite(max_sim_to_selected), max_sim_to_selected, 0.0)
        mmr = lambda_mult * relevance - (1 - lambda_mult) * redundancy
        mmr[~available] = -np.inf
        best = int(np.argmax(mmr))
        selected.append(best)
        available[best] = False
        max_sim_to_selected = np.maximum(max_sim_to_selected, doc_vecs @ doc_vecs[best])
    return selected
