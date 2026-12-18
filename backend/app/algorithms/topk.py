"""Top-k selection with a bounded min-heap.

Sorting all n scores costs O(n log n). Keeping only the best k in a min-heap of
size k costs O(n log k) time and O(k) memory, which matters when n = 1e6 vectors
and k = 10. For a dense numpy score vector we use ``argpartition`` (O(n)
average, introselect) followed by sorting only the k winners (O(k log k)).
"""

from __future__ import annotations

import heapq
from collections.abc import Callable, Iterable
from typing import TypeVar

import numpy as np

T = TypeVar("T")


def top_k(items: Iterable[T], k: int, key: Callable[[T], float]) -> list[T]:
    """Return the k items with the largest ``key`` in descending order.

    Streaming: works on any iterable, never holds more than k items.
    Ties keep first-seen order (the insertion counter breaks ties).
    """
    if k <= 0:
        return []
    heap: list[tuple[float, int, T]] = []  # min-heap on score
    for counter, item in enumerate(items):
        score = key(item)
        entry = (score, -counter, item)
        if len(heap) < k:
            heapq.heappush(heap, entry)
        elif entry[:2] > heap[0][:2]:
            heapq.heapreplace(heap, entry)  # pop smallest + push, O(log k)
    heap.sort(key=lambda e: (e[0], e[1]), reverse=True)
    return [item for _, _, item in heap]


def top_k_indices(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k largest values of a 1-D array, best first. O(n + k log k)."""
    n = scores.shape[0]
    if k <= 0 or n == 0:
        return np.empty(0, dtype=np.int64)
    if k >= n:
        return np.argsort(-scores, kind="stable")
    part = np.argpartition(-scores, k - 1)[:k]
    return part[np.argsort(-scores[part], kind="stable")]
