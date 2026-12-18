"""Okapi BM25 over an inverted index, written from scratch.

Index layout
------------
``postings: dict[term, list[(doc_idx, term_freq)]]``: classic inverted index.
Scoring a query only touches the posting lists of its terms, so a query costs
O(sum of posting-list lengths), not O(N * |vocab|).

Score
-----
    score(D, Q) = sum_{t in Q} IDF(t) * tf(t,D) * (k1 + 1)
                               / (tf(t,D) + k1 * (1 - b + b * |D| / avgdl))
    IDF(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))      # always >= 0
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence

import numpy as np

from app.algorithms.topk import top_k_indices

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.\-/][a-z0-9]+)*")
# Small English stop-word list: enough to stop "the"/"of" dominating BM25.
STOP_WORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "for",
        "from",
        "has",
        "have",
        "he",
        "her",
        "his",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "our",
        "she",
        "so",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "to",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "will",
        "with",
        "you",
        "your",
    ]
)


def tokenize(text: str, stop_words: frozenset[str] = STOP_WORDS) -> list[str]:
    """Lower-case alphanumeric tokens. Keeps things like 'inv-00987' or '12.50'
    together, which matters for invoices, IDs and amounts."""
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in stop_words]


class BM25Index:
    def __init__(
        self, k1: float = 1.5, b: float = 0.75, tokenizer: Callable[[str], list[str]] = tokenize
    ) -> None:
        if k1 < 0 or not 0 <= b <= 1:
            raise ValueError("require k1 >= 0 and 0 <= b <= 1")
        self.k1, self.b = k1, b
        self.tokenizer = tokenizer
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.doc_lengths: list[int] = []
        self.idf: dict[str, float] = {}
        self.avgdl = 0.0

    @property
    def size(self) -> int:
        return len(self.doc_lengths)

    def fit(self, documents: Sequence[str]) -> BM25Index:
        """Build the index. O(total tokens)."""
        self.postings = defaultdict(list)
        self.doc_lengths = []
        for doc_idx, text in enumerate(documents):
            tokens = self.tokenizer(text)
            self.doc_lengths.append(len(tokens))
            for term, freq in Counter(tokens).items():
                self.postings[term].append((doc_idx, freq))
        n = len(self.doc_lengths)
        self.avgdl = (sum(self.doc_lengths) / n) if n else 0.0
        self.idf = {
            term: math.log(1 + (n - len(plist) + 0.5) / (len(plist) + 0.5))
            for term, plist in self.postings.items()
        }
        return self

    def scores(self, query: str) -> np.ndarray:
        """BM25 score of every document for the query (dense vector, length N)."""
        out = np.zeros(self.size, dtype=np.float64)
        if not self.size or self.avgdl == 0:
            return out
        k1, b = self.k1, self.b
        lengths = self.doc_lengths
        for term in set(self.tokenizer(query)):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for doc_idx, tf in self.postings[term]:
                norm = k1 * (1 - b + b * lengths[doc_idx] / self.avgdl)
                out[doc_idx] += idf * tf * (k1 + 1) / (tf + norm)
        return out

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        """Top-k (doc_idx, score) pairs with score > 0, best first."""
        scores = self.scores(query)
        return [(int(i), float(scores[i])) for i in top_k_indices(scores, k) if scores[i] > 0]
