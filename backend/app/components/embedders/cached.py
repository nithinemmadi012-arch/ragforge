"""``CachedEmbedder``: Decorator pattern over any :class:`Embedder`.

Wraps an embedder with an LRU cache keyed by a SHA-256 of the text, so
re-ingesting a document or repeating a query never recomputes vectors. It
implements the same interface, so callers can't tell the difference
(Liskov substitution); this is why it is not a registered component itself.
"""

from __future__ import annotations

import hashlib
import threading
import weakref
from collections.abc import Sequence

import numpy as np

from app.algorithms.lru import LRUCache
from app.components.base import Embedder


class CachedEmbedder(Embedder):
    def __init__(self, inner: Embedder, capacity: int | None = None) -> None:
        if capacity is None:
            capacity = inner.settings.embedding_cache_size
        super().__init__(inner.params, settings=inner.settings, name=inner.name)
        self.inner = inner
        self._docs: LRUCache[str, np.ndarray] = LRUCache(capacity)
        self._queries: LRUCache[str, np.ndarray] = LRUCache(max(capacity // 10, 1))

    @staticmethod
    def _key(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    @property
    def dimension(self) -> int:
        return self.inner.dimension

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        keys = [self._key(t) for t in texts]
        out: list[np.ndarray | None] = [self._docs.get(k) for k in keys]
        missing = [i for i, v in enumerate(out) if v is None]
        if missing:
            fresh = self.inner.embed_documents([texts[i] for i in missing])
            for row, i in enumerate(missing):
                # copy: a view would keep the whole batch array alive in the cache
                vector = np.array(fresh[row], dtype=np.float32, copy=True)
                out[i] = vector
                self._docs.put(keys[i], vector)
        if not out:
            return np.zeros((0, self.dimension), dtype=np.float32)
        return np.stack(out).astype(np.float32)  # type: ignore[arg-type]

    def embed_query(self, text: str) -> np.ndarray:
        key = self._key(text)
        cached = self._queries.get(key)
        if cached is None:
            cached = self.inner.embed_query(text)
            self._queries.put(key, cached)
        return cached

    @property
    def stats(self) -> dict[str, float]:
        return {
            "documents_cached": len(self._docs),
            "document_hit_rate": self._docs.hit_rate,
            "queries_cached": len(self._queries),
            "query_hit_rate": self._queries.hit_rate,
        }


_wrappers: weakref.WeakKeyDictionary[Embedder, CachedEmbedder] = weakref.WeakKeyDictionary()
_lock = threading.Lock()


def with_cache(embedder: Embedder) -> Embedder:
    """Return the shared cached wrapper for an embedder instance (idempotent)."""
    if isinstance(embedder, CachedEmbedder):
        return embedder
    with _lock:
        wrapper = _wrappers.get(embedder)
        if wrapper is None:
            wrapper = _wrappers[embedder] = CachedEmbedder(embedder)
        return wrapper
