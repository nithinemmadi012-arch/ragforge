"""Process-wide cache for heavy objects (ML models, SDK clients).

Generalised from IDC_IDP's ``classifiers/model_registry.py``: a thread-safe,
lazily-populated Flyweight using *double-checked locking*, so concurrent
requests never load the same multi-GB model twice.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Hashable
from typing import Any, TypeVar

T = TypeVar("T")


class ModelCache:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._key_locks: dict[Hashable, threading.Lock] = {}
        self._instances: dict[Hashable, Any] = {}

    def get_or_create(self, key: Hashable, factory: Callable[[], T]) -> T:
        # Fast path: no locking once the object exists.
        if key in self._instances:
            return self._instances[key]
        # One lock per key, so loading model A doesn't block loading model B.
        with self._lock:
            key_lock = self._key_locks.setdefault(key, threading.Lock())
        with key_lock:
            if key not in self._instances:  # double-checked
                self._instances[key] = factory()
        return self._instances[key]

    def evict(self, key: Hashable) -> None:
        with self._lock:
            self._instances.pop(key, None)
            self._key_locks.pop(key, None)

    def clear(self) -> None:
        with self._lock:
            self._instances.clear()
            self._key_locks.clear()

    def __contains__(self, key: Hashable) -> bool:
        return key in self._instances

    def __len__(self) -> int:
        return len(self._instances)


#: Shared instance used by components that load models.
model_cache = ModelCache()
