"""Embedders served over HTTP (Ollama locally, or OpenAI-compatible APIs)."""

from __future__ import annotations

import threading
from collections.abc import Sequence

import httpx
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from app.components.base import Embedder
from app.components.embedders.local import l2_normalize
from app.components.registry import registry
from app.core.exceptions import ExternalServiceError


class _RemoteEmbedder(Embedder):
    """Shared logic: lazy dimension probe + batching."""

    _dim: int | None = None
    _dim_lock = threading.Lock()

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError

    @property
    def dimension(self) -> int:
        if self._dim is None:
            with self._dim_lock:
                if self._dim is None:
                    self._dim = len(self._embed_batch(["dimension probe"])[0])
        return self._dim

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        size = getattr(self.params, "batch_size", 64)
        rows: list[list[float]] = []
        for start in range(0, len(texts), size):
            rows.extend(self._embed_batch(list(texts[start : start + size])))
        return l2_normalize(np.asarray(rows, dtype=np.float32))

    def embed_query(self, text: str) -> np.ndarray:
        prefix = getattr(self.params, "query_prefix", "")
        return l2_normalize(np.asarray(self._embed_batch([prefix + text]), dtype=np.float32))[0]


class OllamaEmbedParams(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())
    model: str = "nomic-embed-text"
    query_prefix: str = "search_query: "
    batch_size: int = Field(32, ge=1, le=256)


@registry.register(
    "ollama-embed",
    label="Ollama embeddings",
    description="Any embedding model pulled into Ollama (default nomic-embed-text, 768d).",
    tags=("local", "ollama"),
)
class OllamaEmbedder(_RemoteEmbedder):
    Params = OllamaEmbedParams
    params: OllamaEmbedParams

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        url = f"{self.settings.ollama_base_url.rstrip('/')}/api/embed"
        try:
            resp = httpx.post(url, json={"model": self.params.model, "input": texts}, timeout=120)
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise ExternalServiceError(f"Ollama embedding call failed: {exc}") from exc
        return resp.json()["embeddings"]


class OpenAIEmbedParams(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())
    model: str = "text-embedding-3-small"
    batch_size: int = Field(128, ge=1, le=2048)


@registry.register(
    "openai-embed",
    label="OpenAI embeddings",
    description="text-embedding-3-small/large via any OpenAI-compatible endpoint.",
    secrets=("openai_api_key",),
    tags=("api",),
)
class OpenAIEmbedder(_RemoteEmbedder):
    Params = OpenAIEmbedParams
    params: OpenAIEmbedParams

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        url = f"{self.settings.openai_base_url.rstrip('/')}/embeddings"
        headers = {"Authorization": f"Bearer {self.settings.secret('openai_api_key')}"}
        try:
            resp = httpx.post(
                url, headers=headers, timeout=60, json={"model": self.params.model, "input": texts}
            )
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise ExternalServiceError(f"OpenAI embedding call failed: {exc}") from exc
        data = sorted(resp.json()["data"], key=lambda d: d["index"])
        return [d["embedding"] for d in data]
