"""Embedders served over HTTP: Ollama locally; OpenAI-compatible, Jina and Cohere APIs."""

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
    """Template Method: lazy dimension probe, batching and normalisation live here;
    subclasses only make the HTTP call in ``_embed_batch``. ``query=True`` lets
    asymmetric models (Jina, Cohere) embed questions and passages differently."""

    _dim: int | None = None
    _dim_lock = threading.Lock()

    def _embed_batch(self, texts: list[str], *, query: bool = False) -> list[list[float]]:
        raise NotImplementedError

    def _post(self, provider: str, url: str, payload: dict, api_key: str | None) -> dict:
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        try:
            resp = httpx.post(url, json=payload, headers=headers, timeout=120)
            resp.raise_for_status()
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text[:300]
            raise ExternalServiceError(
                f"{provider} embedding call failed ({exc.response.status_code}): {detail}"
            ) from exc
        except httpx.HTTPError as exc:
            raise ExternalServiceError(f"{provider} embedding call failed: {exc}") from exc
        return resp.json()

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
        rows = self._embed_batch([prefix + text], query=True)
        return l2_normalize(np.asarray(rows, dtype=np.float32))[0]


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

    def _embed_batch(self, texts: list[str], *, query: bool = False) -> list[list[float]]:
        url = f"{self.settings.ollama_base_url.rstrip('/')}/api/embed"
        data = self._post("Ollama", url, {"model": self.params.model, "input": texts}, None)
        return data["embeddings"]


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

    def _embed_batch(self, texts: list[str], *, query: bool = False) -> list[list[float]]:
        url = f"{self.settings.openai_base_url.rstrip('/')}/embeddings"
        payload = {"model": self.params.model, "input": texts}
        data = self._post("OpenAI", url, payload, self.settings.secret("openai_api_key"))
        return [d["embedding"] for d in sorted(data["data"], key=lambda d: d["index"])]


class JinaEmbedParams(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())
    model: str = Field(
        "jina-embeddings-v3", description="e.g. jina-embeddings-v3, jina-embeddings-v4"
    )
    dimensions: int | None = Field(
        None, ge=32, le=2048, description="Matryoshka truncation; empty = model default (1024)"
    )
    batch_size: int = Field(64, ge=1, le=512)


@registry.register(
    "jina-embed",
    label="Jina embeddings v3 (API)",
    description="jina-embeddings-v3: multilingual, 8k context, separate query/passage modes.",
    secrets=("jina_api_key",),
    demo_safe=True,
    tags=("api",),
)
class JinaEmbedder(_RemoteEmbedder):
    Params = JinaEmbedParams
    params: JinaEmbedParams

    def _embed_batch(self, texts: list[str], *, query: bool = False) -> list[list[float]]:
        payload: dict = {
            "model": self.params.model,
            "input": texts,
            "task": "retrieval.query" if query else "retrieval.passage",
            "normalized": True,
        }
        if self.params.dimensions:
            payload["dimensions"] = self.params.dimensions
        url = f"{self.settings.jina_base_url.rstrip('/')}/embeddings"
        data = self._post("Jina", url, payload, self.settings.secret("jina_api_key"))
        return [d["embedding"] for d in sorted(data["data"], key=lambda d: d["index"])]


class CohereEmbedParams(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())
    model: str = Field("embed-v4.0", description="e.g. embed-v4.0, embed-english-v3.0")
    output_dimension: int | None = Field(
        None, description="embed-v4.0 only: 256, 512, 1024 or 1536 (default)"
    )
    batch_size: int = Field(96, ge=1, le=96, description="Cohere accepts at most 96 texts a call")


@registry.register(
    "cohere-embed",
    label="Cohere Embed v4 (API)",
    description="Cohere embed-v4.0: strong multilingual retrieval embeddings, query/document modes.",
    secrets=("cohere_api_key",),
    demo_safe=True,
    tags=("api",),
)
class CohereEmbedder(_RemoteEmbedder):
    Params = CohereEmbedParams
    params: CohereEmbedParams

    def _embed_batch(self, texts: list[str], *, query: bool = False) -> list[list[float]]:
        payload: dict = {
            "model": self.params.model,
            "texts": texts,
            "input_type": "search_query" if query else "search_document",
            "embedding_types": ["float"],
        }
        if self.params.output_dimension:
            payload["output_dimension"] = self.params.output_dimension
        url = f"{self.settings.cohere_base_url.rstrip('/')}/v2/embed"
        data = self._post("Cohere", url, payload, self.settings.secret("cohere_api_key"))
        return data["embeddings"]["float"]
