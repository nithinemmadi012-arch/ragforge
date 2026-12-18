"""Local embedding models.

* ``SentenceTransformerEmbedder``: one class registered under several names
  (bge-small/base/m3, e5, MiniLM), each with its own model id and prefixes.
* ``HashingEmbedder``: dependency-free feature hashing. Not semantic, but
  deterministic and instant, which makes it ideal for tests and offline dev.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from app.components.base import Embedder
from app.components.registry import registry
from app.core.logging import get_logger
from app.core.model_cache import model_cache

log = get_logger(__name__)


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


# --------------------------------------------------------------------------- sentence-transformers


class STParams(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())
    model_name: str = Field(..., description="Hugging Face model id")
    query_prefix: str = ""
    document_prefix: str = ""
    batch_size: int = Field(32, ge=1, le=512)
    device: str = Field("auto", description="auto | cpu | cuda | mps")


_ST_REQ, _ST_TAGS = ("sentence_transformers",), ("local", "huggingface")
_BGE_QUERY = "Represent this sentence for searching relevant passages: "


@registry.register(
    "bge-small-en-v1.5",
    label="BGE small (384d)",
    description="BAAI/bge-small-en-v1.5: fast, strong English baseline.",
    defaults={"model_name": "BAAI/bge-small-en-v1.5", "query_prefix": _BGE_QUERY},
    demo_safe=True,
    requires=_ST_REQ,
    tags=_ST_TAGS,
)
@registry.register(
    "bge-base-en-v1.5",
    label="BGE base (768d)",
    description="BAAI/bge-base-en-v1.5: higher quality, ~3x slower than small.",
    defaults={"model_name": "BAAI/bge-base-en-v1.5", "query_prefix": _BGE_QUERY},
    requires=_ST_REQ,
    tags=_ST_TAGS,
)
@registry.register(
    "bge-m3",
    label="BGE-M3 (1024d, multilingual)",
    description="BAAI/bge-m3: multilingual, 8k context. GPU recommended.",
    defaults={"model_name": "BAAI/bge-m3"},
    gpu_recommended=True,
    requires=_ST_REQ,
    tags=_ST_TAGS,
)
@registry.register(
    "e5-base-v2",
    label="E5 base v2 (768d)",
    description="intfloat/e5-base-v2: needs 'query:'/'passage:' prefixes (preset).",
    defaults={
        "model_name": "intfloat/e5-base-v2",
        "query_prefix": "query: ",
        "document_prefix": "passage: ",
    },
    requires=_ST_REQ,
    tags=_ST_TAGS,
)
@registry.register(
    "all-MiniLM-L6-v2",
    label="MiniLM L6 (384d)",
    description="sentence-transformers/all-MiniLM-L6-v2: tiny and very fast.",
    defaults={"model_name": "sentence-transformers/all-MiniLM-L6-v2"},
    demo_safe=True,
    requires=_ST_REQ,
    tags=_ST_TAGS,
)
class SentenceTransformerEmbedder(Embedder):
    Params = STParams
    params: STParams

    def _model(self):
        p = self.params
        device = None if p.device == "auto" else p.device

        def load():
            from sentence_transformers import SentenceTransformer

            log.info("Loading embedding model %s (device=%s)", p.model_name, p.device)
            return SentenceTransformer(p.model_name, device=device)

        return model_cache.get_or_create(("st-embedder", p.model_name, p.device), load)

    @property
    def dimension(self) -> int:
        return int(self._model().get_sentence_embedding_dimension())

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        vectors = self._model().encode(
            list(texts),
            batch_size=self.params.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        prefix = self.params.document_prefix
        return self._encode([prefix + t for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode([self.params.query_prefix + text])[0]


# --------------------------------------------------------------------------- hashing


class HashingParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dimension: int = Field(384, ge=16, le=4096)
    ngram_range: tuple[int, int] = Field((1, 2), description="word n-grams to hash")


_WORD_RE = re.compile(r"[a-z0-9]+")


@registry.register(
    "hashing",
    label="Hashing (test/offline)",
    description="Feature-hashing of word n-grams. No model download, not semantic. "
    "Use it for tests or when no ML stack is installed.",
    demo_safe=True,
    tags=("offline", "test"),
)
class HashingEmbedder(Embedder):
    Params = HashingParams
    params: HashingParams

    @property
    def dimension(self) -> int:
        return self.params.dimension

    def _vector(self, text: str) -> np.ndarray:
        dim = self.params.dimension
        lo, hi = self.params.ngram_range
        vec = np.zeros(dim, dtype=np.float32)
        words = _WORD_RE.findall(text.lower())
        for n in range(lo, hi + 1):
            for i in range(len(words) - n + 1):
                gram = " ".join(words[i : i + n])
                digest = hashlib.blake2b(gram.encode(), digest_size=8).digest()
                h = int.from_bytes(digest, "little")
                sign = 1.0 if (h >> 63) & 1 else -1.0  # signed hashing reduces collision bias
                vec[h % dim] += sign
        return vec

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        return l2_normalize(np.stack([self._vector(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return l2_normalize(self._vector(text)[None, :])[0]
