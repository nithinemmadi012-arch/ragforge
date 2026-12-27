"""Cloud deployment pieces: API embedders, semantic chunker embedder choice,
the 'cloud' deploy profile, Postgres URL handling and the Supabase archive.
HTTP calls are faked with monkeypatch, so nothing leaves the machine."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from pydantic import SecretStr

from app.components.registry import registry
from app.core.config import DeployProfile, Settings, libpq_url, sqlalchemy_postgres_url
from app.core.exceptions import ComponentUnavailableError, ExternalServiceError
from app.infra.archive import NullArchive, SupabaseArchive, build_archive
from app.infra.storage import UploadStorage


class FakeResponse:
    def __init__(self, payload: Any = None, status: int = 200, text: str = "") -> None:
        self._payload = payload
        self.status_code = status
        self.text = text

    def json(self) -> Any:
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            request = httpx.Request("POST", "https://example.test")
            raise httpx.HTTPStatusError(
                "error", request=request, response=httpx.Response(self.status_code, text=self.text)
            )


def _with(settings: Settings, **updates: Any) -> Settings:
    return settings.model_copy(update=updates)


# --------------------------------------------------------------------------- embedders


def test_jina_embedder_uses_query_and_passage_tasks(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []

    def fake_post(url: str, json: dict, headers: dict, timeout: float) -> FakeResponse:
        calls.append({"url": url, "json": json, "headers": headers})
        # reversed order on purpose: results must be re-sorted by index
        data = [
            {"index": i, "embedding": [float(i + 1), 0.0, 0.0]} for i in range(len(json["input"]))
        ]
        return FakeResponse({"data": list(reversed(data))})

    monkeypatch.setattr(httpx, "post", fake_post)
    s = _with(settings, jina_api_key=SecretStr("jina-test"))
    emb = registry.embedder("jina-embed", settings=s, cache=False)

    docs = emb.embed_documents(["a", "b"])
    query = emb.embed_query("q")

    assert docs.shape == (2, 3) and np.allclose(np.linalg.norm(docs, axis=1), 1.0)
    assert calls[0]["json"]["task"] == "retrieval.passage"
    assert calls[-1]["json"]["task"] == "retrieval.query"
    assert calls[0]["url"].endswith("/embeddings")
    assert calls[0]["headers"]["Authorization"] == "Bearer jina-test"
    assert query.shape == (3,)


def test_cohere_embedder_input_types_and_errors(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str] = []

    def fake_post(url: str, json: dict, headers: dict, timeout: float) -> FakeResponse:
        seen.append(json["input_type"])
        assert url.endswith("/v2/embed") and json["embedding_types"] == ["float"]
        return FakeResponse({"embeddings": {"float": [[0.0, 2.0] for _ in json["texts"]]}})

    monkeypatch.setattr(httpx, "post", fake_post)
    s = _with(settings, cohere_api_key=SecretStr("co-test"))
    emb = registry.embedder("cohere-embed", settings=s, cache=False)
    assert emb.embed_documents(["x"]).tolist() == [[0.0, 1.0]]
    emb.embed_query("y")
    assert seen == ["search_document", "search_query"]

    monkeypatch.setattr(
        httpx, "post", lambda *a, **k: FakeResponse(status=429, text="rate limited")
    )
    with pytest.raises(ExternalServiceError, match="429"):
        emb.embed_documents(["z"])


def test_api_embedders_need_their_keys(settings: Settings) -> None:
    catalogue = {c["name"]: c for c in registry.catalogue(settings)["embedder"]}
    assert "RAGFORGE_JINA_API_KEY" in catalogue["jina-embed"]["unavailable_reason"]
    assert "RAGFORGE_COHERE_API_KEY" in catalogue["cohere-embed"]["unavailable_reason"]


# --------------------------------------------------------------------------- semantic chunker


def test_semantic_chunker_pinned_embedder(settings: Settings) -> None:
    pinned = registry.chunker("semantic", {"embedder": "hashing"}, settings=settings, cache=False)
    assert pinned._embedder_name() == "hashing"  # type: ignore[attr-defined]


def test_semantic_chunker_without_any_embedder(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    local = registry.spec("embedder", "bge-small-en-v1.5")
    monkeypatch.setattr(type(local), "missing_modules", lambda self: list(self.requires))
    chunker = registry.chunker("semantic", settings=settings, cache=False)
    with pytest.raises(ComponentUnavailableError, match="JINA"):
        chunker._embedder_name()  # type: ignore[attr-defined]


def test_semantic_chunker_falls_back_to_api_embedder(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    s = _with(settings, deploy_profile=DeployProfile.CLOUD, jina_api_key=SecretStr("k"))
    local = registry.spec("embedder", "bge-small-en-v1.5")
    monkeypatch.setattr(type(local), "missing_modules", lambda self: list(self.requires))
    chunker = registry.chunker("semantic", settings=s, cache=False)
    assert chunker._embedder_name() == "jina-embed"  # type: ignore[attr-defined]


# --------------------------------------------------------------------------- cloud profile


def test_cloud_profile_explains_local_only_components(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    s = _with(settings, deploy_profile=DeployProfile.CLOUD)
    assert "Ollama" in (registry.spec("llm", "ollama").unavailable_reason(s) or "")
    assert "Ollama" in (registry.spec("embedder", "ollama-embed").unavailable_reason(s) or "")

    spec = registry.spec("embedder", "bge-small-en-v1.5")
    monkeypatch.setattr(type(spec), "missing_modules", lambda self: list(self.requires))
    assert "Runs locally" in (spec.unavailable_reason(s) or "")
    assert "Missing python package" in (spec.unavailable_reason(settings) or "")
    # Pure-Python components stay available
    assert registry.spec("retriever", "bm25").unavailable_reason(s) is None


def test_cloud_qdrant_needs_a_remote_url(settings: Settings) -> None:
    pytest.importorskip("qdrant_client")
    spec = registry.spec("vector_store", "qdrant")
    cloud = _with(settings, deploy_profile=DeployProfile.CLOUD)
    assert "QDRANT_URL" in (spec.unavailable_reason(cloud) or "")
    assert spec.unavailable_reason(_with(cloud, qdrant_url="https://x.cloud.qdrant.io")) is None
    assert spec.unavailable_reason(settings) is None  # local Docker Qdrant is fine


def test_pgvector_reports_missing_postgres(settings: Settings) -> None:
    reason = registry.spec("vector_store", "pgvector").unavailable_reason(settings)
    assert reason is not None and ("PGVECTOR_URL" in reason or "psycopg" in reason)


# --------------------------------------------------------------------------- Postgres URLs


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("postgresql://u:p@h:5432/db", "postgresql+psycopg://u:p@h:5432/db"),
        ("postgres://u:p@h/db", "postgresql+psycopg://u:p@h/db"),
        ("postgresql+psycopg://u@h/db", "postgresql+psycopg://u@h/db"),
        ("sqlite:///x.db", "sqlite:///x.db"),
    ],
)
def test_sqlalchemy_postgres_url(raw: str, expected: str) -> None:
    assert sqlalchemy_postgres_url(raw) == expected


def test_pgvector_url_resolution(settings: Settings) -> None:
    assert settings.resolved_pgvector_url is None  # SQLite default
    pg = _with(settings, database_url="postgresql://u:p@db.example:6543/postgres")
    assert pg.resolved_database_url.startswith("postgresql+psycopg://")
    assert pg.resolved_pgvector_url == "postgresql://u:p@db.example:6543/postgres"
    own = _with(pg, pgvector_url=SecretStr("postgres://v@vec/db"))
    assert own.resolved_pgvector_url == "postgresql://v@vec/db"
    assert libpq_url("postgresql+psycopg://a@b/c") == "postgresql://a@b/c"


# --------------------------------------------------------------------------- archive


class RecordingArchive:
    enabled = True

    def __init__(self) -> None:
        self.puts: list[str] = []
        self.deleted: list[str] = []
        self.prefixes: list[str] = []

    def put(self, key: str, data: bytes, content_type: str) -> None:
        self.puts.append(key)

    def delete(self, keys: list[str]) -> None:
        self.deleted.extend(keys)

    def delete_prefix(self, prefix: str) -> None:
        self.prefixes.append(prefix)


def test_storage_archives_only_kept_files(tmp_path: Path) -> None:
    archive = RecordingArchive()
    storage = UploadStorage(tmp_path, 1_000_000, archive=archive)
    kept, _ = storage.save(b"hello", "a.txt", folder="col1", file_id="doc1", keep=True)
    storage.save(b"temp", "b.txt", folder="tmp1", file_id="input")
    assert archive.puts == ["col1/doc1.txt"]

    storage.delete_file(kept, folder="col1")
    assert not kept.exists() and archive.deleted == ["col1/doc1.txt"]
    storage.delete_folder("tmp1")
    storage.delete_folder("col1", archived=True)
    assert archive.prefixes == ["col1"]


def test_build_archive_needs_url_and_key(settings: Settings) -> None:
    assert isinstance(build_archive(settings), NullArchive)
    s = _with(
        settings,
        supabase_url="https://x.supabase.co",
        supabase_service_key=SecretStr("sb_secret_1"),
    )
    archive = build_archive(s)
    assert isinstance(archive, SupabaseArchive)
    assert archive.headers == {"apikey": "sb_secret_1"}  # new keys: no Bearer header
    legacy = SupabaseArchive("https://x.supabase.co/", "eyJhbGciOi", "b")
    assert legacy.headers["Authorization"] == "Bearer eyJhbGciOi"
    assert legacy.base == "https://x.supabase.co/storage/v1"


def test_supabase_archive_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str, Any]] = []
    listing = [[{"name": "d1.pdf"}, {"name": "d2.pdf"}], []]

    def fake_request(method: str, url: str, **kw: Any) -> FakeResponse:
        calls.append((method, url.split("/storage/v1")[1], kw.get("json")))
        if method == "GET":
            return FakeResponse(status=404, text="Bucket not found")
        if "/object/list/" in url:
            return FakeResponse(listing.pop(0))
        return FakeResponse({})

    monkeypatch.setattr(httpx, "request", fake_request)
    archive = SupabaseArchive("https://x.supabase.co", "sb_secret_1", "uploads")
    archive.put("col/d1.pdf", b"%PDF", "application/pdf")
    archive.delete_prefix("col")

    paths = [(m, p) for m, p, _ in calls]
    assert ("POST", "/bucket") in paths  # bucket created once
    assert ("POST", "/object/uploads/col/d1.pdf") in paths
    deletes = [j for m, _, j in calls if m == "DELETE"]
    assert deletes == [{"prefixes": ["col/d1.pdf", "col/d2.pdf"]}]


def test_supabase_archive_failures_are_not_fatal(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*a: Any, **k: Any) -> FakeResponse:
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(httpx, "request", broken)
    archive = SupabaseArchive("https://x.supabase.co", "k", "uploads")
    archive.put("a/b.pdf", b"x", "application/pdf")  # logged, not raised
    archive.delete(["a/b.pdf"])
    archive.delete_prefix("a")


# --------------------------------------------------------------------------- Groq


def test_groq_reasoning_models_get_reasoning_settings(settings: Settings) -> None:
    from app.domain.models import ChatMessage

    s = _with(settings, groq_api_key=SecretStr("gsk_test"))
    msgs = [ChatMessage(role="user", content="hi")]
    default = registry.llm("groq", settings=s, cache=False)
    payload = default._payload(msgs, False)  # type: ignore[attr-defined]
    assert payload["model"] == "openai/gpt-oss-120b"
    assert payload["reasoning_effort"] == "low" and payload["include_reasoning"] is False
    assert payload["max_tokens"] == 2048

    qwen = registry.llm("groq", {"model": "qwen/qwen3.8-27b"}, settings=s, cache=False)
    assert qwen._payload(msgs, True)["reasoning_format"] == "hidden"  # type: ignore[attr-defined]
    other = registry.llm("groq", {"model": "some/other-model"}, settings=s, cache=False)
    assert "reasoning_effort" not in other._payload(msgs, False)  # type: ignore[attr-defined]


def test_groq_normalises_gpt_oss_citation_brackets(settings: Settings) -> None:
    s = _with(settings, groq_api_key=SecretStr("gsk_test"))
    llm = registry.llm("groq", settings=s, cache=False)
    assert llm._clean("Total is 5 \u30101\u3011 and \u30102\u3011") == "Total is 5 [1] and [2]"  # type: ignore[attr-defined]
    assert llm._clean("24\u202fmonths") == "24 months"  # type: ignore[attr-defined]


# --------------------------------------------------------------------------- rrf ensemble


def test_rrf_ensemble_auto_uses_rerankers_the_host_can_run(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On the hosted demo the local cross-encoder is missing: 'auto' must skip it."""
    spec = registry.spec("reranker", "cross-encoder-minilm")
    monkeypatch.setattr(type(spec), "missing_modules", lambda self: list(self.requires))
    s = _with(settings, jina_api_key=SecretStr("j"), cohere_api_key=SecretStr("c"))
    ensemble = registry.reranker("rrf-ensemble", settings=s, cache=False)
    assert ensemble._children() == ["jina-rerank", "cohere-rerank"]  # type: ignore[attr-defined]

    pinned = registry.reranker(
        "rrf-ensemble", {"rerankers": ["mmr", "auto"]}, settings=s, cache=False
    )
    assert pinned._children() == ["mmr", "jina-rerank", "cohere-rerank"]  # type: ignore[attr-defined]

    bare = _with(settings, jina_api_key=None, cohere_api_key=None)
    with pytest.raises(ComponentUnavailableError, match="no reranker"):
        registry.reranker("rrf-ensemble", settings=bare, cache=False)._children()  # type: ignore[attr-defined]


def test_cloud_hides_the_in_memory_store_and_explains_api_packages(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    cloud = _with(settings, deploy_profile=DeployProfile.CLOUD)
    in_memory = registry.spec("vector_store", "in-memory")
    assert in_memory.unavailable_reason(settings) is None
    assert "pgvector" in (in_memory.unavailable_reason(cloud) or "")

    llamaparse = registry.spec("parser", "llamaparse")
    monkeypatch.setattr(type(llamaparse), "missing_modules", lambda self: list(self.requires))
    assert "API key" in (llamaparse.unavailable_reason(cloud) or "")
