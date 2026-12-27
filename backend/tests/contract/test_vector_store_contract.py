"""Liskov substitution, enforced: every VectorStore implementation must pass the
same behavioural suite. New backends are added to STORES and run automatically;
those whose package / service is unavailable are skipped."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from pydantic import SecretStr

from app.components.registry import registry
from app.core.config import Settings
from app.core.exceptions import ComponentUnavailableError
from app.domain.models import Chunk

# (registry name, params). Embedded/in-process backends run everywhere; the
# service-backed ones run under `pytest -m integration` with docker compose up.
STORES = [
    pytest.param(("in-memory", {}), id="in-memory"),
    pytest.param(("qdrant", {"location": ":memory:"}), id="qdrant-embedded"),
    # batch_size=2 exercises batched upserts and keyset pagination in iter_chunks
    pytest.param(("pgvector", {"batch_size": 2}), id="pgvector"),
    pytest.param(("qdrant", {}), id="qdrant-server", marks=pytest.mark.integration),
    pytest.param(("milvus", {}), id="milvus", marks=pytest.mark.integration),
    pytest.param(("weaviate", {}), id="weaviate", marks=pytest.mark.integration),
    pytest.param(("pinecone", {}), id="pinecone", marks=pytest.mark.integration),
]
DIM = 8


@pytest.fixture(scope="session")
def pg_url(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    """RAGFORGE_TEST_PGVECTOR_URL if set, else an embedded Postgres from ``pgserver``."""
    if url := os.environ.get("RAGFORGE_TEST_PGVECTOR_URL"):
        yield url
        return
    pgserver = pytest.importorskip("pgserver", reason="pip install pgserver to test pgvector")
    pytest.importorskip("psycopg")
    data_dir: Path = tmp_path_factory.mktemp("pgdata")
    server = pgserver.get_server(str(data_dir), cleanup_mode="stop")
    yield server.get_uri()
    server.cleanup()


@pytest.fixture(params=STORES)
def store(request: pytest.FixtureRequest, settings: Settings):  # type: ignore[no-untyped-def]
    name, params = request.param
    if name == "pgvector":
        settings = settings.model_copy(
            update={"pgvector_url": SecretStr(request.getfixturevalue("pg_url"))}
        )
    try:
        s = registry.vector_store(name, params, settings=settings, cache=False)
    except ComponentUnavailableError as exc:
        pytest.skip(str(exc))
    index = "rf_contract_test"
    s.drop_index(index)
    s.create_index(index, DIM)
    yield s, index
    s.drop_index(index)


def _data(n: int, doc: str = "doc1", seed: int = 0) -> tuple[list[Chunk], np.ndarray]:
    rng = np.random.default_rng(seed)
    vecs = rng.normal(size=(n, DIM)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    chunks = [Chunk(document_id=doc, text=f"{doc} chunk {i}", index=i, page=1) for i in range(n)]
    return chunks, vecs


def test_create_is_idempotent(store) -> None:  # type: ignore[no-untyped-def]
    s, index = store
    s.create_index(index, DIM)
    assert s.index_exists(index)
    assert not s.index_exists("rf_missing_index")


def test_upsert_count_and_exact_search(store) -> None:  # type: ignore[no-untyped-def]
    s, index = store
    chunks, vecs = _data(20)
    s.upsert(index, chunks, vecs)
    assert s.count(index) == 20
    hits = s.search(index, vecs[7], k=3)
    assert len(hits) == 3
    assert hits[0].chunk.id == chunks[7].id
    assert hits[0].score == pytest.approx(1.0, abs=1e-4)
    assert hits[0].score >= hits[1].score >= hits[2].score
    assert hits[0].chunk.text == chunks[7].text and hits[0].chunk.page == 1


def test_upsert_same_id_replaces(store) -> None:  # type: ignore[no-untyped-def]
    s, index = store
    chunks, vecs = _data(3)
    s.upsert(index, chunks, vecs)
    updated = chunks[0].model_copy(update={"text": "updated"})
    s.upsert(index, [updated], vecs[:1])
    assert s.count(index) == 3
    assert s.search(index, vecs[0], 1)[0].chunk.text == "updated"


def test_delete_document_and_iter(store) -> None:  # type: ignore[no-untyped-def]
    s, index = store
    a_chunks, a_vecs = _data(4, "docA", 1)
    b_chunks, b_vecs = _data(3, "docB", 2)
    s.upsert(index, a_chunks, a_vecs)
    s.upsert(index, b_chunks, b_vecs)
    s.delete_document(index, "docA")
    remaining = list(s.iter_chunks(index))
    assert s.count(index) == 3
    assert {c.document_id for c in remaining} == {"docB"}


def test_search_empty_index(store) -> None:  # type: ignore[no-untyped-def]
    s, index = store
    assert s.search(index, np.ones(DIM, dtype=np.float32) / np.sqrt(DIM), 5) == []


def test_pgvector_failed_upsert_leaves_no_partial_vectors(store) -> None:  # type: ignore[no-untyped-def]
    s, index = store
    if s.name != "pgvector":
        pytest.skip("pgvector-specific: batches run in one transaction")
    from app.core.exceptions import ExternalServiceError

    chunks, vecs = _data(5)
    rows = [*vecs[:4], np.ones(DIM + 1, dtype=np.float32)]  # wrong dimension: rejected
    with pytest.raises(ExternalServiceError):
        s.upsert(index, chunks, rows)  # type: ignore[arg-type]  # batch_size=2: batch 3 fails
    assert s.count(index) == 0


def test_pgvector_drops_nul_characters(store) -> None:  # type: ignore[no-untyped-def]
    s, index = store
    if s.name != "pgvector":
        pytest.skip("pgvector-specific: Postgres rejects NUL in text")
    chunks, vecs = _data(1)
    chunks[0] = chunks[0].model_copy(
        update={"text": "24 months\x00 warranty", "metadata": {"k": "a\x00b"}}
    )
    s.upsert(index, chunks, vecs)
    stored = next(iter(s.iter_chunks(index)))
    assert "\x00" not in stored.text and "24 months" in stored.text
