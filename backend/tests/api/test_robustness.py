"""Failure paths and state consistency: what a happy-path suite never exercises."""

from __future__ import annotations

import time
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from app.core.container import Container
from app.domain.models import DocumentStatus, JobStatus
from app.infra.repositories import DocumentRepository

TEXT_CONFIG = {
    "parser": {"name": "auto"},
    "chunker": {"name": "recursive"},
    "embedder": {"name": "hashing"},
    "vector_store": {"name": "in-memory"},
}


def wait_for_job(client: TestClient, job_id: str, timeout: float = 30) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = client.get(f"/api/v1/jobs/{job_id}").json()
        if job["status"] in ("succeeded", "failed"):
            return dict(job)
        time.sleep(0.1)
    raise AssertionError("job did not finish in time")


def _container(client: TestClient) -> Container:
    return client.app.state.container  # type: ignore[attr-defined,no-any-return]


def _collection(client: TestClient) -> str:
    resp = client.post("/api/v1/collections", json={"name": "robust", "config": TEXT_CONFIG})
    assert resp.status_code == 201, resp.text
    return str(resp.json()["id"])


def _upload(client: TestClient, cid: str, name: str, text: str) -> dict:
    resp = client.post(
        f"/api/v1/collections/{cid}/documents",
        files=[("files", (name, text.encode(), "text/plain"))],
    )
    assert resp.status_code == 202, resp.text
    return wait_for_job(client, resp.json()[0]["id"])


def _bm25_texts(client: TestClient, cid: str, question: str) -> str:
    resp = client.post(
        f"/api/v1/collections/{cid}/query",
        json={
            "question": question,
            "retriever": {"name": "bm25"},
            "llm": None,
            "top_k": 5,
            "top_n": 5,
        },
    )
    assert resp.status_code == 200, resp.text
    return " ".join(c["chunk"]["text"] for c in resp.json()["contexts"])


def test_bm25_sees_a_replacement_document_with_the_same_chunk_count(client: TestClient) -> None:
    """The BM25 cache used to rebuild only when the chunk count changed."""
    cid = _collection(client)
    assert _upload(client, cid, "v1.txt", "The zebra code is ALPHA-1.")["status"] == "succeeded"
    assert "zebra" in _bm25_texts(client, cid, "zebra code")
    for hybrid_first in (False, True):  # hybrid shares the same cache
        doc = client.get(f"/api/v1/collections/{cid}/documents").json()[0]
        assert client.delete(f"/api/v1/collections/{cid}/documents/{doc['id']}").status_code == 204
        word = "yak" if not hybrid_first else "otter"
        assert _upload(client, cid, f"{word}.txt", f"The {word} code is BRAVO-2.")["status"] == (
            "succeeded"
        )
        texts = _bm25_texts(client, cid, f"{word} zebra code")
        assert word in texts and "zebra" not in texts


def test_job_succeeds_only_once_the_document_is_ready(client: TestClient) -> None:
    cid = _collection(client)
    job = _upload(client, cid, "a.txt", "Some text worth indexing.")
    assert job["status"] == "succeeded"
    doc = client.get(f"/api/v1/collections/{cid}/documents").json()[0]
    assert doc["status"] == "ready" and doc["chunk_count"] >= 1  # no window where it lags


def test_document_deleted_during_ingestion_leaves_no_vectors(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    cid = _collection(client)
    monkeypatch.setattr(DocumentRepository, "exists", lambda self, doc_id: False)
    job = _upload(client, cid, "gone.txt", "This document is deleted mid-ingestion.")
    assert job["status"] == JobStatus.FAILED and "deleted" in job["error"]
    c = _container(client)
    collection = c.collections_repo.get(cid)
    store = c.registry.vector_store("in-memory", settings=c.settings)
    assert store.count(collection.index_name) == 0


def test_a_failing_index_step_marks_the_document_failed_and_cleans_up(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.components.vectorstores.in_memory import InMemoryVectorStore

    cid = _collection(client)
    calls: list[str] = []
    real_delete = InMemoryVectorStore.delete_document

    def broken_upsert(self, index, chunks, vectors):  # type: ignore[no-untyped-def]
        raise RuntimeError("connection reset")

    def spy_delete(self, index, document_id):  # type: ignore[no-untyped-def]
        calls.append(document_id)
        return real_delete(self, index, document_id)

    monkeypatch.setattr(InMemoryVectorStore, "upsert", broken_upsert)
    monkeypatch.setattr(InMemoryVectorStore, "delete_document", spy_delete)
    job = _upload(client, cid, "a.txt", "Text that never reaches the index.")
    assert job["status"] == "failed" and "connection reset" in job["error"]
    doc = client.get(f"/api/v1/collections/{cid}/documents").json()[0]
    assert doc["status"] == "failed" and "connection reset" in doc["error"]
    # the index step clears old vectors first; cleanup after the failure is the last call
    assert calls and calls[-1] == doc["id"] and len(calls) >= 2


def test_sweeper_fails_only_work_whose_worker_died(client: TestClient) -> None:
    """A deploy overlaps old and new instances: the new one must not fail jobs
    the old one is still running, only those that stopped making progress."""
    from sqlalchemy import select, update

    from app.infra.db import DocumentRow, JobRow

    c = _container(client)
    cid = _collection(client)
    _upload(client, cid, "a.txt", "First document.")
    _upload(client, cid, "b.txt", "Second document.")
    docs = client.get(f"/api/v1/collections/{cid}/documents").json()
    with c.db.session() as s:
        jobs = {r.document_id: r.id for r in s.scalars(select(JobRow))}
    long_ago = datetime.now(UTC) - timedelta(minutes=30)
    dead, alive = docs[0]["id"], docs[1]["id"]
    with c.db.session.begin() as s:
        s.execute(update(DocumentRow).values(status="processing", created_at=long_ago))
        s.execute(
            update(JobRow)
            .where(JobRow.document_id == dead)
            .values(status="running", updated_at=long_ago)
        )
        s.execute(update(JobRow).where(JobRow.document_id == alive).values(status="running"))

    counts = c.sweeper.sweep()
    assert counts["jobs"] == 1 and counts["documents"] == 1
    assert c.jobs_repo.get(jobs[dead]).status == JobStatus.FAILED
    assert c.documents_repo.get(dead).status == DocumentStatus.FAILED
    assert c.jobs_repo.get(jobs[alive]).status == JobStatus.RUNNING  # still progressing
    assert c.documents_repo.get(alive).status == DocumentStatus.PROCESSING


def test_upload_rejects_too_many_files_at_once(client: TestClient) -> None:
    cid = _collection(client)
    limit = _container(client).settings.max_upload_files
    files = [("files", (f"f{i}.txt", b"hello there", "text/plain")) for i in range(limit + 1)]
    resp = client.post(f"/api/v1/collections/{cid}/documents", files=files)
    assert resp.status_code == 422 and "limit" in resp.json()["message"]


def test_security_headers_and_safe_request_ids(client: TestClient) -> None:
    resp = client.get("/api/v1/health", headers={"X-Request-ID": "abc-123"})
    assert resp.headers["X-Request-ID"] == "abc-123"
    assert resp.headers["X-Content-Type-Options"] == "nosniff"
    assert resp.headers["X-Frame-Options"] == "DENY"
    # an id that could forge log lines is replaced, not echoed
    resp = client.get("/api/v1/health", headers={"X-Request-ID": "x\tFAKE LOG LINE"})
    assert "FAKE" not in resp.headers["X-Request-ID"]


def test_nul_characters_never_reach_the_database(client: TestClient) -> None:
    """Postgres rejects NUL in text; they used to cause 500s and failed ingestion."""
    resp = client.post("/api/v1/collections", json={"name": "nul\x00name", "config": TEXT_CONFIG})
    assert resp.status_code == 201
    cid = resp.json()["id"]
    assert client.get(f"/api/v1/collections/{cid}").json()["name"] == "nulname"  # as stored
    job = _upload(client, cid, "nul.txt", "The warranty is 24 months\x00 long.")
    assert job["status"] == "succeeded"
    assert "24 months" in _bm25_texts(client, cid, "warranty\x00 months")
