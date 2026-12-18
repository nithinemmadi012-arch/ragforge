"""End-to-end through the HTTP API with zero external services:
pymupdf -> recursive -> hashing embedder -> in-memory store -> retrievers -> fake LLM."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient


def test_health_and_components(client: TestClient) -> None:
    health = client.get("/api/v1/health")
    assert health.status_code == 200 and health.json()["status"] == "ok"
    assert "X-Request-ID" in health.headers
    comps = client.get("/api/v1/components").json()
    assert {"parser", "chunker", "embedder", "vector_store", "retriever", "reranker", "llm"} <= set(
        comps
    )
    hashing = next(c for c in comps["embedder"] if c["name"] == "hashing")
    assert hashing["available"] and "properties" in hashing["params_schema"]


def test_collection_counts_and_documents(client: TestClient, ready_collection: str) -> None:
    col = client.get(f"/api/v1/collections/{ready_collection}").json()
    assert col["document_count"] == 1 and col["chunk_count"] > 0
    docs = client.get(f"/api/v1/collections/{ready_collection}/documents").json()
    assert docs[0]["status"] == "ready" and docs[0]["page_count"] >= 1


@pytest.mark.parametrize("retriever", ["dense", "bm25", "hybrid", "mmr"])
@pytest.mark.parametrize("reranker", ["none", "mmr"])
def test_query_matrix(
    client: TestClient, ready_collection: str, retriever: str, reranker: str
) -> None:
    resp = client.post(
        f"/api/v1/collections/{ready_collection}/query",
        json={
            "question": "What is the invoice total?",
            "retriever": {"name": retriever},
            "reranker": {"name": reranker},
            "llm": {"name": "fake-llm"},
            "top_k": 10,
            "top_n": 3,
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["answer"].startswith("The answer is in the sources")
    assert 1 <= len(body["contexts"]) <= 3
    assert {"retrieve", "rerank", "generate", "total"} <= set(body["timings_ms"])
    assert body["contexts"][0]["chunk"]["page"] == 1


def test_retrieval_only_without_llm(client: TestClient, ready_collection: str) -> None:
    resp = client.post(
        f"/api/v1/collections/{ready_collection}/query",
        json={
            "question": "total",
            "retriever": {"name": "bm25"},
            "llm": None,
            "top_k": 5,
            "top_n": 2,
        },
    )
    assert resp.status_code == 200
    assert resp.json()["answer"] is None and resp.json()["contexts"]


def test_query_stream_sse(client: TestClient, ready_collection: str) -> None:
    with client.stream(
        "POST",
        f"/api/v1/collections/{ready_collection}/query/stream",
        json={
            "question": "Who is the seller?",
            "llm": {"name": "fake-llm"},
            "top_k": 5,
            "top_n": 2,
        },
    ) as resp:
        assert resp.status_code == 200
        events = [
            line.split(": ", 1)[1] for line in resp.iter_lines() if line.startswith("event: ")
        ]
    assert events[:2] == ["retrieved", "reranked"]
    assert "token" in events and events[-1] == "done"


def test_query_history_is_recorded(client: TestClient, ready_collection: str) -> None:
    client.post(
        f"/api/v1/collections/{ready_collection}/query",
        json={"question": "history check", "llm": {"name": "fake-llm"}},
    )
    history = client.get(f"/api/v1/collections/{ready_collection}/queries").json()
    assert history[0]["question"] == "history check"


def test_errors_are_structured(
    client: TestClient, ready_collection: str, collection_config: dict
) -> None:
    missing = client.get("/api/v1/collections/does-not-exist")
    assert missing.status_code == 404 and missing.json()["error"] == "NotFoundError"
    bad = client.post(
        f"/api/v1/collections/{ready_collection}/query",
        json={"question": "x", "retriever": {"name": "nope"}},
    )
    assert bad.status_code == 404 and bad.json()["details"]["available"]
    fake = client.post(
        f"/api/v1/collections/{ready_collection}/documents",
        files=[("files", ("evil.pdf", b"MZ not a pdf", "application/pdf"))],
    )
    assert fake.status_code == 415
    dup = client.post("/api/v1/collections", json={"name": "invoices", "config": collection_config})
    assert dup.status_code == 409


def test_delete_collection(client: TestClient, ready_collection: str) -> None:
    assert client.delete(f"/api/v1/collections/{ready_collection}").status_code == 204
    assert client.get(f"/api/v1/collections/{ready_collection}").status_code == 404


def test_job_events_stream(client: TestClient, invoice_pdf: Path, collection_config: dict) -> None:
    cid = client.post(
        "/api/v1/collections", json={"name": "sse", "config": collection_config}
    ).json()["id"]
    with invoice_pdf.open("rb") as fh:
        job = client.post(
            f"/api/v1/collections/{cid}/documents",
            files=[("files", ("a.pdf", fh, "application/pdf"))],
        ).json()[0]
    with client.stream("GET", f"/api/v1/jobs/{job['id']}/events") as resp:
        payloads = [json.loads(line[6:]) for line in resp.iter_lines() if line.startswith("data: ")]
    assert payloads[-1]["status"] == "succeeded"
