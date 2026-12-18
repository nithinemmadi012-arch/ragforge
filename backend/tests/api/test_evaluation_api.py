"""Evaluation through the HTTP API: datasets, generation and a benchmark grid,
with zero external services (hashing embedder, in-memory store, fake LLM)."""

from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

CASES = [
    {"question": "What is the invoice number?", "evidence": ["INV-1023"]},
    {"question": "Which company issued the invoice?", "reference_answer": "TechNova Solutions"},
    {"question": "What is the total amount?", "evidence": ["Total Amount ₹75,000"]},
]


def _wait_for_run(client: TestClient, run_id: str, timeout: float = 30) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        run = client.get(f"/api/v1/eval/runs/{run_id}").json()
        if run["status"] in ("succeeded", "failed"):
            return run
        time.sleep(0.1)
    raise AssertionError("evaluation run did not finish in time")


@pytest.fixture
def dataset_id(client: TestClient) -> str:
    resp = client.post("/api/v1/eval/datasets", json={"name": "invoice-qa", "cases": CASES})
    assert resp.status_code == 201, resp.text
    body = resp.json()
    assert body["cases"][1]["evidence"] == ["TechNova Solutions"]  # defaulted from the answer
    return body["id"]


def test_dataset_crud(client: TestClient, dataset_id: str) -> None:
    listed = client.get("/api/v1/eval/datasets").json()
    assert listed[0]["name"] == "invoice-qa" and listed[0]["case_count"] == 3
    assert client.get(f"/api/v1/eval/datasets/{dataset_id}").json()["cases"][0]["question"]
    dup = client.post("/api/v1/eval/datasets", json={"name": "invoice-qa", "cases": CASES})
    assert dup.status_code == 409
    no_truth = client.post(
        "/api/v1/eval/datasets", json={"name": "bad", "cases": [{"question": "q?"}]}
    )
    assert no_truth.status_code == 422
    assert client.delete(f"/api/v1/eval/datasets/{dataset_id}").status_code == 204
    assert client.get(f"/api/v1/eval/datasets/{dataset_id}").status_code == 404


def test_benchmark_grid(
    client: TestClient,
    ready_collection: str,
    dataset_id: str,
) -> None:
    resp = client.post(
        "/api/v1/eval/runs",
        json={
            "dataset_id": dataset_id,
            "collection_ids": [ready_collection],
            "configs": [
                {"retriever": {"name": "bm25"}, "top_k": 10, "top_n": 3},
                {
                    "label": "hybrid+mmr",
                    "retriever": {"name": "hybrid"},
                    "reranker": {"name": "mmr"},
                    "top_k": 10,
                    "top_n": 3,
                },
            ],
            "k_values": [1, 3],
            "llm": {"name": "fake-llm", "params": {"reply": "TechNova Solutions"}},
        },
    )
    assert resp.status_code == 202, resp.text
    run = _wait_for_run(client, resp.json()["id"])
    assert run["status"] == "succeeded", run
    assert run["progress"] == 1.0 and len(run["results"]) == 2

    bm25, hybrid = run["results"]
    assert bm25["config"]["label"] == "bm25 + none" and hybrid["config"]["label"] == "hybrid+mmr"
    assert bm25["pipeline"] == {
        "parser": "pymupdf",
        "chunker": "recursive",
        "embedder": "hashing",
        "vector_store": "in-memory",
    }
    for cell in (bm25, hybrid):
        assert cell["error"] is None and cell["errors"] == 0
        assert {"mrr", "recall@1", "recall@3", "ndcg@3", "hit@1", "answer_f1"} <= set(
            cell["metrics"]
        )
        assert {"retrieve", "rerank", "generate", "total"} <= set(cell["latency_ms"])
        assert len(cell["cases"]) == 3
        # the invoice is small: every evidence span is reachable within the top 3
        assert cell["metrics"]["recall@3"] == 1.0
    # the fake LLM always answers "TechNova Solutions": exact for case 2 only
    case2 = bm25["cases"][1]
    assert case2["metrics"]["answer_em"] == 1.0 and case2["answer"] == "TechNova Solutions"

    summaries = client.get("/api/v1/eval/runs").json()
    assert summaries[0]["id"] == run["id"] and summaries[0]["cells"] == 2
    assert client.delete(f"/api/v1/eval/runs/{run['id']}").status_code == 204


def test_run_validation_errors(
    client: TestClient,
    ready_collection: str,
    dataset_id: str,
) -> None:
    base = {"dataset_id": dataset_id, "collection_ids": [ready_collection]}
    too_many = client.post(
        "/api/v1/eval/runs", json={**base, "configs": [{"top_k": 3, "top_n": 5}]}
    )
    assert too_many.status_code == 422
    unknown = client.post(
        "/api/v1/eval/runs", json={**base, "configs": [{"retriever": {"name": "nope"}}]}
    )
    assert unknown.status_code == 404
    missing = client.post(
        "/api/v1/eval/runs",
        json={**base, "collection_ids": ["missing"], "configs": [{}]},
    )
    assert missing.status_code == 404


def test_generate_dataset_with_llm(
    client: TestClient,
    ready_collection: str,
) -> None:
    reply = '{"question": "What is the invoice number?", "answer": "INV-1023"}'
    resp = client.post(
        "/api/v1/eval/datasets/generate",
        json={
            "collection_id": ready_collection,
            "name": "generated",
            "llm": {"name": "fake-llm", "params": {"reply": reply}},
            "num_questions": 1,
        },
    )
    assert resp.status_code == 201, resp.text
    case = resp.json()["cases"][0]
    assert case["reference_answer"] == "INV-1023" and case["evidence"] == ["INV-1023"]
    assert case["metadata"]["source"] == "generated"

    nonsense = client.post(
        "/api/v1/eval/datasets/generate",
        json={
            "collection_id": ready_collection,
            "name": "nonsense",
            "llm": {"name": "fake-llm", "params": {"reply": "no json at all"}},
            "num_questions": 1,
        },
    )
    assert nonsense.status_code == 422
