"""Shared API fixtures: a collection with the sample invoice already ingested."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

CONFIG = {
    "parser": {"name": "pymupdf", "params": {"ocr_fallback": False}},
    "chunker": {"name": "recursive", "params": {"chunk_size": 400, "chunk_overlap": 50}},
    "embedder": {"name": "hashing"},
    "vector_store": {"name": "in-memory"},
}


def wait_for_job(client: TestClient, job_id: str, timeout: float = 30) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = client.get(f"/api/v1/jobs/{job_id}").json()
        if job["status"] in ("succeeded", "failed"):
            return job
        time.sleep(0.1)
    raise AssertionError("job did not finish in time")


@pytest.fixture
def collection_config() -> dict:
    return CONFIG


@pytest.fixture
def ready_collection(client: TestClient, invoice_pdf: Path) -> str:
    resp = client.post("/api/v1/collections", json={"name": "invoices", "config": CONFIG})
    assert resp.status_code == 201, resp.text
    cid = resp.json()["id"]
    with invoice_pdf.open("rb") as fh:
        resp = client.post(
            f"/api/v1/collections/{cid}/documents",
            files=[("files", ("invoice.pdf", fh, "application/pdf"))],
        )
    assert resp.status_code == 202, resp.text
    job = wait_for_job(client, resp.json()[0]["id"])
    assert job["status"] == "succeeded", job
    assert set(job["timings_ms"]) >= {"parse", "chunk", "embed", "index", "total"}
    return cid
