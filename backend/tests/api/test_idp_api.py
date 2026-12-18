"""Document AI endpoints, end to end through FastAPI."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

PARSER = {"name": "pymupdf", "params": {"ocr_fallback": False}}


def _extract(client: TestClient, pdf: Path, options: dict) -> dict:
    with pdf.open("rb") as fh:
        resp = client.post(
            "/api/v1/idp/extract",
            files={"file": ("invoice.pdf", fh, "application/pdf")},
            data={"options": json.dumps(options)},
        )
    return {"status": resp.status_code, "body": resp.json()}


def test_templates_and_catalogue(client: TestClient) -> None:
    templates = client.get("/api/v1/idp/templates").json()
    names = {t["name"] for t in templates}
    assert {"invoice", "receipt", "resume", "generic"} <= names
    catalogue = client.get("/api/v1/components").json()
    assert {"keyword", "llm-zero-shot", "roberta-rvlcdip", "dit-rvlcdip"} <= {
        c["name"] for c in catalogue["classifier"]
    }
    assert {"regex", "llm", "hybrid"} <= {c["name"] for c in catalogue["extractor"]}


def test_auto_template_from_classification(client: TestClient, invoice_pdf: Path) -> None:
    out = _extract(client, invoice_pdf, {"parser": PARSER})
    assert out["status"] == 200, out["body"]
    body = out["body"]
    assert body["classification"]["label"] == "invoice"
    assert body["template"] == "invoice" and body["extractor"] == "hybrid"
    values = {f["name"]: f["value"] for f in body["fields"]}
    assert values["invoice_number"] == "INV-1023"
    assert values["total_amount"] == 75000.0
    assert body["page_count"] == 1 and body["pages"][0]["text"]
    assert {"parse", "classify", "extract", "total"} <= set(body["timings_ms"])


def test_custom_fields_without_classifier(client: TestClient, invoice_pdf: Path) -> None:
    options = {
        "parser": PARSER,
        "classifier": None,
        "extractor": {"name": "regex"},
        "template": None,
        "fields": [
            {"name": "invoice_no", "aliases": ["invoice #"]},
            {"name": "date", "type": "date"},
        ],
    }
    out = _extract(client, invoice_pdf, options)
    assert out["status"] == 200, out["body"]
    assert out["body"]["classification"] is None and out["body"]["template"] is None
    assert [(f["name"], f["value"]) for f in out["body"]["fields"]] == [
        ("invoice_no", "INV-1023"),
        ("date", "2025-06-12"),
    ]


def test_extract_errors(client: TestClient, invoice_pdf: Path) -> None:
    llm_without_model = _extract(
        client, invoice_pdf, {"parser": PARSER, "extractor": {"name": "llm"}}
    )
    assert llm_without_model["status"] == 422
    assert "needs an LLM" in llm_without_model["body"]["message"]
    assert _extract(client, invoice_pdf, {"template": "nope"})["status"] == 404
    assert _extract(client, invoice_pdf, {"extractor": {"name": "nope"}})["status"] == 404
    bad = _extract(client, invoice_pdf, {"fields": [{"name": "a"}, {"name": "a"}]})
    assert bad["status"] == 422
    resp = client.post(
        "/api/v1/idp/extract",
        files={"file": ("a.pdf", b"%PDF", "application/pdf")},
        data={"options": "{not json"},
    )
    assert resp.status_code == 422


def test_classifier_failure_becomes_a_warning(client: TestClient, invoice_pdf: Path) -> None:
    options = {
        "parser": PARSER,
        "classifier": {"name": "llm-zero-shot"},
        "llm": {"name": "fake-llm", "params": {"reply": "no idea"}},
        "template": "invoice",
        "extractor": {"name": "regex"},
    }
    out = _extract(client, invoice_pdf, options)
    assert out["status"] == 200, out["body"]
    assert out["body"]["classification"] is None
    assert out["body"]["warnings"][0].startswith("Classification skipped")
    assert {f["name"]: f["value"] for f in out["body"]["fields"]}["invoice_number"] == "INV-1023"
