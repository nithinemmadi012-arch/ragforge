"""Real ML models (downloaded on first run). Run with:  pytest -m slow"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from app.components.registry import registry
from app.domain.models import Chunk, Page, ParsedDocument, ScoredChunk

pytestmark = pytest.mark.slow

QUERY = "How much does the invoice charge in total?"
RELEVANT = "Total Amount due on this invoice: ₹75,000 including all services."
NOISE = "The office is closed on public holidays and weekends."


def _candidates() -> list[ScoredChunk]:
    # Deliberately wrong order: the noise first
    return [
        ScoredChunk(chunk=Chunk(document_id="d", text=text, index=i), score=1.0 - i)
        for i, text in enumerate([NOISE, RELEVANT])
    ]


@pytest.mark.parametrize("name", ["bge-small-en-v1.5", "all-MiniLM-L6-v2"])
def test_embedders_rank_relevant_text_higher(name: str) -> None:
    embedder = registry.embedder(name)
    docs = embedder.embed_documents([NOISE, RELEVANT])
    query = embedder.embed_query(QUERY)
    assert docs.shape == (2, embedder.dimension)
    assert np.allclose(np.linalg.norm(docs, axis=1), 1.0, atol=1e-3)
    assert float(docs[1] @ query) > float(docs[0] @ query)


@pytest.mark.parametrize(
    ("name", "params"),
    [
        ("cross-encoder-minilm", {}),
        ("flashrank", {}),
        ("bi-encoder", {"embedder": "bge-small-en-v1.5"}),
    ],
)
def test_rerankers_put_relevant_first(name: str, params: dict) -> None:
    ranked = registry.reranker(name, params).rerank(QUERY, _candidates(), top_n=2)
    assert ranked[0].chunk.text == RELEVANT


def test_semantic_chunker_splits_on_topic_change() -> None:
    finance = "The invoice total is due in thirty days. Payment is accepted by bank transfer. "
    weather = "Heavy rain is expected tomorrow. The monsoon reached the coast early. "
    doc = ParsedDocument(
        source="t.txt", parser="test", pages=[Page(number=1, text=(finance * 3) + (weather * 3))]
    )
    chunks = registry.chunker("semantic", {"breakpoint_percentile": 80}).chunk(doc, "d")
    assert len(chunks) >= 2
    assert "invoice" in chunks[0].text.lower()


def test_rvlcdip_classifiers_on_sample_invoice(invoice_pdf: Path) -> None:
    doc = registry.parser("pymupdf", {"ocr_fallback": False}).parse(invoice_pdf)
    text_result = registry.classifier("roberta-rvlcdip").classify(doc)
    assert text_result.label.lower() == "invoice"
    image_result = registry.classifier("dit-rvlcdip").classify(doc, invoice_pdf)
    # DiT judges the look of the page; a clean digital invoice is often read as
    # "budget", so only require invoice among its top guesses.
    assert "invoice" in {label.lower() for label in image_result.scores}
