from __future__ import annotations

from pathlib import Path

import pytest

from app.algorithms.layout import OCRBox, group_into_lines, lines_to_text
from app.components.registry import registry
from app.core.config import Settings
from app.core.exceptions import UnsupportedFileError


@pytest.mark.parametrize("name", ["pymupdf", "auto"])
def test_text_pdf_parses_without_ocr(name: str, settings: Settings, invoice_pdf: Path) -> None:
    """Regression: 'auto' must not need Pillow/OCR when every page has a text layer."""
    doc = registry.parser(name, settings=settings).parse(invoice_pdf)
    assert doc.page_count >= 1 and "INVOICE" in doc.text.upper()
    assert not any(p.ocr for p in doc.pages)
    assert doc.elapsed_ms > 0 and doc.parser == name


def test_parser_rejects_unsupported_extension(settings: Settings, tmp_path: Path) -> None:
    f = tmp_path / "notes.txt"
    f.write_text("hello")
    with pytest.raises(UnsupportedFileError):
        registry.parser("pymupdf", settings=settings).parse(f)
    assert registry.parser("plain-text", settings=settings).parse(f).text == "hello"


def test_ocr_boxes_regroup_into_reading_order() -> None:
    # Words delivered out of order; two lines plus a paragraph gap
    boxes = [
        OCRBox("World", 60, 10, 110, 30, 0.9),
        OCRBox("Total:", 10, 100, 60, 120, 0.8),
        OCRBox("Hello", 10, 12, 55, 31, 0.95),
        OCRBox("$42", 70, 101, 100, 121, 0.99),
    ]
    lines = group_into_lines(boxes)
    assert [ln.text for ln in lines] == ["Hello World", "Total: $42"]
    assert lines_to_text(lines) == "Hello World\n\nTotal: $42"
    assert lines[0].confidence == pytest.approx(0.925)
