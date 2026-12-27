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


def test_auto_ocr_images_keep_native_size_and_respect_the_cap(tmp_path: Path, settings) -> None:  # type: ignore[no-untyped-def]
    pil = pytest.importorskip("PIL.Image")
    from app.components.registry import registry

    small = tmp_path / "small.png"
    pil.new("RGB", (1200, 1600), "white").save(small)
    big = tmp_path / "big.png"
    pil.new("RGB", (5000, 6000), "white").save(big)  # 30 MP

    auto = registry.parser("auto", {"max_megapixels": 4}, settings=settings, cache=False)
    assert auto._load_image(small).size == (1200, 1600)  # type: ignore[attr-defined]
    w, h = auto._load_image(big).size  # type: ignore[attr-defined]
    assert w * h <= 4_000_000 and abs(w / h - 5000 / 6000) < 0.01


def test_auto_render_page_lowers_dpi_for_huge_pages(settings) -> None:  # type: ignore[no-untyped-def]
    pytest.importorskip("PIL.Image")
    import pymupdf

    from app.components.registry import registry

    auto = registry.parser("auto", {"max_megapixels": 2}, settings=settings, cache=False)
    doc = pymupdf.open()
    page = doc.new_page(width=2000, height=2800)  # a page as big as a 2000x2800 px scan
    image = auto._render_page(page)  # type: ignore[attr-defined]
    assert image.width * image.height <= 2_100_000
    doc.close()


def test_auto_routes_text_markdown_and_docx_to_their_parsers(tmp_path: Path, settings) -> None:  # type: ignore[no-untyped-def]
    """'auto' is the default parser, so it must accept every type the upload endpoint does."""
    docx = pytest.importorskip("docx")
    (tmp_path / "notes.txt").write_text("The warranty lasts 24 months.", encoding="utf-8")
    (tmp_path / "guide.md").write_text("# Shipping\n\nTakes 3 to 5 days.", encoding="utf-8")
    word = docx.Document()
    word.add_paragraph("Batteries are covered for 12 months.")
    word.save(str(tmp_path / "terms.docx"))

    auto = registry.parser("auto", {}, settings=settings, cache=False)
    expected = {
        "notes.txt": ("plain-text", "24 months"),
        "guide.md": ("plain-text", "3 to 5 days"),
        "terms.docx": ("docx", "12 months"),
    }
    for filename, (delegate, needle) in expected.items():
        doc = auto.parse(tmp_path / filename)
        assert needle in doc.text
        assert doc.parser == "auto"
        assert doc.metadata["routes"] == {delegate: 1}
