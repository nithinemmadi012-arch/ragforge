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


def _row(y: float, *phrases: tuple[float, str]) -> list[OCRBox]:
    """Word boxes for phrases starting at x; ~12 px per character, 20 px high."""
    boxes = []
    for x, phrase in phrases:
        for word in phrase.split():
            boxes.append(OCRBox(word, x, y, x + 12 * len(word), y + 20, 0.9))
            x += 12 * len(word) + 8
    return boxes


def _ocr_text(boxes: list[OCRBox]) -> str:
    from app.algorithms.layout import split_label_columns

    return lines_to_text(split_label_columns(group_into_lines(boxes)))


def test_label_columns_are_read_column_by_column() -> None:
    """Seller and client blocks side by side used to merge into one line each."""
    boxes = [
        *_row(0, (50, "Invoice no: 51109338")),
        *_row(100, (50, "Seller:"), (600, "Client:")),
        *_row(130, (50, "Andrews, Kirby and Valdez"), (600, "Becker Ltd")),
        *_row(160, (50, "58861 Gonzalez Prairie"), (600, "8012 Stewart Summit")),
        *_row(190, (50, "Tax Id: 945-82-2137"), (600, "Tax Id: 942-80-0517")),
        *_row(220, (50, "IBAN: GB75MCRL0684")),
        *_row(320, (50, "ITEMS")),
        *_row(360, (50, "1."), (120, "Desktop"), (500, "3,00"), (700, "209,00"), (850, "627,00")),
    ]
    text = _ocr_text(boxes)
    order = [
        "Invoice no",
        "Seller:",
        "Andrews, Kirby and Valdez",
        "58861",
        "Tax Id: 945",
        "IBAN",
        "Client:",
        "Becker Ltd",
        "8012",
        "Tax Id: 942",
        "ITEMS",
        "1. Desktop",
    ]
    positions = [text.index(t) for t in order]
    assert positions == sorted(positions), text
    assert "Valdez Becker" not in text
    assert "1. Desktop 3,00 209,00 627,00" in text  # the table row keeps its order


def test_rows_without_a_two_label_header_keep_row_order() -> None:
    """Right-aligned amounts must stay next to their labels."""
    boxes = [
        *_row(0, (50, "Subtotal"), (700, "5640.17")),
        *_row(30, (50, "Tax"), (700, "564.02")),
        *_row(60, (50, "Total:"), (700, "6204.19")),
    ]
    assert _ocr_text(boxes) == "Subtotal 5640.17\nTax 564.02\nTotal: 6204.19"
