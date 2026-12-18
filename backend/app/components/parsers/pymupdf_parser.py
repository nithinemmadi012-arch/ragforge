"""PyMuPDF parser (ported from IDC_IDP, cleaned up).

Changes vs. the prototype:
* images are opened directly by PyMuPDF (no temp PDF written to /tmp)
* scanned pages are rendered with ``page.get_pixmap`` instead of pdf2image, so
  no poppler install is needed, and OCR runs only on the pages without a text layer
* returns positioned blocks (bbox) per page instead of a single string
"""

from __future__ import annotations

import importlib.util
import io
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from app.components.base import Parser
from app.components.registry import registry
from app.core.logging import get_logger
from app.domain.models import Block, BlockType, Page, ParsedDocument

log = get_logger(__name__)

IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"})


class PyMuPDFParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ocr_fallback: bool = Field(True, description="OCR pages without a text layer (needs Tesseract)")
    ocr_dpi: int = Field(300, ge=72, le=600)
    ocr_lang: str = Field("eng", description="Tesseract language code(s), e.g. 'eng+deu'")
    min_chars_for_text_layer: int = Field(
        10, ge=0, description="Pages with fewer extracted chars are treated as scanned"
    )


@registry.register(
    "pymupdf",
    label="PyMuPDF (+ Tesseract fallback)",
    description="Fast native PDF text extraction with block positions; OCRs scanned pages.",
    requires=("pymupdf",),
    demo_safe=True,
    tags=("pdf", "fast"),
)
class PyMuPDFParser(Parser):
    Params = PyMuPDFParams
    params: PyMuPDFParams
    supported_extensions = frozenset({".pdf"}) | IMAGE_EXTENSIONS

    def _parse(self, path: Path) -> ParsedDocument:
        import pymupdf

        p = self.params
        is_image = path.suffix.lower() in IMAGE_EXTENSIONS
        pages: list[Page] = []
        ocr_pages = 0
        with pymupdf.open(path) as doc:
            for number, page in enumerate(doc, start=1):
                blocks = self._text_blocks(page)
                text = "\n\n".join(b.text for b in blocks)
                used_ocr = False
                if (is_image or len(text.strip()) < p.min_chars_for_text_layer) and p.ocr_fallback:
                    ocr_text = self._ocr_page(page)
                    if ocr_text is not None:
                        text, used_ocr = ocr_text, True
                        blocks = [Block(text=ocr_text, type=BlockType.TEXT)] if ocr_text else []
                        ocr_pages += 1
                pages.append(
                    Page(
                        number=number,
                        text=text,
                        blocks=blocks,
                        ocr=used_ocr,
                        width=page.rect.width,
                        height=page.rect.height,
                    )
                )
            metadata = {k: v for k, v in (doc.metadata or {}).items() if v}
        metadata.update({"ocr_pages": ocr_pages, "is_image": is_image})
        return ParsedDocument(source=path.name, parser=self.name, pages=pages, metadata=metadata)

    @staticmethod
    def _text_blocks(page) -> list[Block]:
        blocks = []
        # get_text("blocks") -> (x0, y0, x1, y1, text, block_no, block_type); type 0 = text
        for x0, y0, x1, y1, text, _no, btype in page.get_text("blocks", sort=True):
            if btype == 0 and text.strip():
                blocks.append(Block(text=text.strip(), bbox=(x0, y0, x1, y1)))
        return blocks

    def _ocr_page(self, page) -> str | None:
        if importlib.util.find_spec("pytesseract") is None:
            log.warning(
                "Page %s has no text layer and pytesseract is not installed; skipping OCR",
                page.number + 1,
            )
            return None
        import pytesseract
        from PIL import Image

        pix = page.get_pixmap(dpi=self.params.ocr_dpi)
        image = Image.open(io.BytesIO(pix.tobytes("png")))
        try:
            return pytesseract.image_to_string(image, lang=self.params.ocr_lang).strip()
        except pytesseract.TesseractNotFoundError:
            log.warning(
                "Tesseract binary not found on PATH; skipping OCR for page %s", page.number + 1
            )
            return None
