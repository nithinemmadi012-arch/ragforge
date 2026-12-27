"""AutoParser: per-page routing (Chain of Responsibility).

For each page: use the native text layer if it has one (fast, exact),
otherwise hand the rendered page to the first *available* OCR engine in the
configured chain. Mixed PDFs (digital pages + scanned attachments) get the
right treatment page by page.

Files without pages (Word, text, Markdown) are handed to the parser built for
them, so "auto" accepts every type the upload endpoint does.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field

from app.components.base import Parser
from app.components.parsers.ocr import BaseOCRParser
from app.components.parsers.pymupdf_parser import IMAGE_EXTENSIONS, PyMuPDFParser
from app.components.registry import registry
from app.core.exceptions import ComponentUnavailableError
from app.core.logging import get_logger
from app.domain.models import Block, Page, ParsedDocument

log = get_logger(__name__)


class AutoParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ocr_chain: list[str] = Field(
        default_factory=lambda: ["paddleocr", "easyocr", "tesseract"],
        description="OCR engines to try, in order of preference",
    )
    min_chars_for_text_layer: int = Field(25, ge=0)
    dpi: int = Field(300, ge=72, le=600)
    max_megapixels: float = Field(
        12.0,
        ge=1.0,
        le=100.0,
        description="Cap on the image size sent to OCR (memory guard for small hosts)",
    )


@registry.register(
    "auto",
    label="Auto (text layer or OCR per page)",
    description="Uses the PDF text layer when present, otherwise the first "
    "available OCR engine; Word, text and Markdown go to their own parsers. "
    "A sensible default for unknown documents.",
    requires=("pymupdf",),
    demo_safe=True,
    tags=("pdf", "ocr"),
)
class AutoParser(Parser):
    Params = AutoParams
    params: AutoParams
    #: Non-paged formats and the parser that handles each
    DELEGATES: ClassVar[dict[str, str]] = {
        ".txt": "plain-text",
        ".md": "plain-text",
        ".docx": "docx",
    }
    supported_extensions = frozenset({".pdf", *DELEGATES}) | IMAGE_EXTENSIONS

    def _ocr_engine(self) -> BaseOCRParser | None:
        for name in self.params.ocr_chain:
            try:
                engine = registry.parser(name, {"dpi": self.params.dpi}, settings=self.settings)
            except ComponentUnavailableError as exc:
                log.debug("OCR engine %s unavailable: %s", name, exc.message)
                continue
            if isinstance(engine, BaseOCRParser):
                return engine
        return None

    def _parse(self, path: Path) -> ParsedDocument:
        delegate = self.DELEGATES.get(path.suffix.lower())
        if delegate is not None:
            document = registry.parser(delegate, {}, settings=self.settings).parse(path)
            return document.model_copy(
                update={"metadata": {**document.metadata, "routes": {delegate: 1}}}
            )
        return self._parse_paged(path)

    def _parse_paged(self, path: Path) -> ParsedDocument:
        import pymupdf

        engine: BaseOCRParser | None = None
        engine_resolved = False
        pages: list[Page] = []
        routes: dict[str, int] = {"text_layer": 0}
        with pymupdf.open(path) as doc:
            for number, page in enumerate(doc, start=1):
                blocks = PyMuPDFParser._text_blocks(page)
                text = "\n\n".join(b.text for b in blocks)
                is_scanned = (
                    path.suffix.lower() in IMAGE_EXTENSIONS
                    or len(text.strip()) < self.params.min_chars_for_text_layer
                )
                if not is_scanned:
                    routes["text_layer"] += 1
                    pages.append(
                        Page(
                            number=number,
                            text=text,
                            blocks=blocks,
                            width=page.rect.width,
                            height=page.rect.height,
                        )
                    )
                    continue
                if not engine_resolved:
                    engine, engine_resolved = self._ocr_engine(), True
                if engine is None:
                    log.warning("Page %d looks scanned but no OCR engine is available", number)
                    pages.append(Page(number=number, text=text, blocks=blocks))
                    continue
                image = (
                    self._load_image(path)
                    if path.suffix.lower() in IMAGE_EXTENSIONS
                    else self._render_page(page)
                )
                ocr_text, ocr_blocks = engine.ocr_image(image)
                routes[engine.name] = routes.get(engine.name, 0) + 1
                pages.append(
                    Page(
                        number=number,
                        text=ocr_text,
                        ocr=True,
                        blocks=ocr_blocks or [Block(text=ocr_text)],
                        width=image.width,
                        height=image.height,
                    )
                )
        return ParsedDocument(
            source=path.name, parser=self.name, pages=pages, metadata={"routes": routes}
        )

    # Pillow is only needed for OCR: an OCR engine being available implies it is installed
    def _max_pixels(self) -> int:
        return int(self.params.max_megapixels * 1_000_000)

    def _load_image(self, path: Path) -> Any:
        """Image files are OCR'd at their own resolution. Re-rendering them as a
        PDF page at 300 dpi would blow a 2,000 px scan up to ~8,000 px (~300 MB)."""
        from PIL import Image

        with Image.open(path) as img:
            image = img.convert("RGB")
        if image.width * image.height > self._max_pixels():
            scale = math.sqrt(self._max_pixels() / (image.width * image.height))
            image = image.resize((int(image.width * scale), int(image.height * scale)))
        return image

    def _render_page(self, page: Any) -> Any:
        """Render a scanned PDF page at ``dpi``, lowered if needed to stay under the cap."""
        from PIL import Image

        width_in, height_in = page.rect.width / 72, page.rect.height / 72
        fit_dpi = math.sqrt(self._max_pixels() / max(width_in * height_in, 1e-6))
        dpi = max(20, int(min(self.params.dpi, fit_dpi)))  # the cap wins over the dpi
        pix = page.get_pixmap(dpi=dpi)
        return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
