"""AutoParser: per-page routing (Chain of Responsibility).

For each page: use the native text layer if it has one (fast, exact),
otherwise hand the rendered page to the first *available* OCR engine in the
configured chain. Mixed PDFs (digital pages + scanned attachments) get the
right treatment page by page.
"""

from __future__ import annotations

from pathlib import Path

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


@registry.register(
    "auto",
    label="Auto (text layer or OCR per page)",
    description="Uses the PDF text layer when present, otherwise the first "
    "available OCR engine. A sensible default for unknown documents.",
    requires=("pymupdf",),
    demo_safe=True,
    tags=("pdf", "ocr"),
)
class AutoParser(Parser):
    Params = AutoParams
    params: AutoParams
    supported_extensions = frozenset({".pdf"}) | IMAGE_EXTENSIONS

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
                # Pillow is only needed for OCR: an OCR engine being available implies it is installed
                from PIL import Image

                pix = page.get_pixmap(dpi=self.params.dpi)
                image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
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
