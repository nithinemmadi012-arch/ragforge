"""OCR parsers (Template Method).

``BaseOCRParser.parse`` owns the algorithm: render pages to images -> OCR each
image -> rebuild reading order -> assemble a ParsedDocument. Each engine only
implements ``ocr_boxes(image)``. The same method is reused by the AutoParser
for scanned pages inside otherwise digital PDFs.
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from app.algorithms.layout import OCRBox, group_into_lines, lines_to_text, split_label_columns
from app.components.base import Parser
from app.components.parsers.pymupdf_parser import IMAGE_EXTENSIONS
from app.components.registry import registry
from app.core.exceptions import ComponentUnavailableError
from app.core.logging import get_logger
from app.core.model_cache import model_cache
from app.domain.models import Block, Page, ParsedDocument

if TYPE_CHECKING:
    from PIL.Image import Image

log = get_logger(__name__)


def iter_page_images(path: Path, dpi: int) -> Iterator[Image]:
    """Yield one RGB PIL image per page (PDF pages rendered, TIFF frames split)."""
    from PIL import Image as PILImage
    from PIL import ImageSequence

    if path.suffix.lower() in IMAGE_EXTENSIONS:
        with PILImage.open(path) as img:
            for frame in ImageSequence.Iterator(img):
                yield frame.convert("RGB")
        return
    import pymupdf

    with pymupdf.open(path) as doc:
        for page in doc:
            pix = page.get_pixmap(dpi=dpi)
            yield PILImage.frombytes("RGB", (pix.width, pix.height), pix.samples)


class OCRParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dpi: int = Field(300, ge=72, le=600, description="Render resolution for PDF pages")
    min_confidence: float = Field(0.3, ge=0.0, le=1.0, description="Drop words below this")


class BaseOCRParser(Parser):
    Params: ClassVar[type[BaseModel]] = OCRParams
    params: OCRParams
    supported_extensions = frozenset({".pdf"}) | IMAGE_EXTENSIONS

    @abstractmethod
    def ocr_boxes(self, image: Image) -> list[OCRBox]:
        """Run the engine on one image; confidences normalised to 0..1."""

    def ocr_image(self, image: Image) -> tuple[str, list[Block]]:
        min_conf = self.params.min_confidence
        boxes = [
            b for b in self.ocr_boxes(image) if b.confidence is None or b.confidence >= min_conf
        ]
        lines = split_label_columns(group_into_lines(boxes))
        blocks = [Block(text=ln.text, bbox=ln.bbox, confidence=ln.confidence) for ln in lines]
        return lines_to_text(lines), blocks

    def _parse(self, path: Path) -> ParsedDocument:
        pages = []
        confidences: list[float] = []
        for number, image in enumerate(iter_page_images(path, self.params.dpi), start=1):
            text, blocks = self.ocr_image(image)
            confidences.extend(b.confidence for b in blocks if b.confidence is not None)
            pages.append(
                Page(
                    number=number,
                    text=text,
                    blocks=blocks,
                    ocr=True,
                    width=image.width,
                    height=image.height,
                )
            )
            log.debug("%s OCR page %d: %d lines", self.name, number, len(blocks))
        meta = {
            "engine": self.name,
            "mean_confidence": round(float(np.mean(confidences)), 4) if confidences else None,
        }
        return ParsedDocument(source=path.name, parser=self.name, pages=pages, metadata=meta)


# --------------------------------------------------------------------------- Tesseract


class TesseractParams(OCRParams):
    lang: str = Field("eng", description="Tesseract language code(s), e.g. 'eng+fra'")
    psm: int = Field(3, ge=0, le=13, description="Page segmentation mode (3 = automatic)")


@registry.register(
    "tesseract",
    label="Tesseract OCR",
    description="Classic open-source OCR. Needs the tesseract binary on PATH.",
    requires=("pytesseract", "PIL"),
    demo_safe=True,
    tags=("ocr",),
)
class TesseractParser(BaseOCRParser):
    Params = TesseractParams
    params: TesseractParams

    def ocr_boxes(self, image: Image) -> list[OCRBox]:
        import pytesseract

        try:
            data = pytesseract.image_to_data(
                image,
                lang=self.params.lang,
                config=f"--psm {self.params.psm}",
                output_type=pytesseract.Output.DICT,
            )
        except pytesseract.TesseractNotFoundError as exc:
            raise ComponentUnavailableError(
                "Tesseract binary not found. Install it (Windows: UB-Mannheim build; "
                "Linux: apt install tesseract-ocr) and make sure it is on PATH"
            ) from exc
        boxes = []
        for i, word in enumerate(data["text"]):
            conf = float(data["conf"][i])
            if not word.strip() or conf < 0:
                continue
            x, y, w, h = (data[k][i] for k in ("left", "top", "width", "height"))
            boxes.append(OCRBox(word, x, y, x + w, y + h, conf / 100.0))
        return boxes


# --------------------------------------------------------------------------- EasyOCR


class EasyOCRParams(OCRParams):
    languages: list[str] = Field(default_factory=lambda: ["en"])
    gpu: bool = False


@registry.register(
    "easyocr",
    label="EasyOCR",
    description="Deep-learning OCR (CRAFT + CRNN), 80+ languages.",
    requires=("easyocr",),
    demo_safe=True,
    tags=("ocr", "deep-learning"),
)
class EasyOCRParser(BaseOCRParser):
    Params = EasyOCRParams
    params: EasyOCRParams

    def _reader(self):
        langs, gpu = tuple(self.params.languages), self.params.gpu

        def load():
            import easyocr

            log.info("Loading EasyOCR reader %s (gpu=%s)", langs, gpu)
            return easyocr.Reader(list(langs), gpu=gpu, verbose=False)

        return model_cache.get_or_create(("easyocr", langs, gpu), load)

    def ocr_boxes(self, image: Image) -> list[OCRBox]:
        results = self._reader().readtext(np.asarray(image))
        boxes = []
        for points, text, conf in results:
            xs, ys = [p[0] for p in points], [p[1] for p in points]
            boxes.append(OCRBox(text, min(xs), min(ys), max(xs), max(ys), float(conf)))
        return boxes


# --------------------------------------------------------------------------- PaddleOCR


class PaddleParams(OCRParams):
    lang: str = "en"
    use_textline_orientation: bool = True


@registry.register(
    "paddleocr",
    label="PaddleOCR",
    description="PP-OCR: very accurate on receipts, invoices and rotated text.",
    requires=("paddleocr", "paddle"),
    gpu_recommended=True,
    tags=("ocr", "deep-learning"),
)
class PaddleOCRParser(BaseOCRParser):
    Params = PaddleParams
    params: PaddleParams

    def _engine(self):
        lang, orient = self.params.lang, self.params.use_textline_orientation

        def load():
            from paddleocr import PaddleOCR

            log.info("Loading PaddleOCR (lang=%s)", lang)
            return PaddleOCR(lang=lang, use_textline_orientation=orient)

        return model_cache.get_or_create(("paddleocr", lang, orient), load)

    def ocr_boxes(self, image: Image) -> list[OCRBox]:
        # PaddleOCR expects BGR arrays (OpenCV convention)
        array = np.asarray(image)[:, :, ::-1].copy()
        boxes = []
        for res in self._engine().predict(array):
            for text, score, box in zip(
                res["rec_texts"], res["rec_scores"], res["rec_boxes"], strict=False
            ):
                x0, y0, x1, y1 = (float(v) for v in box)
                boxes.append(OCRBox(text, x0, y0, x1, y1, float(score)))
        return boxes
