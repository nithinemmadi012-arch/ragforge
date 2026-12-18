"""Document AI facade: parse -> classify -> pick fields -> extract -> ground.

One call handles one uploaded file. Nothing is stored: the file lives in a
temporary upload folder for the length of the request.
"""

from __future__ import annotations

import time

from app.components.base import LLM
from app.components.registry import ComponentRegistry
from app.core.config import Settings
from app.core.exceptions import InvalidInputError, NotFoundError, RAGForgeError
from app.core.logging import get_logger
from app.domain.idp import (
    MAX_FIELDS,
    Classification,
    FieldSpec,
    IdpRequest,
    IdpResult,
    IdpTemplate,
    PageText,
)
from app.domain.models import new_id
from app.idp.templates import TEMPLATES, template_for_label
from app.infra.storage import UploadStorage

log = get_logger(__name__)

MAX_PREVIEW_CHARS = 60_000


class IdpService:
    def __init__(
        self, registry: ComponentRegistry, storage: UploadStorage, settings: Settings
    ) -> None:
        self.registry = registry
        self.storage = storage
        self.settings = settings

    def templates(self) -> list[IdpTemplate]:
        return list(TEMPLATES.values())

    def process(self, filename: str, data: bytes, request: IdpRequest) -> IdpResult:
        # Build every component first, so a bad choice fails before any work
        parser = self.registry.parser(
            request.parser.name, request.parser.params, settings=self.settings
        )
        classifier = (
            self.registry.classifier(
                request.classifier.name, request.classifier.params, settings=self.settings
            )
            if request.classifier
            else None
        )
        extractor = self.registry.extractor(
            request.extractor.name, request.extractor.params, settings=self.settings
        )
        llm: LLM | None = (
            self.registry.llm(request.llm.name, request.llm.params, settings=self.settings)
            if request.llm
            else None
        )
        if llm is None:
            for component in (classifier, extractor):
                if component is not None and component.requires_llm:
                    raise InvalidInputError(
                        f"The {component.kind.value} '{component.name}' needs an LLM: pick one"
                    )
        if request.template and request.template != "auto" and request.template not in TEMPLATES:
            raise NotFoundError(
                f"Unknown template '{request.template}'",
                details={"available": sorted(TEMPLATES)},
            )

        folder = f"_idp_{new_id()}"
        path, kind = self.storage.save(data, filename, folder=folder, file_id="input")
        timings: dict[str, float] = {}
        warnings: list[str] = []
        started = time.perf_counter()
        try:
            t0 = time.perf_counter()
            document = parser.parse(path)
            timings["parse"] = self._ms(t0)
            if not document.text.strip():
                warnings.append("No text found. For scans, choose an OCR parser.")

            classification: Classification | None = None
            if classifier is not None:
                t0 = time.perf_counter()
                try:
                    classification = classifier.classify(document, path, llm)
                except RAGForgeError as exc:
                    # A failed classification should not cost the user the extraction
                    warnings.append(f"Classification skipped: {exc.message}")
                timings["classify"] = self._ms(t0)

            template_name, fields = self._fields(request, classification)
            t0 = time.perf_counter()
            extracted = extractor.extract(document, fields, llm)
            timings["extract"] = self._ms(t0)
        finally:
            self.storage.delete_folder(folder)
        timings["total"] = self._ms(started)

        found = sum(f.value is not None for f in extracted)
        log.info(
            "IDP %r: %s, %d/%d fields via %s in %.0f ms",
            filename,
            classification.label if classification else "unclassified",
            found,
            len(extracted),
            extractor.name,
            timings["total"],
        )
        return IdpResult(
            filename=filename,
            content_type=kind.content_type,
            parser=document.parser,
            page_count=document.page_count,
            ocr_pages=sum(p.ocr for p in document.pages),
            classification=classification,
            template=template_name,
            extractor=extractor.name,
            fields=extracted,
            pages=self._preview(document.pages),
            timings_ms=timings,
            warnings=warnings,
        )

    @staticmethod
    def _fields(
        request: IdpRequest, classification: Classification | None
    ) -> tuple[str | None, list[FieldSpec]]:
        """Custom fields win; otherwise the named template, or for "auto" the
        template that matches the predicted document type."""
        if request.fields:
            return None, request.fields
        if request.template == "auto":
            template = template_for_label(classification.label if classification else None)
        else:
            template = TEMPLATES[request.template or "generic"]
        return template.name, template.fields[:MAX_FIELDS]

    @staticmethod
    def _preview(pages) -> list[PageText]:
        out, used = [], 0
        for page in pages:
            text = page.text[: max(0, MAX_PREVIEW_CHARS - used)]
            used += len(text)
            out.append(PageText(number=page.number, text=text, ocr=page.ocr))
        return out

    @staticmethod
    def _ms(start: float) -> float:
        return round((time.perf_counter() - start) * 1000, 2)
