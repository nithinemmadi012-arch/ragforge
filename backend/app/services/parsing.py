"""Parser Lab: run one file through several parsers and compare the results."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from app.components.registry import ComponentRegistry
from app.core.config import Settings
from app.core.exceptions import InvalidInputError, RAGForgeError
from app.core.logging import get_logger, request_id_var
from app.domain.models import ComponentChoice, new_id
from app.infra.storage import UploadStorage

log = get_logger(__name__)

MAX_PARSERS = 8


class ParsingService:
    def __init__(
        self, registry: ComponentRegistry, storage: UploadStorage, settings: Settings
    ) -> None:
        self.registry = registry
        self.storage = storage
        self.settings = settings

    def compare(self, filename: str, data: bytes, parsers: list[ComponentChoice]) -> dict[str, Any]:
        if not parsers:
            raise InvalidInputError("Choose at least one parser")
        if len(parsers) > MAX_PARSERS:
            raise InvalidInputError(f"At most {MAX_PARSERS} parsers per comparison")
        folder = f"_lab_{new_id()}"
        path, kind = self.storage.save(data, filename, folder=folder, file_id="input")
        request_id = request_id_var.get()

        def run(choice: ComponentChoice) -> dict[str, Any]:
            token = request_id_var.set(request_id)
            started = time.perf_counter()
            try:
                parser = self.registry.parser(choice.name, choice.params, settings=self.settings)
                doc = parser.parse(path)
                return {
                    "parser": choice.name,
                    "ok": True,
                    "elapsed_ms": doc.elapsed_ms,
                    "page_count": doc.page_count,
                    "char_count": len(doc.text),
                    "ocr_pages": sum(p.ocr for p in doc.pages),
                    "tables": doc.tables,
                    "metadata": doc.metadata,
                    "pages": [
                        {"number": p.number, "text": p.text, "ocr": p.ocr, "blocks": len(p.blocks)}
                        for p in doc.pages
                    ],
                }
            except RAGForgeError as exc:
                return self._failure(choice.name, exc.message, started)
            except Exception as exc:
                log.exception("Parser %s crashed in Parser Lab", choice.name)
                return self._failure(choice.name, f"{type(exc).__name__}: {exc}", started)
            finally:
                request_id_var.reset(token)

        try:
            # Parsers are independent, so run them concurrently; results keep request order
            with ThreadPoolExecutor(max_workers=min(len(parsers), 4)) as pool:
                results = list(pool.map(run, parsers))
        finally:
            self.storage.delete_folder(folder)
        log.info(
            "Parser Lab on %r: %s",
            filename,
            {r["parser"]: f"{r['elapsed_ms']:.0f}ms" if r["ok"] else "failed" for r in results},
        )
        return {"filename": filename, "content_type": kind.content_type, "results": results}

    @staticmethod
    def _failure(name: str, message: str, started: float) -> dict[str, Any]:
        return {
            "parser": name,
            "ok": False,
            "error": message,
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
        }
