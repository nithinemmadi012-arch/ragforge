"""Layout / table aware and hosted parsers, plus plain-text and DOCX."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from app.components.base import Parser
from app.components.parsers.pymupdf_parser import IMAGE_EXTENSIONS
from app.components.registry import registry
from app.core.exceptions import ExternalServiceError
from app.core.logging import get_logger
from app.core.model_cache import model_cache
from app.domain.models import Block, BlockType, Page, ParsedDocument

log = get_logger(__name__)


def rows_to_markdown(rows: list[list[str | None]]) -> str:
    """Render a table (first row = header) as GitHub markdown."""
    clean = [
        [(cell or "").replace("\n", " ").replace("|", "\\|").strip() for cell in row]
        for row in rows
        if row and any(cell for cell in row)
    ]
    if not clean:
        return ""
    width = max(len(r) for r in clean)
    clean = [r + [""] * (width - len(r)) for r in clean]
    header, *body = clean
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * width]
    lines += ["| " + " | ".join(r) + " |" for r in body]
    return "\n".join(lines)


# --------------------------------------------------------------------------- pdfplumber


class PdfPlumberParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    extract_tables: bool = Field(True, description="Append detected tables as markdown")
    layout: bool = Field(False, description="Preserve horizontal layout with spacing")


@registry.register(
    "pdfplumber",
    label="pdfplumber (tables)",
    description="Precise character-level PDF extraction with table detection.",
    requires=("pdfplumber",),
    demo_safe=True,
    tags=("pdf", "tables"),
)
class PdfPlumberParser(Parser):
    Params = PdfPlumberParams
    params: PdfPlumberParams

    def _parse(self, path: Path) -> ParsedDocument:
        import pdfplumber

        pages, all_tables = [], []
        with pdfplumber.open(path) as pdf:
            for number, page in enumerate(pdf.pages, start=1):
                text = page.extract_text(layout=self.params.layout) or ""
                blocks = [Block(text=text)] if text.strip() else []
                if self.params.extract_tables:
                    for table in page.extract_tables():
                        md = rows_to_markdown(table)
                        if md:
                            all_tables.append(md)
                            blocks.append(Block(text=md, type=BlockType.TABLE))
                            text += "\n\n" + md
                pages.append(
                    Page(
                        number=number,
                        text=text.strip(),
                        blocks=blocks,
                        width=float(page.width),
                        height=float(page.height),
                    )
                )
        return ParsedDocument(
            source=path.name,
            parser=self.name,
            pages=pages,
            tables=all_tables,
            metadata={"tables": len(all_tables)},
        )


# --------------------------------------------------------------------------- Docling


class DoclingParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    do_ocr: bool = Field(True, description="OCR bitmap regions")
    do_table_structure: bool = Field(True, description="Run the TableFormer model")


@registry.register(
    "docling",
    label="Docling (layout → markdown)",
    description="IBM Docling: layout analysis, reading order, tables, exported as "
    "markdown. Best quality, slowest on CPU.",
    requires=("docling",),
    gpu_recommended=True,
    tags=("layout", "tables"),
)
class DoclingParser(Parser):
    Params = DoclingParams
    params: DoclingParams
    supported_extensions = frozenset({".pdf", ".docx", ".pptx", ".html", ".md"}) | IMAGE_EXTENSIONS

    def _converter(self):
        p = self.params

        def load():
            import os

            os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # torch/openmp clash on Windows
            from docling.datamodel.base_models import InputFormat
            from docling.datamodel.pipeline_options import PdfPipelineOptions
            from docling.document_converter import DocumentConverter, PdfFormatOption

            opts = PdfPipelineOptions(do_ocr=p.do_ocr, do_table_structure=p.do_table_structure)
            log.info(
                "Loading Docling converter (ocr=%s, tables=%s)", p.do_ocr, p.do_table_structure
            )
            return DocumentConverter(
                format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
            )

        return model_cache.get_or_create(("docling", p.do_ocr, p.do_table_structure), load)

    def _parse(self, path: Path) -> ParsedDocument:
        doc = self._converter().convert(path).document
        page_numbers = sorted(getattr(doc, "pages", {}) or {}) or [None]
        pages = []
        for i, page_no in enumerate(page_numbers, start=1):
            md = doc.export_to_markdown(page_no=page_no) if page_no else doc.export_to_markdown()
            pages.append(Page(number=page_no or i, text=md.strip()))
        tables = []
        for table in getattr(doc, "tables", []):
            try:
                tables.append(table.export_to_markdown(doc=doc))
            except TypeError:  # older docling-core signature
                tables.append(table.export_to_markdown())
        return ParsedDocument(
            source=path.name,
            parser=self.name,
            pages=pages,
            tables=tables,
            metadata={"format": "markdown", "tables": len(tables)},
        )


# --------------------------------------------------------------------------- LlamaParse


class LlamaParseParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    result_type: str = Field("markdown", description="markdown | text")
    language: str = "en"


@registry.register(
    "llamaparse",
    label="LlamaParse (API)",
    description="LlamaIndex's hosted GenAI parser. Needs RAGFORGE_LLAMA_CLOUD_API_KEY.",
    requires=("llama_parse",),
    secrets=("llama_cloud_api_key",),
    tags=("api",),
)
class LlamaParseParser(Parser):
    Params = LlamaParseParams
    params: LlamaParseParams
    supported_extensions = frozenset({".pdf", ".docx", ".pptx"}) | IMAGE_EXTENSIONS

    def _parse(self, path: Path) -> ParsedDocument:
        from llama_parse import LlamaParse

        client = LlamaParse(
            api_key=self.settings.secret("llama_cloud_api_key"),
            result_type=self.params.result_type,
            language=self.params.language,
            split_by_page=True,
            verbose=False,
        )
        try:
            documents = client.load_data(str(path))
        except Exception as exc:
            raise ExternalServiceError(f"LlamaParse failed: {exc}") from exc
        pages = [Page(number=i, text=d.text.strip()) for i, d in enumerate(documents, start=1)]
        return ParsedDocument(
            source=path.name,
            parser=self.name,
            pages=pages,
            metadata={"format": self.params.result_type},
        )


# --------------------------------------------------------------------------- plain text / DOCX


@registry.register(
    "plain-text",
    label="Plain text / Markdown",
    description="Reads .txt and .md files as-is (one page).",
    demo_safe=True,
)
class PlainTextParser(Parser):
    supported_extensions = frozenset({".txt", ".md"})

    def _parse(self, path: Path) -> ParsedDocument:
        text = path.read_text(encoding="utf-8", errors="replace")
        return ParsedDocument(source=path.name, parser=self.name, pages=[Page(number=1, text=text)])


@registry.register(
    "docx",
    label="Word (.docx)",
    description="Paragraphs and tables from Word documents via python-docx.",
    requires=("docx",),
    demo_safe=True,
)
class DocxParser(Parser):
    supported_extensions = frozenset({".docx"})

    def _parse(self, path: Path) -> ParsedDocument:
        from docx import Document

        document = Document(str(path))
        blocks = [
            Block(
                text=p.text,
                type=BlockType.TITLE
                if p.style is not None and (p.style.name or "").startswith("Heading")
                else BlockType.TEXT,
            )
            for p in document.paragraphs
            if p.text.strip()
        ]
        tables = [
            rows_to_markdown([[c.text for c in row.cells] for row in t.rows])
            for t in document.tables
        ]
        blocks += [Block(text=t, type=BlockType.TABLE) for t in tables if t]
        text = "\n\n".join(b.text for b in blocks)
        return ParsedDocument(
            source=path.name,
            parser=self.name,
            tables=tables,
            pages=[Page(number=1, text=text, blocks=blocks)],
        )
