"""Document classifiers.

* ``keyword``: weighted keyword lexicon + softmax. No models, instant, works
  in the CPU demo, and is easy to extend with your own labels.
* ``llm-zero-shot``: asks any configured LLM to pick one label.
* ``roberta-rvlcdip`` / ``dit-rvlcdip``: transformer models fine-tuned on
  RVL-CDIP (400k scanned documents, 16 classes). RoBERTa reads the parsed
  text; DiT looks at the rendered first page. Ported from IDC_IDP, loaded
  once per process through the shared model cache.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from functools import cached_property
from pathlib import Path
from typing import ClassVar

from pydantic import BaseModel, ConfigDict, Field

from app.algorithms.jsonscan import extract_json_object
from app.components.base import LLM, Classifier
from app.components.registry import registry
from app.core.exceptions import ExternalServiceError, InvalidInputError
from app.core.logging import get_logger
from app.core.model_cache import model_cache
from app.domain.models import ChatMessage, ParsedDocument

log = get_logger(__name__)

MAX_CLASSIFY_CHARS = 20_000

#: label -> (keyword, weight). Multi-word keywords are matched as phrases.
DEFAULT_LEXICON: dict[str, list[tuple[str, float]]] = {
    "invoice": [
        ("invoice", 3),
        ("bill to", 2),
        ("invoice number", 2),
        ("due date", 1.5),
        ("subtotal", 1),
        ("tax", 0.5),
        ("amount due", 1.5),
        ("gst", 1),
        ("qty", 0.5),
    ],
    "receipt": [
        ("receipt", 3),
        ("cashier", 2),
        ("change due", 2),
        ("thank you for", 1),
        ("paid", 1),
        ("cash", 1),
        ("card", 0.5),
        ("store", 1),
    ],
    "purchase_order": [
        ("purchase order", 3),
        ("po number", 2),
        ("ship to", 1.5),
        ("vendor", 1),
        ("order date", 1),
        ("delivery date", 1),
    ],
    "bank_statement": [
        ("statement", 1.5),
        ("account number", 2),
        ("opening balance", 2.5),
        ("closing balance", 2.5),
        ("withdrawal", 1.5),
        ("deposit", 1.5),
        ("transaction", 1),
        ("ifsc", 2),
    ],
    "resume": [
        ("resume", 3),
        ("curriculum vitae", 3),
        ("experience", 1.5),
        ("education", 1.5),
        ("skills", 1.5),
        ("projects", 1),
        ("linkedin", 1.5),
        ("certifications", 1),
    ],
    "letter": [
        ("dear", 2),
        ("sincerely", 2.5),
        ("regards", 1.5),
        ("yours faithfully", 2.5),
        ("to whom it may concern", 3),
    ],
    "email": [
        ("from:", 1.5),
        ("to:", 1),
        ("subject:", 2.5),
        ("cc:", 2),
        ("sent:", 2),
        ("wrote:", 1.5),
    ],
    "contract": [
        ("agreement", 2.5),
        ("party", 1),
        ("parties", 1.5),
        ("hereby", 1.5),
        ("terms and conditions", 1.5),
        ("witness whereof", 3),
        ("governing law", 2.5),
    ],
    "scientific_paper": [
        ("abstract", 2.5),
        ("introduction", 1),
        ("references", 1.5),
        ("et al", 2),
        ("methodology", 1.5),
        ("conclusion", 1),
        ("doi", 2),
    ],
    "form": [
        ("please fill", 2),
        ("signature", 1.5),
        ("applicant", 2),
        ("date of birth", 2),
        ("checkbox", 1),
        ("form", 1.5),
    ],
}


def _phrase_regex(phrase: str) -> re.Pattern[str]:
    body = r"\s+".join(re.escape(w) for w in phrase.split())
    left = r"\b" if phrase[0].isalnum() else ""
    right = r"\b" if phrase[-1].isalnum() else ""
    return re.compile(left + body + right, re.IGNORECASE)


def softmax(scores: dict[str, float], temperature: float) -> dict[str, float]:
    if not scores:
        return {}
    top = max(scores.values())
    exp = {k: math.exp((v - top) / temperature) for k, v in scores.items()}
    total = sum(exp.values())
    return {k: v / total for k, v in exp.items()}


class KeywordParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    temperature: float = Field(1.0, gt=0.0, le=10.0, description="Lower = more decisive")
    other_threshold: float = Field(
        1.5, ge=0.0, le=20.0, description="Score a label must beat to win over 'other'"
    )
    extra_labels: dict[str, list[str]] = Field(
        default_factory=dict,
        description='Your own labels: {"payslip": ["salary", "net pay", "earnings"]}',
    )


@registry.register(
    "keyword",
    label="Keyword lexicon",
    description="Weighted keyword scoring with a softmax. No models: instant and explainable.",
    demo_safe=True,
    tags=("fast", "rules"),
)
class KeywordClassifier(Classifier):
    """score(label) = sum(weight x log(1 + count)) over the label's keywords;
    an 'other' label with a fixed score catches documents nothing matches."""

    Params = KeywordParams
    params: KeywordParams

    @cached_property
    def _compiled(self) -> dict[str, list[tuple[re.Pattern[str], float]]]:
        lexicon = {k: list(v) for k, v in DEFAULT_LEXICON.items()}
        for label, words in self.params.extra_labels.items():
            lexicon.setdefault(label, []).extend((w, 2.0) for w in words if w.strip())
        return {
            label: [(_phrase_regex(w), weight) for w, weight in words]
            for label, words in lexicon.items()
        }

    def _scores(
        self, document: ParsedDocument, path: Path | None, llm: LLM | None
    ) -> dict[str, float]:
        text = document.text[:MAX_CLASSIFY_CHARS]
        raw = {
            label: sum(w * math.log1p(len(rx.findall(text))) for rx, w in words)
            for label, words in self._compiled.items()
        }
        raw["other"] = self.params.other_threshold
        return softmax(raw, self.params.temperature)


class LLMClassifierParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    labels: list[str] = Field(
        default_factory=lambda: [*DEFAULT_LEXICON, "other"], min_length=2, max_length=40
    )
    max_chars: int = Field(4000, ge=200, le=50_000, description="Document text sent to the LLM")


@registry.register(
    "llm-zero-shot",
    label="LLM zero-shot",
    description="Asks the selected LLM to choose a label. Any label set, no training.",
    demo_safe=True,
    tags=("llm",),
)
class LLMZeroShotClassifier(Classifier):
    Params = LLMClassifierParams
    params: LLMClassifierParams
    requires_llm = True

    def _scores(
        self, document: ParsedDocument, path: Path | None, llm: LLM | None
    ) -> dict[str, float]:
        if llm is None:
            raise InvalidInputError("The llm-zero-shot classifier needs an LLM")
        labels = self.params.labels
        prompt = (
            f"Classify the document into exactly one of these types: {', '.join(labels)}.\n"
            'Reply with JSON only: {"label": "<one type>", "confidence": <0..1>}\n\n'
            f"Document:\n<<<\n{document.text[: self.params.max_chars]}\n>>>"
        )
        reply = llm.complete([ChatMessage(role="user", content=prompt)])
        data = extract_json_object(reply) or {}
        label = self._closest(str(data.get("label") or reply), labels)
        if label is None:
            raise ExternalServiceError(f"The LLM did not answer with a known label: {reply[:200]}")
        try:
            confidence = min(max(float(data.get("confidence", 0.7)), 0.0), 1.0)
        except (TypeError, ValueError):
            confidence = 0.7
        rest = (1 - confidence) / max(len(labels) - 1, 1)
        return {lab: (confidence if lab == label else rest) for lab in labels}

    @staticmethod
    def _closest(answer: str, labels: Sequence[str]) -> str | None:
        norm = re.sub(r"[^a-z0-9]+", " ", answer.lower()).strip()
        for label in labels:  # exact label first, then a label mentioned in the reply
            if norm == re.sub(r"[^a-z0-9]+", " ", label.lower()).strip():
                return label
        for label in sorted(labels, key=len, reverse=True):
            if re.sub(r"[^a-z0-9]+", " ", label.lower()).strip() in norm:
                return label
        return None


# --------------------------------------------------------------------------- transformers


def _softmax_labels(logits, id2label: dict[int, str]) -> dict[str, float]:
    import torch

    probs = torch.softmax(logits[0], dim=-1).tolist()
    return {id2label[i].replace(" ", "_"): float(p) for i, p in enumerate(probs)}


class HFTextParams(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())
    model_name: str = "jitendracheripally/RoBERTa-RVL-CDIP-FineTune"
    max_length: int = Field(512, ge=32, le=4096)


@registry.register(
    "roberta-rvlcdip",
    label="RoBERTa (RVL-CDIP, text)",
    description="Transformer fine-tuned on RVL-CDIP; classifies from the parsed text.",
    requires=("transformers", "torch"),
    gpu_recommended=True,
    tags=("transformer",),
)
class HFTextClassifier(Classifier):
    Params: ClassVar[type[BaseModel]] = HFTextParams
    params: HFTextParams

    def _model(self):
        name = self.params.model_name

        def load():
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            log.info("Loading text classifier %s", name)
            tokenizer = AutoTokenizer.from_pretrained(name)
            model = AutoModelForSequenceClassification.from_pretrained(name).eval()
            return tokenizer, model

        return model_cache.get_or_create(("text-classifier", name), load)

    def _scores(
        self, document: ParsedDocument, path: Path | None, llm: LLM | None
    ) -> dict[str, float]:
        import torch

        text = document.text[:MAX_CLASSIFY_CHARS]
        if not text.strip():
            raise InvalidInputError("The document has no text to classify; try an OCR parser")
        tokenizer, model = self._model()
        inputs = tokenizer(
            text, truncation=True, max_length=self.params.max_length, return_tensors="pt"
        )
        with torch.no_grad():
            logits = model(**inputs).logits
        return _softmax_labels(logits, model.config.id2label)


class HFImageParams(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())
    model_name: str = "microsoft/dit-base-finetuned-rvlcdip"
    dpi: int = Field(100, ge=50, le=300, description="Render resolution of the first page")


@registry.register(
    "dit-rvlcdip",
    label="DiT (RVL-CDIP, image)",
    description="Document Image Transformer; classifies the look of the first page.",
    requires=("transformers", "torch", "PIL", "pymupdf"),
    gpu_recommended=True,
    tags=("transformer", "vision"),
)
class HFImageClassifier(Classifier):
    Params: ClassVar[type[BaseModel]] = HFImageParams
    params: HFImageParams

    def _model(self):
        name = self.params.model_name

        def load():
            from transformers import AutoImageProcessor, AutoModelForImageClassification

            log.info("Loading image classifier %s", name)
            processor = AutoImageProcessor.from_pretrained(name)
            model = AutoModelForImageClassification.from_pretrained(name).eval()
            return processor, model

        return model_cache.get_or_create(("image-classifier", name), load)

    def _scores(
        self, document: ParsedDocument, path: Path | None, llm: LLM | None
    ) -> dict[str, float]:
        import torch

        from app.components.parsers.ocr import iter_page_images

        if path is None:
            raise InvalidInputError("The image classifier needs the original file")
        if path.suffix.lower() not in {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}:
            raise InvalidInputError("The image classifier only reads PDFs and images")
        image = next(iter_page_images(path, self.params.dpi), None)
        if image is None:
            raise InvalidInputError("The document has no pages")
        processor, model = self._model()
        inputs = processor(images=image, return_tensors="pt")
        with torch.no_grad():
            logits = model(**inputs).logits
        return _softmax_labels(logits, model.config.id2label)
