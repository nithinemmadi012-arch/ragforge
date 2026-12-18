"""Field extractors (Strategy), all finished by the shared grounding step.

* ``regex``: label-proximity rules. For each field it looks for the labels a
  document prints next to the value ("Invoice #:", "Total Amount"), then reads
  a value of the right type after the label, on the same line or the next.
  Deterministic, instant, no model.
* ``llm``: one prompt for all fields, JSON answer (ported from IDC_IDP, now
  with field types/descriptions and robust JSON recovery).
* ``hybrid`` (Chain of Responsibility): rules first; only the fields the rules
  missed or got in the wrong type go to the LLM. Fewer tokens, fewer
  hallucinations, and still complete when rules fall short.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.algorithms.fieldtypes import FIND_PATTERNS, FieldType, normalize
from app.algorithms.jsonscan import extract_json_object
from app.components.base import LLM, Extractor
from app.components.registry import registry
from app.core.exceptions import ExternalServiceError, InvalidInputError
from app.core.logging import get_logger
from app.domain.idp import FieldCandidate, FieldSpec
from app.domain.models import ChatMessage, ParsedDocument

log = get_logger(__name__)

# Where a string value ends: a wide gap, a tab, a " | ", or the next "Label:"
_CUT = re.compile(r"\s{2,}|\t|\s\|\s|\s(?=[A-Z][A-Za-z.#/ ]{0,24}:)")
_LEAD = re.compile(r"^[\s:#\-\u2013\u2014=.|]+")
_COLON_AFTER = re.compile(r"^\s*[:#\-\u2013\u2014=]")
_GAP_BEFORE = re.compile(r"(?:\s{2,}|\t|\|)\s*$")
_NEXT_LABEL = re.compile(r"\s(?=[A-Z][A-Za-z.#/ ]{0,24}:)")
_LABELS_ONLY = re.compile(r"(?:\s*[A-Za-z][\w .#/]{0,24}:)+\s*")
MAX_STRING_VALUE = 200


def label_regex(label: str) -> re.Pattern[str]:
    words = label.split()
    body = r"[\s_]+".join(re.escape(w) for w in words)
    left = r"(?<![A-Za-z0-9])" if label[0].isalnum() else ""
    right = r"(?![A-Za-z0-9])" if label[-1].isalnum() else ""
    return re.compile(left + body + right, re.IGNORECASE)


def only_labels(text: str) -> bool:
    """True for text like "Client:" or "Tax Id: Ref:": more labels, no value."""
    return bool(_LABELS_ONLY.fullmatch(text))


def value_in(text: str, field_type: FieldType) -> str | None:
    """The value of ``field_type`` written in ``text``.

    Strings end at the next gap or "Label:". For money, the text up to the
    next "Label:" may hold several amounts ("Total  5,640.17  564.02
    6,204.19"); the last one is the line's final figure, so it wins.
    """
    if field_type == FieldType.STRING:
        segment = _CUT.split(text.strip(), maxsplit=1)[0]
        value = segment.strip(" :;,-")
        if not value or len(value) > MAX_STRING_VALUE or segment.rstrip().endswith(":"):
            return None
        return value
    if field_type == FieldType.MONEY:
        segment = _NEXT_LABEL.split(text, maxsplit=1)[0]
        amounts = [
            m.group().strip()
            for m in FIND_PATTERNS[field_type].finditer(segment)
            if any(ch.isdigit() for ch in m.group())
        ]
        return amounts[-1] if amounts else None
    match = FIND_PATTERNS[field_type].search(text)
    if not match:
        return None
    value = match.group().strip()
    return value if any(ch.isdigit() for ch in value) or field_type == FieldType.EMAIL else None


@dataclass
class _Hit:
    score: float
    candidate: FieldCandidate


class RegexParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    search_next_line: bool = Field(
        True, description="Read the value from the next line when the label ends its line"
    )


@registry.register(
    "regex",
    label="Rules (labels + patterns)",
    description="Finds each field's label and reads a typed value next to it. No model.",
    demo_safe=True,
    tags=("fast", "rules"),
)
class RegexExtractor(Extractor):
    Params = RegexParams
    params: RegexParams

    def _candidates(
        self, document: ParsedDocument, fields: Sequence[FieldSpec], llm: LLM | None
    ) -> dict[str, FieldCandidate]:
        pages = [(p.number, p.text.splitlines()) for p in document.pages]
        out: dict[str, FieldCandidate] = {}
        for spec in fields:
            found = self._by_pattern(spec, document) or self._by_label(spec, pages)
            if found is None and spec.type in (FieldType.EMAIL, FieldType.PHONE):
                found = self._anywhere(spec, document)
            if found is not None:
                out[spec.name] = found
        return out

    @staticmethod
    def _by_pattern(spec: FieldSpec, document: ParsedDocument) -> FieldCandidate | None:
        if not spec.pattern:
            return None
        rx = re.compile(spec.pattern, re.IGNORECASE | re.MULTILINE)
        for page in document.pages:
            if match := rx.search(page.text):
                value = match.group(1) if rx.groups else match.group()
                return FieldCandidate(value, 0.95, "pattern", page.number)
        return None

    def _by_label(
        self, spec: FieldSpec, pages: list[tuple[int, list[str]]]
    ) -> FieldCandidate | None:
        best: _Hit | None = None
        for label in spec.labels:
            rx = label_regex(label)
            short = len(label.replace(" ", "")) <= 3
            for page_no, lines in pages:
                for i, line in enumerate(lines):
                    for match in rx.finditer(line):
                        hit = self._read_after(spec, label, short, match, line, lines, i, page_no)
                        if hit and (best is None or hit.score > best.score):
                            best = hit
        return best.candidate if best else None

    def _read_after(
        self,
        spec: FieldSpec,
        label: str,
        short: bool,
        match: re.Match[str],
        line: str,
        lines: list[str],
        i: int,
        page_no: int,
    ) -> _Hit | None:
        after = line[match.end() :]
        has_colon = bool(_COLON_AFTER.match(after))
        if short and not has_colon:  # "to", "re", "tel" only count as "To:"
            return None
        before = line[: match.start()]
        at_start = not before.strip() or bool(_GAP_BEFORE.search(before))
        same_line = True
        rest = _LEAD.sub("", after)
        value = None if only_labels(rest) else value_in(rest, spec.type)
        if (
            value is None
            and (not rest.strip() or only_labels(rest))
            and self.params.search_next_line
        ):
            nxt = next((ln for ln in lines[i + 1 : i + 3] if ln.strip()), None)
            if nxt is not None:
                value, same_line = value_in(nxt, spec.type), False
        if value is None:
            return None
        score = len(label) + 5 * at_start + 3 * has_colon + 2 * same_line
        confidence = (0.9 if has_colon else 0.8) - (0 if same_line else 0.05)
        return _Hit(score, FieldCandidate(value, confidence, "regex", page_no))

    @staticmethod
    def _anywhere(spec: FieldSpec, document: ParsedDocument) -> FieldCandidate | None:
        for page in document.pages:
            if value := value_in(page.text, spec.type):
                return FieldCandidate(value, 0.6, "regex", page.number)
        return None


# --------------------------------------------------------------------------- LLM

SYSTEM_PROMPT = (
    "You are a precise information extraction engine for business documents. "
    "Return ONE JSON object and nothing else. Use exactly the field names given as keys. "
    "Copy each value from the document as it is written (keep currency symbols and the "
    "original date format). Use null when the document does not contain the field. "
    "Never guess or compute values."
)


class LLMExtractorParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    max_chars: int = Field(12_000, ge=500, le=200_000, description="Document text sent")
    base_confidence: float = Field(0.75, ge=0.0, le=1.0, description="Belief in LLM answers")


def _as_text(value: Any) -> str | None:
    if value is None or isinstance(value, bool):
        return None if value is None else str(value).lower()
    if isinstance(value, (int, float, str)):
        return str(value).strip() or None
    if isinstance(value, list):
        return ", ".join(t for v in value if (t := _as_text(v))) or None
    return json.dumps(value, ensure_ascii=False)


def _key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


@registry.register(
    "llm",
    label="LLM (JSON)",
    description="One prompt for all fields; the selected LLM answers in JSON.",
    demo_safe=True,
    tags=("llm",),
)
class LLMExtractor(Extractor):
    Params = LLMExtractorParams
    params: LLMExtractorParams
    requires_llm = True

    def build_prompt(self, document: ParsedDocument, fields: Sequence[FieldSpec]) -> str:
        lines = []
        for f in fields:
            hint = f.description or ""
            if f.aliases:
                hint += f" (may be labelled: {', '.join(f.aliases[:5])})"
            lines.append(f"- {f.name} ({f.type.value}){': ' + hint.strip() if hint else ''}")
        body, used = [], 0
        for page in document.pages:
            chunk = f"--- page {page.number} ---\n{page.text.strip()}\n"
            if used + len(chunk) > self.params.max_chars:
                body.append(chunk[: max(0, self.params.max_chars - used)])
                break
            body.append(chunk)
            used += len(chunk)
        skeleton = json.dumps({f.name: "..." for f in fields})
        return (
            "Fields to extract:\n" + "\n".join(lines) + f"\n\nAnswer shape: {skeleton}\n\n"
            "Document:\n<<<\n" + "".join(body) + ">>>"
        )

    def _candidates(
        self, document: ParsedDocument, fields: Sequence[FieldSpec], llm: LLM | None
    ) -> dict[str, FieldCandidate]:
        if llm is None:
            raise InvalidInputError("The llm extractor needs an LLM")
        if not fields:
            return {}
        reply = llm.complete(
            [
                ChatMessage(role="system", content=SYSTEM_PROMPT),
                ChatMessage(role="user", content=self.build_prompt(document, fields)),
            ]
        )
        data = extract_json_object(reply)
        if data is None:
            raise ExternalServiceError(f"The LLM did not return JSON: {reply[:200]!r}")
        by_key = {_key(k): v for k, v in data.items()}
        out: dict[str, FieldCandidate] = {}
        for spec in fields:
            value = _as_text(data.get(spec.name, by_key.get(_key(spec.name))))
            if value and value.lower() not in {"null", "none", "n/a", "not found"}:
                out[spec.name] = FieldCandidate(value, self.params.base_confidence, "llm")
        return out


# --------------------------------------------------------------------------- hybrid


class HybridParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    llm_max_chars: int = Field(12_000, ge=500, le=200_000)


@registry.register(
    "hybrid",
    label="Hybrid (rules, then LLM)",
    description="Rules first; only fields they miss go to the LLM. Works without an LLM too.",
    demo_safe=True,
    tags=("rules", "llm"),
)
class HybridExtractor(Extractor):
    Params = HybridParams
    params: HybridParams

    @cached_property
    def _rules(self) -> RegexExtractor:
        return RegexExtractor(settings=self.settings, name="regex")

    @cached_property
    def _llm(self) -> LLMExtractor:
        params = LLMExtractorParams.model_validate({"max_chars": self.params.llm_max_chars})
        return LLMExtractor(params, settings=self.settings, name="llm")

    def _candidates(
        self, document: ParsedDocument, fields: Sequence[FieldSpec], llm: LLM | None
    ) -> dict[str, FieldCandidate]:
        found = self._rules._candidates(document, fields, None)
        missing = [
            f
            for f in fields
            if f.name not in found or not normalize(found[f.name].raw, f.type).valid
        ]
        if missing and llm is not None:
            log.info("Hybrid extractor: asking the LLM for %d field(s)", len(missing))
            found.update(self._llm._candidates(document, missing, llm))
        return found
