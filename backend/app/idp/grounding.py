"""Turn an extractor's raw proposal into a checked, located field.

``finalize`` is shared by every extractor (rules, LLM, hybrid), so they are
scored the same way:

    confidence = extractor belief x grounding similarity x type validity

* grounding: the value must be findable in the document text. Exact
  (case/space-insensitive) matches score 1.0; otherwise a Myers approximate
  search tolerates OCR noise. A value that cannot be found at all is most
  likely made up by an LLM, so its confidence is halved and flagged.
* validity: a "money" field that does not parse as an amount is kept, but
  marked invalid and down-weighted.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from app.algorithms.fieldtypes import FieldType, Normalized, normalize
from app.algorithms.fuzzy import best_match
from app.domain.idp import ExtractedField, FieldCandidate, FieldSpec
from app.domain.models import Page

MIN_SIMILARITY = 0.8
MAX_FUZZY_PATTERN = 200
MAX_FUZZY_TEXT = 100_000
SNIPPET_CONTEXT = 80
UNGROUNDED_FACTOR = 0.5
INVALID_FACTOR = 0.6


@dataclass(frozen=True)
class Grounding:
    page: int
    similarity: float
    match_text: str
    evidence: str


def _fold(text: str) -> tuple[str, list[int]]:
    """Lowercase and collapse whitespace, keeping a map from each folded
    character back to its index in the original text."""
    out: list[str] = []
    index: list[int] = []
    pending_space = False
    for i, ch in enumerate(text):
        if ch.isspace():
            pending_space = bool(out)
            continue
        if pending_space:
            out.append(" ")
            index.append(i - 1)
            pending_space = False
        out.append(ch.lower())
        index.append(i)
    return "".join(out), index


def _snippet(text: str, start: int, end: int) -> str:
    lo, hi = max(0, start - SNIPPET_CONTEXT), min(len(text), end + SNIPPET_CONTEXT)
    body = " ".join(text[lo:hi].split())
    return ("..." if lo > 0 else "") + body + ("..." if hi < len(text) else "")


def locate(
    variants: Sequence[str], pages: Sequence[Page], prefer_page: int | None = None
) -> Grounding | None:
    """Best place in the document where any of ``variants`` occurs."""
    best: Grounding | None = None
    ordered = sorted(pages, key=lambda p: p.number != prefer_page)
    folded_pages = [(page, *_fold(page.text)) for page in ordered]
    for variant in variants:
        needle, _ = _fold(variant)
        if len(needle) < 2:
            continue
        for page, hay, index in folded_pages:
            pos = hay.find(needle)
            if pos != -1:
                start, end = index[pos], index[pos + len(needle) - 1] + 1
                return Grounding(
                    page.number, 1.0, page.text[start:end], _snippet(page.text, start, end)
                )
            if len(needle) < 4 or len(needle) > MAX_FUZZY_PATTERN or len(hay) > MAX_FUZZY_TEXT:
                continue
            match = best_match(needle, hay)
            if match is None or match.length == 0:
                continue
            similarity = 1 - match.distance / len(needle)
            if similarity >= MIN_SIMILARITY and (best is None or similarity > best.similarity):
                start, end = index[match.start], index[match.end - 1] + 1
                best = Grounding(
                    page.number,
                    round(similarity, 4),
                    page.text[start:end],
                    _snippet(page.text, start, end),
                )
    return best


def _variants(raw: str, parsed: Normalized, field_type: FieldType) -> list[str]:
    """Ways the value may be written in the document. An LLM may answer
    "75000" for "₹75,000", so numbers are also tried in grouped forms."""
    out = [raw.strip()]
    if field_type in (FieldType.MONEY, FieldType.NUMBER) and isinstance(parsed.value, float):
        v = parsed.value
        if v.is_integer():
            out += [f"{int(v):,}", str(int(v)), f"{v:,.2f}"]
        else:
            out += [f"{v:,.2f}", f"{v:.2f}"]
    if field_type == FieldType.STRING:
        # Drop surrounding punctuation an LLM may add or remove
        out.append(re.sub(r"^[\W_]+|[\W_]+$", "", raw.strip()))
    return list(dict.fromkeys(v for v in out if v))


def finalize(
    spec: FieldSpec, candidate: FieldCandidate | None, pages: Sequence[Page]
) -> ExtractedField:
    if candidate is None or not candidate.raw.strip():
        return ExtractedField(
            name=spec.name,
            type=spec.type,
            value=None,
            valid=not spec.required,
            issue="Required field not found" if spec.required else "Not found",
        )
    parsed = normalize(candidate.raw, spec.type)
    ground = locate(_variants(candidate.raw, parsed, spec.type), pages, candidate.page)
    confidence = candidate.confidence
    confidence *= ground.similarity if ground else UNGROUNDED_FACTOR
    confidence *= 1.0 if parsed.valid else INVALID_FACTOR
    issue = parsed.issue
    if ground is None:
        issue = issue or "Value not found in the document text"
    return ExtractedField(
        name=spec.name,
        type=spec.type,
        value=parsed.value,
        raw=candidate.raw.strip(),
        currency=parsed.currency,
        confidence=round(confidence, 3),
        valid=parsed.valid,
        issue=issue,
        source=candidate.source,
        page=ground.page if ground else candidate.page,
        match_text=ground.match_text if ground else None,
        evidence=ground.evidence if ground else None,
    )
