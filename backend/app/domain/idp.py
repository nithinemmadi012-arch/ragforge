"""Document AI (IDP) vocabulary: what to extract, what came back.

A request names a parser, an optional classifier and an extractor, plus the
fields to pull out (either a built-in template or a custom list). Every
extracted field carries its normalised value, a confidence score, and the
evidence: the page and the text it was found in, so users can check it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from pydantic import BaseModel, Field, field_validator, model_validator

from app.algorithms.fieldtypes import FieldType
from app.domain.models import ComponentChoice, new_id

MAX_FIELDS = 40


class FieldSpec(BaseModel):
    name: str = Field(..., min_length=1, max_length=64)
    type: FieldType = FieldType.STRING
    description: str = Field("", max_length=300)
    #: Other labels the document may use for this field ("Invoice #", "Bill No")
    aliases: list[str] = Field(default_factory=list, max_length=20)
    #: Optional regex; group 1 (or the whole match) is the value
    pattern: str | None = Field(None, max_length=300)
    required: bool = False

    @field_validator("name")
    @classmethod
    def _strip_name(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Field name cannot be blank")
        return value.strip()

    @field_validator("aliases")
    @classmethod
    def _clean_aliases(cls, value: list[str]) -> list[str]:
        return [a.strip() for a in value if a.strip()]

    @field_validator("pattern")
    @classmethod
    def _compiles(cls, value: str | None) -> str | None:
        if value:
            try:
                re.compile(value)
            except re.error as exc:
                raise ValueError(f"Invalid regex: {exc}") from exc
        return value or None

    @property
    def labels(self) -> list[str]:
        """Labels to look for: the aliases, then the name itself made readable."""
        readable = re.sub(r"[_\-]+", " ", self.name).strip()
        return list(dict.fromkeys([*self.aliases, readable]))


class IdpTemplate(BaseModel):
    name: str
    label: str
    description: str = ""
    #: Classifier labels that select this template automatically
    matches: list[str] = Field(default_factory=list)
    fields: list[FieldSpec]


@dataclass(frozen=True)
class FieldCandidate:
    """What an extractor proposes for one field, before validation."""

    raw: str
    confidence: float  # the extractor's own belief, 0..1
    source: str  # "regex" | "llm" | "pattern"
    page: int | None = None


class ExtractedField(BaseModel):
    name: str
    type: FieldType
    value: str | float | None
    raw: str | None = None
    currency: str | None = None
    confidence: float = 0.0
    valid: bool = False
    issue: str | None = None
    source: str | None = None
    page: int | None = None
    #: The text in the document that matched the value, and its surroundings
    match_text: str | None = None
    evidence: str | None = None


class Classification(BaseModel):
    label: str
    confidence: float
    scores: dict[str, float] = Field(default_factory=dict)  # top labels, best first
    classifier: str
    elapsed_ms: float = 0.0


class IdpRequest(BaseModel):
    parser: ComponentChoice = Field(default_factory=lambda: ComponentChoice(name="auto"))
    classifier: ComponentChoice | None = Field(
        default_factory=lambda: ComponentChoice(name="keyword")
    )
    extractor: ComponentChoice = Field(default_factory=lambda: ComponentChoice(name="hybrid"))
    llm: ComponentChoice | None = None
    #: A template name, "auto" (pick from the classification), or None to use ``fields``
    template: str | None = "auto"
    fields: list[FieldSpec] = Field(default_factory=list, max_length=MAX_FIELDS)

    @model_validator(mode="after")
    def _unique_names(self) -> IdpRequest:
        names = [f.name.lower() for f in self.fields]
        if len(names) != len(set(names)):
            raise ValueError("Field names must be unique")
        if not self.fields and not self.template:
            raise ValueError("Give a template or at least one field")
        return self


class PageText(BaseModel):
    number: int
    text: str
    ocr: bool = False


class IdpResult(BaseModel):
    id: str = Field(default_factory=new_id)
    filename: str
    content_type: str
    parser: str
    page_count: int
    ocr_pages: int = 0
    classification: Classification | None = None
    template: str | None = None
    extractor: str
    fields: list[ExtractedField]
    pages: list[PageText] = Field(default_factory=list)
    timings_ms: dict[str, float] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
