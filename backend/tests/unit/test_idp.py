"""Document AI: field parsing, fuzzy grounding, classifiers and extractors."""

from __future__ import annotations

import random
from datetime import date

import pytest

from app.algorithms.fieldtypes import FieldType, normalize, parse_date, parse_number
from app.algorithms.fuzzy import best_match, edit_distance
from app.components.base import LLM
from app.components.registry import registry
from app.core.exceptions import ExternalServiceError, InvalidInputError
from app.domain.idp import FieldCandidate, FieldSpec, IdpRequest
from app.domain.models import ChatMessage, Page, ParsedDocument
from app.idp.grounding import finalize, locate
from app.idp.templates import TEMPLATES, template_for_label

INVOICE = """INVOICE
From:
TechNova Solutions
To:
Nithin Kumar
Invoice #: INV-1023
Date: 2025-06-12
Description             Quantity    Unit Price    Total
Website Design              1         ₹25,000     ₹25,000
Total Amount                                     ₹75,000
Contact: billing@technova.example  Phone: +91 98765 43210"""


def doc(*pages: str) -> ParsedDocument:
    return ParsedDocument(
        source="t.pdf",
        parser="test",
        pages=[Page(number=i, text=t) for i, t in enumerate(pages, start=1)],
    )


class _ScriptedLLM(LLM):
    def __init__(self, reply: str) -> None:
        super().__init__(name="scripted")
        self.reply = reply
        self.prompts: list[str] = []

    def complete(self, messages: list[ChatMessage]) -> str:  # type: ignore[override]
        self.prompts.append(messages[-1].content)
        return self.reply


# --------------------------------------------------------------------------- field types


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("₹75,000", 75000.0),
        ("Rs. 1,00,000.50", 100000.5),
        ("$1,234.56", 1234.56),
        ("1.234,56 €", 1234.56),
        ("12,5", 12.5),
        ("(120.00)", -120.0),
        ("-45", -45.0),
        ("1.234.567", 1234567.0),
        ("no digits", None),
    ],
)
def test_parse_number(text: str, expected: float | None) -> None:
    assert parse_number(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2025-06-12", date(2025, 6, 12)),
        ("12/06/2025", date(2025, 6, 12)),
        ("06/25/2025", date(2025, 6, 25)),  # day-first impossible -> month-first
        ("12-Jun-25", date(2025, 6, 12)),
        ("12th of June, 2025", date(2025, 6, 12)),
        ("June 12, 2025", date(2025, 6, 12)),
        ("Sept 3 2024", date(2024, 9, 3)),
        ("31/02/2025", None),
        ("tomorrow", None),
    ],
)
def test_parse_date(text: str, expected: date | None) -> None:
    assert parse_date(text) == expected


def test_normalize_by_type() -> None:
    money = normalize("₹75,000", FieldType.MONEY)
    assert (money.value, money.currency, money.valid) == (75000.0, "INR", True)
    assert normalize("75 USD", FieldType.MONEY).currency == "USD"
    assert normalize("Mail: A.B@X.org", FieldType.EMAIL).value == "a.b@x.org"
    assert normalize("+91 98765-43210", FieldType.PHONE).value == "+919876543210"
    assert normalize("  Tech   Nova ", FieldType.STRING).value == "Tech Nova"
    bad = normalize("soon", FieldType.DATE)
    assert not bad.valid and bad.value == "soon" and bad.issue


# --------------------------------------------------------------------------- fuzzy search


def _sellers(pattern: str, text: str) -> int:
    """Reference: best edit distance of pattern to any substring of text."""
    prev = [0] * (len(text) + 1)
    for i, pc in enumerate(pattern, start=1):
        cur = [i] + [0] * len(text)
        for j, tc in enumerate(text, start=1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (pc != tc))
        prev = cur
    return min(prev)


def test_myers_matches_dynamic_programming_on_random_strings() -> None:
    rng = random.Random(3)
    for _ in range(300):
        text = "".join(rng.choice("abcd ") for _ in range(rng.randint(1, 40)))
        pattern = "".join(rng.choice("abcd") for _ in range(rng.randint(1, 12)))
        expected = _sellers(pattern, text)
        match = best_match(pattern, text)
        if expected >= len(pattern):
            assert match is None
            continue
        assert match is not None
        assert match.distance == expected
        assert edit_distance(pattern, text[match.start : match.end]) == expected


def test_best_match_finds_ocr_noisy_value() -> None:
    text = "Invoice number INV-1O23 dated 12 June"
    match = best_match("inv-1023", text.lower())
    assert match is not None and match.distance == 1
    assert text[match.start : match.end] == "INV-1O23"


def test_locate_exact_and_fuzzy() -> None:
    pages = [Page(number=1, text="nothing here"), Page(number=2, text="Total   Amount ₹75,000")]
    exact = locate(["total amount"], pages)
    assert exact and exact.page == 2 and exact.similarity == 1.0
    assert exact.match_text == "Total   Amount"
    fuzzy = locate(["Totl Amount"], pages)
    assert fuzzy and fuzzy.page == 2 and 0.8 <= fuzzy.similarity < 1
    assert locate(["absent value"], pages) is None


def test_finalize_scores_grounding_and_validity() -> None:
    pages = doc(INVOICE).pages
    spec = FieldSpec(name="total", type=FieldType.MONEY)
    grounded = finalize(spec, FieldCandidate("75000", 0.8, "llm"), pages)
    assert grounded.value == 75000.0 and grounded.page == 1 and grounded.confidence == 0.8
    assert grounded.match_text == "75,000"
    made_up = finalize(spec, FieldCandidate("99,999", 0.8, "llm"), pages)
    assert made_up.confidence == 0.4 and made_up.issue == "Value not found in the document text"
    missing = finalize(FieldSpec(name="x", required=True), None, pages)
    assert missing.value is None and not missing.valid


# --------------------------------------------------------------------------- classifiers


def test_keyword_classifier() -> None:
    clf = registry.classifier("keyword")
    result = clf.classify(doc(INVOICE))
    assert result.label == "invoice" and result.confidence > 0.4
    assert next(iter(result.scores)) == "invoice" and len(result.scores) <= 5
    assert clf.classify(doc("lorem ipsum dolor")).label == "other"
    custom = registry.classifier("keyword", {"extra_labels": {"payslip": ["net pay", "earnings"]}})
    assert custom.classify(doc("Earnings  Net pay  Earnings")).label == "payslip"


def test_llm_zero_shot_classifier() -> None:
    clf = registry.classifier("llm-zero-shot", {"labels": ["invoice", "receipt", "other"]})
    result = clf.classify(doc(INVOICE), llm=_ScriptedLLM('{"label": "Invoice", "confidence": 0.9}'))
    assert result.label == "invoice" and result.confidence == 0.9
    assert clf.classify(doc("x"), llm=_ScriptedLLM("It is a receipt.")).label == "receipt"
    with pytest.raises(InvalidInputError):
        clf.classify(doc("x"))
    with pytest.raises(ExternalServiceError):
        clf.classify(doc("x"), llm=_ScriptedLLM("no idea"))


def test_template_for_label() -> None:
    assert template_for_label("invoice").name == "invoice"
    assert template_for_label("Purchase-Order").name == "purchase_order"
    assert template_for_label("scientific_report").name == "generic"
    assert template_for_label(None).name == "generic"


# --------------------------------------------------------------------------- extractors


def _values(fields) -> dict:  # type: ignore[no-untyped-def]
    return {f.name: f.value for f in fields}


def test_regex_extractor_on_invoice_template() -> None:
    fields = registry.extractor("regex").extract(doc(INVOICE), TEMPLATES["invoice"].fields)
    values = _values(fields)
    assert values["invoice_number"] == "INV-1023"
    assert values["invoice_date"] == "2025-06-12"
    assert values["seller"] == "TechNova Solutions"  # value on the line after "From:"
    assert values["buyer"] == "Nithin Kumar"
    assert values["total_amount"] == 75000.0  # not the "Total" column header
    assert values["due_date"] is None and values["tax"] is None
    total = next(f for f in fields if f.name == "total_amount")
    assert total.currency == "INR" and total.source == "regex" and total.evidence


def test_regex_extractor_pattern_and_anywhere_fallback() -> None:
    specs = [
        FieldSpec(name="email", type=FieldType.EMAIL),
        FieldSpec(name="mobile_no", type=FieldType.PHONE, aliases=["phone"]),
        FieldSpec(name="year", pattern=r"Date:\s*(\d{4})"),
    ]
    values = _values(registry.extractor("regex").extract(doc(INVOICE), specs))
    assert values == {
        "email": "billing@technova.example",
        "mobile_no": "+919876543210",
        "year": "2025",
    }


def test_llm_extractor_parses_reply_and_grounds_values() -> None:
    llm = _ScriptedLLM(
        'Sure! ```json\n{"Invoice_Number": "INV-1023", "total": 75000, '
        '"due_date": null, "notes": ["a", "b"]}\n```'
    )
    specs = [
        FieldSpec(name="invoice_number"),
        FieldSpec(name="total", type=FieldType.MONEY, aliases=["total amount"]),
        FieldSpec(name="due_date", type=FieldType.DATE),
        FieldSpec(name="notes"),
    ]
    fields = {f.name: f for f in registry.extractor("llm").extract(doc(INVOICE), specs, llm)}
    assert fields["invoice_number"].value == "INV-1023" and fields["invoice_number"].page == 1
    assert fields["total"].value == 75000.0 and fields["total"].source == "llm"
    assert fields["due_date"].value is None
    assert fields["notes"].value == "a, b" and fields["notes"].evidence is None
    assert "total (money)" in llm.prompts[0] and "may be labelled: total amount" in llm.prompts[0]
    with pytest.raises(InvalidInputError):
        registry.extractor("llm").extract(doc(INVOICE), specs)
    with pytest.raises(ExternalServiceError):
        registry.extractor("llm").extract(doc(INVOICE), specs, _ScriptedLLM("nothing"))


def test_hybrid_only_asks_llm_for_missing_fields() -> None:
    llm = _ScriptedLLM('{"due_date": "30/06/2025"}')
    specs = [
        FieldSpec(name="invoice_number", aliases=["invoice #"]),
        FieldSpec(name="due_date", type=FieldType.DATE),
    ]
    fields = _values(registry.extractor("hybrid").extract(doc(INVOICE), specs, llm))
    assert fields == {"invoice_number": "INV-1023", "due_date": "2025-06-30"}
    assert "due_date" in llm.prompts[0] and "invoice_number" not in llm.prompts[0]
    # Without an LLM, hybrid is just the rules
    rules_only = _values(registry.extractor("hybrid").extract(doc(INVOICE), specs))
    assert rules_only == {"invoice_number": "INV-1023", "due_date": None}


def test_regex_extractor_two_column_scan_layout() -> None:
    scan = (
        "Invoice no: 51109338\nDate of issue: 04/13/2013\n\nSeller: Client:\n"
        "Andrews, Kirby and Valdez\nTax Id: 945-82-2137\n"
        "Subtotal: 100,00  Tax: 10,00\n"
        "Total $ 5 640,17 564,02 $ 6 204,19"
    )
    specs = [
        FieldSpec(name="seller", aliases=["seller"]),
        FieldSpec(name="subtotal", type=FieldType.MONEY),
        FieldSpec(name="total", type=FieldType.MONEY),
        FieldSpec(name="date", type=FieldType.DATE, aliases=["date of issue"]),
    ]
    fields = {f.name: f for f in registry.extractor("regex").extract(doc(scan), specs)}
    assert fields["seller"].value == "Andrews, Kirby and Valdez"  # not the "Client:" label
    assert fields["subtotal"].value == 100.0  # stops at "Tax:"
    assert fields["total"].value == 6204.19 and fields["total"].currency == "USD"
    assert fields["date"].value == "2013-04-13"


# --------------------------------------------------------------------------- request model


def test_idp_request_validation() -> None:
    assert IdpRequest().template == "auto"
    with pytest.raises(ValueError, match="unique"):
        IdpRequest(fields=[FieldSpec(name="a"), FieldSpec(name="A")])
    with pytest.raises(ValueError, match="template"):
        IdpRequest(template=None)
    with pytest.raises(ValueError, match="Invalid regex"):
        FieldSpec(name="a", pattern="(")
    assert FieldSpec(name="invoice_no", aliases=[" Bill No ", ""]).labels == [
        "Bill No",
        "invoice no",
    ]
