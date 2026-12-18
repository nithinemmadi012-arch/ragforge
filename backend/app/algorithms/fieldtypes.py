"""Parse and validate typed field values pulled out of documents.

Documents write the same value many ways: "₹75,000", "Rs. 75000.00",
"1.234,56 €", "(120.00)"; "12/06/2025", "June 12, 2025", "12-Jun-25".
These helpers turn such strings into canonical values (floats, ISO dates)
without third-party parsers, and expose ``FIND_PATTERNS`` so rule-based
extraction can spot each type inside a line of text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from enum import StrEnum


class FieldType(StrEnum):
    STRING = "string"
    NUMBER = "number"
    MONEY = "money"
    DATE = "date"
    EMAIL = "email"
    PHONE = "phone"


@dataclass(frozen=True)
class Normalized:
    value: str | float | None
    valid: bool
    issue: str | None = None
    currency: str | None = None


# --------------------------------------------------------------------------- numbers

CURRENCY_SYMBOLS = {"₹": "INR", "$": "USD", "€": "EUR", "£": "GBP", "¥": "JPY"}
CURRENCY_CODES = ("USD", "EUR", "GBP", "INR", "JPY", "AUD", "CAD", "CHF", "CNY", "SGD", "AED")
_CODE_RE = re.compile(r"\b(" + "|".join(CURRENCY_CODES) + r")\b", re.IGNORECASE)
_RUPEE_RE = re.compile(r"\bRs\.?(?=\s*\d)", re.IGNORECASE)
_NUMBER_BODY = re.compile(r"\d[\d,.' \u00a0]*\d|\d")


def parse_number(text: str) -> float | None:
    """Parse a written number, working out which separator is the decimal point.

    * both "," and "." present: whichever comes last is the decimal point
      ("1,234.56" and "1.234,56" both give 1234.56)
    * only commas: thousands separators if every group after the first has
      3 digits ("75,000"; Indian "1,00,000" ends in a 3-digit group too),
      otherwise a decimal comma ("12,5")
    * a single dot followed by exactly 3 digits is still read as a decimal
      point ("1.500" = 1.5): the far more common case in English documents
    * parentheses or a leading minus make it negative (accounting style)
    """
    match = _NUMBER_BODY.search(text)
    if not match:
        return None
    body = re.sub(r"[ '\u00a0]", "", match.group())
    negative = "(" in text[: match.start()] or text[: match.start()].rstrip().endswith("-")
    last_comma, last_dot = body.rfind(","), body.rfind(".")
    if last_comma != -1 and last_dot != -1:
        decimal = "," if last_comma > last_dot else "."
        thousands = "." if decimal == "," else ","
        body = body.replace(thousands, "").replace(decimal, ".")
    elif last_comma != -1:
        groups = body.split(",")
        if all(len(g) == 3 for g in groups[1:]) or all(len(g) == 2 for g in groups[1:-1]):
            body = body.replace(",", "") if len(groups[-1]) == 3 else body.replace(",", ".")
        else:
            body = body.replace(",", ".")
    if body.count(".") > 1:  # "1.234.567" = thousands dots
        body = body.replace(".", "")
    try:
        value = float(body)
    except ValueError:
        return None
    return -value if negative else value


def detect_currency(text: str) -> str | None:
    for symbol, code in CURRENCY_SYMBOLS.items():
        if symbol in text:
            return code
    if _RUPEE_RE.search(text):
        return "INR"
    if match := _CODE_RE.search(text):
        return match.group(1).upper()
    return None


# --------------------------------------------------------------------------- dates

_MONTHS = {
    name: i
    for i, names in enumerate(
        [
            ("jan", "january"),
            ("feb", "february"),
            ("mar", "march"),
            ("apr", "april"),
            ("may",),
            ("jun", "june"),
            ("jul", "july"),
            ("aug", "august"),
            ("sep", "sept", "september"),
            ("oct", "october"),
            ("nov", "november"),
            ("dec", "december"),
        ],
        start=1,
    )
    for name in names
}
_MONTH_ALT = "|".join(sorted(_MONTHS, key=len, reverse=True))
_ORD = r"(?:st|nd|rd|th)?"

_DATE_FORMS: list[tuple[re.Pattern[str], str]] = [
    # 2025-06-12, 2025/6/12, 2025.06.12
    (re.compile(r"\b(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})\b"), "ymd"),
    # 12/06/2025, 6-12-25 (day-first unless that is impossible)
    (re.compile(r"\b(\d{1,2})[-/.](\d{1,2})[-/.](\d{2,4})\b"), "dmy"),
    # 12 June 2025, 12-Jun-2025, 12th of June, 2025
    (
        re.compile(
            rf"\b(\d{{1,2}}){_ORD}[\s\-]+(?:of\s+)?({_MONTH_ALT})\.?[\s\-,]+(\d{{2,4}})\b",
            re.IGNORECASE,
        ),
        "d_mon_y",
    ),
    # June 12, 2025 / Jun 12 2025
    (
        re.compile(rf"\b({_MONTH_ALT})\.?\s+(\d{{1,2}}){_ORD},?\s+(\d{{4}})\b", re.IGNORECASE),
        "mon_d_y",
    ),
]

DATE_FIND = re.compile("|".join(f"(?:{p.pattern})" for p, _ in _DATE_FORMS), re.IGNORECASE)


def _year(text: str) -> int:
    year = int(text)
    if year < 100:  # two-digit years: 00-69 -> 2000s, 70-99 -> 1900s
        year += 2000 if year < 70 else 1900
    return year


def _safe_date(y: int, m: int, d: int) -> date | None:
    try:
        return date(y, m, d)
    except ValueError:
        return None


def parse_date(text: str, *, day_first: bool = True) -> date | None:
    """Parse the first date written in ``text``. Numeric dates are read
    day-first by default (dd/mm/yyyy); if that is impossible (month > 12) the
    other order is tried."""
    for pattern, form in _DATE_FORMS:
        match = pattern.search(text)
        if not match:
            continue
        a, b, c = match.groups()
        if form == "ymd":
            result = _safe_date(int(a), int(b), int(c))
        elif form == "dmy":
            first, second, year = int(a), int(b), _year(c)
            d, m = (first, second) if day_first else (second, first)
            result = _safe_date(year, m, d) or _safe_date(year, d, m)
        elif form == "d_mon_y":
            result = _safe_date(_year(c), _MONTHS[b.lower()], int(a))
        else:
            result = _safe_date(_year(c), _MONTHS[a.lower()], int(b))
        if result:
            return result
    return None


# --------------------------------------------------------------------------- contact

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"\+?\(?\d[\d\s().-]{5,}\d")


def normalize_phone(text: str) -> str | None:
    match = PHONE_RE.search(text)
    if not match:
        return None
    raw = match.group()
    digits = re.sub(r"\D", "", raw)
    if not 7 <= len(digits) <= 15:
        return None
    return ("+" if raw.lstrip().startswith("+") else "") + digits


# --------------------------------------------------------------------------- dispatch

MONEY_FIND = re.compile(
    r"(?:[₹$€£¥]\s?|\bRs\.?\s?|\b(?:" + "|".join(CURRENCY_CODES) + r")\s?)?"
    # digits, optional space-grouped thousands ("5 640,17"), then ,/. groups
    r"\(?-?\d+(?:[ \u00a0]\d{3})*(?:[.,]\d+)*\)?"
    r"(?:\s?(?:" + "|".join(CURRENCY_CODES) + r")\b|\s?[€])?",
    re.IGNORECASE,
)
NUMBER_FIND = re.compile(r"\(?-?\d[\d,.]*\d?\)?")

#: How rule-based extraction finds a candidate of each type inside a line.
FIND_PATTERNS: dict[FieldType, re.Pattern[str]] = {
    FieldType.MONEY: MONEY_FIND,
    FieldType.NUMBER: NUMBER_FIND,
    FieldType.DATE: DATE_FIND,
    FieldType.EMAIL: EMAIL_RE,
    FieldType.PHONE: PHONE_RE,
}


def normalize(raw: str, field_type: FieldType, *, day_first: bool = True) -> Normalized:
    """Canonical value for ``raw``: floats for numbers/money, ISO strings for
    dates, digits for phones. ``valid`` is False when the text cannot be read
    as the requested type; the raw text is then kept as the value."""
    text = raw.strip()
    if field_type == FieldType.STRING:
        return Normalized(" ".join(text.split()), bool(text))
    if field_type in (FieldType.NUMBER, FieldType.MONEY):
        number = parse_number(text)
        currency = detect_currency(text) if field_type == FieldType.MONEY else None
        if number is None:
            return Normalized(text, False, f"Not a {field_type.value} value", currency)
        return Normalized(number, True, None, currency)
    if field_type == FieldType.DATE:
        parsed = parse_date(text, day_first=day_first)
        if parsed is None:
            return Normalized(text, False, "Not a recognisable date")
        return Normalized(parsed.isoformat(), True)
    if field_type == FieldType.EMAIL:
        match = EMAIL_RE.search(text)
        return (
            Normalized(match.group().lower(), True)
            if match
            else Normalized(text, False, "Not an email address")
        )
    phone = normalize_phone(text)
    return Normalized(phone, True) if phone else Normalized(text, False, "Not a phone number")
