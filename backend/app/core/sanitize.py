"""Text clean-up shared by parsers and storage.

Postgres rejects NUL (0x00) characters in text and jsonb columns. They do
turn up in real input (PDF text layers, pasted text), so they are dropped at
the boundaries: parser output, database writes and vector-store payloads.
"""

from __future__ import annotations

import json
from typing import Any

NUL = "\x00"


def strip_nul(value: Any) -> Any:
    """Remove NUL characters from a string, or from every string inside
    dicts, lists and tuples. Other values are returned unchanged."""
    if isinstance(value, str):
        return value.replace(NUL, "") if NUL in value else value
    if isinstance(value, dict):
        return {strip_nul(k): strip_nul(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return type(value)(strip_nul(v) for v in value)
    return value


def json_dumps_clean(value: Any, **kwargs: Any) -> str:
    """json.dumps without NULs (a JSON "\\u0000" escape is rejected by jsonb too)."""
    return json.dumps(strip_nul(value), **kwargs)
