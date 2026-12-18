"""Text splitting algorithms used by the chunkers.

All functions are pure (str -> list[str]) so they are trivial to unit-test and
reuse. Sizes are measured in characters; ``length_fn`` can be swapped for a
tokenizer-based length when token budgets matter.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence

import numpy as np

LengthFn = Callable[[str], int]

DEFAULT_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", "")

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])|\n{2,}")


# --------------------------------------------------------------------------- fixed window


def fixed_size_split(text: str, chunk_size: int, overlap: int = 0) -> list[str]:
    """Sliding window of ``chunk_size`` chars, stepping ``chunk_size - overlap``.
    O(n). Simple and predictable, but it cuts through words and sentences."""
    _validate(chunk_size, overlap)
    if not text:
        return []
    step = chunk_size - overlap
    out = []
    for start in range(0, len(text), step):
        out.append(text[start : start + chunk_size])
        if start + chunk_size >= len(text):
            break
    return out


# --------------------------------------------------------------------------- recursive


def recursive_split(
    text: str,
    chunk_size: int,
    overlap: int = 0,
    separators: Sequence[str] = DEFAULT_SEPARATORS,
    length_fn: LengthFn = len,
) -> list[str]:
    """Split on the coarsest separator that works, recursing into pieces that
    are still too long with the next finer separator (paragraph -> line ->
    sentence -> word -> char), then greedily merge pieces back up to
    ``chunk_size`` with ``overlap``.

    Recursion depth is bounded by ``len(separators)``. Each level is a linear
    pass, so the total cost is O(n * len(separators)).
    """
    _validate(chunk_size, overlap)
    if not text.strip():
        return []
    pieces = _split_recursive(text, chunk_size, list(separators), length_fn)
    return merge_pieces(pieces, chunk_size, overlap, length_fn)


def _split_recursive(
    text: str, chunk_size: int, separators: list[str], length_fn: LengthFn
) -> list[str]:
    if length_fn(text) <= chunk_size:
        return [text]
    # pick the first separator that actually occurs in the text
    sep_idx = next(
        (i for i, s in enumerate(separators) if s == "" or s in text), len(separators) - 1
    )
    sep, finer = separators[sep_idx], separators[sep_idx + 1 :]
    if sep == "":
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

    parts = text.split(sep)
    out: list[str] = []
    for i, part in enumerate(parts):
        piece = part + sep if i < len(parts) - 1 else part  # keep the separator
        if not piece:
            continue
        if length_fn(piece) <= chunk_size:
            out.append(piece)
        else:
            out.extend(_split_recursive(piece, chunk_size, finer or [""], length_fn))
    return out


def merge_pieces(
    pieces: Sequence[str], chunk_size: int, overlap: int, length_fn: LengthFn = len
) -> list[str]:
    """Greedy merge of small pieces into chunks <= chunk_size. When a chunk is
    emitted, trailing pieces totalling <= ``overlap`` are carried into the next
    chunk (a deque-like window), giving context continuity across chunks."""
    chunks: list[str] = []
    window: list[str] = []
    window_len = 0
    fresh = 0  # pieces added since the last emitted chunk (vs. carried-over overlap)
    for piece in pieces:
        plen = length_fn(piece)
        if window and window_len + plen > chunk_size:
            chunks.append("".join(window).strip())
            fresh = 0
            # drop from the front until the carried-over tail fits the overlap
            while window and (window_len > overlap or window_len + plen > chunk_size):
                window_len -= length_fn(window.pop(0))
        window.append(piece)
        window_len += plen
        fresh += 1
    if window and fresh:  # a tail of pure overlap would duplicate the previous chunk
        chunks.append("".join(window).strip())
    return [c for c in chunks if c]


# --------------------------------------------------------------------------- sentences


def split_sentences(text: str) -> list[str]:
    """Rule-based sentence segmentation (no NLTK/spaCy dependency)."""
    return [s.strip() for s in _SENTENCE_RE.split(text) if s and s.strip()]


def sentence_split(text: str, chunk_size: int, overlap_sentences: int = 1) -> list[str]:
    """Pack whole sentences into chunks of <= chunk_size characters, repeating
    the last ``overlap_sentences`` sentences at the start of the next chunk.
    A single sentence longer than chunk_size is hard-split by ``recursive_split``."""
    if chunk_size <= 0 or overlap_sentences < 0:
        raise ValueError("chunk_size must be > 0 and overlap_sentences >= 0")
    sentences: list[str] = []
    for s in split_sentences(text):
        sentences.extend(recursive_split(s, chunk_size) if len(s) > chunk_size else [s])

    chunks: list[str] = []
    current: list[str] = []
    for sentence in sentences:
        candidate = " ".join([*current, sentence])
        if current and len(candidate) > chunk_size:
            chunks.append(" ".join(current))
            carry = current[-overlap_sentences:] if overlap_sentences else []
            # never let the carried context alone overflow the next chunk
            while carry and len(" ".join([*carry, sentence])) > chunk_size:
                carry = carry[1:]
            current = [*carry, sentence]
        else:
            current.append(sentence)
    if current:
        chunks.append(" ".join(current))
    return chunks


# --------------------------------------------------------------------------- markdown


_HEADER_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


def markdown_sections(text: str, max_level: int = 3) -> list[tuple[list[str], str]]:
    """Split markdown into sections at headers up to ``max_level``.

    Returns ``[(header_path, body), ...]`` where header_path is the breadcrumb of
    enclosing headers (a stack, popped when a same-or-higher level header
    appears), e.g. ``["Invoice", "Line items"]``. Header-aware chunks work best
    with layout-preserving parsers such as Docling.
    """
    sections: list[tuple[list[str], str]] = []
    stack: list[tuple[int, str]] = []  # (level, title)
    body: list[str] = []
    in_code = False

    def flush() -> None:
        content = "\n".join(body).strip()
        if content:
            sections.append(([t for _, t in stack], content))
        body.clear()

    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
        match = None if in_code else _HEADER_RE.match(line)
        if match and len(match.group(1)) <= max_level:
            flush()
            level = len(match.group(1))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, match.group(2).strip()))
        else:
            body.append(line)
    flush()
    return sections


# --------------------------------------------------------------------------- semantic


def semantic_breakpoints(embeddings: np.ndarray, percentile: float = 90.0) -> list[int]:
    """Given L2-normalised sentence embeddings (n, d), return indices i where a
    new chunk should start *before* sentence i.

    The cosine distance between consecutive sentences is computed in O(n*d);
    distances above the given percentile mark topic shifts.
    """
    n = embeddings.shape[0]
    if n < 2:
        return []
    sims = np.einsum("ij,ij->i", embeddings[:-1], embeddings[1:])
    distances = 1.0 - sims
    threshold = float(np.percentile(distances, percentile))
    return [i + 1 for i, d in enumerate(distances) if d > threshold]


def group_by_breakpoints(
    items: Sequence[str], breakpoints: Sequence[int], joiner: str = " "
) -> list[str]:
    groups, start = [], 0
    for bp in [*sorted(breakpoints), len(items)]:
        if bp > start:
            groups.append(joiner.join(items[start:bp]))
            start = bp
    return groups


# --------------------------------------------------------------------------- utils


def _validate(chunk_size: int, overlap: int) -> None:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")
