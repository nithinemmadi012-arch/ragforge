"""Approximate substring search (Myers' bit-parallel algorithm).

Used to *ground* extracted values: find where an LLM's answer appears in the
document even when OCR noise or reformatting changed a few characters
("INV-1O23" vs "INV-1023").

The textbook approach is Sellers' dynamic programme: a (m+1) x (n+1) edit
distance table whose first row is all zeros, so a match may start anywhere in
the text. It costs O(m * n). Myers (1999) encodes each DP column as two
bit-vectors of vertical +1/-1 deltas and advances a whole column with a
handful of word operations, so the cost drops to O(n * ceil(m / w)). Python
integers are arbitrary precision, so one integer holds the whole column for
any pattern length.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FuzzyMatch:
    start: int  # inclusive index into the text
    end: int  # exclusive
    distance: int  # edit distance between the pattern and text[start:end]

    @property
    def length(self) -> int:
        return self.end - self.start


def _myers_scan(pattern: str, text: str) -> tuple[int, int]:
    """Return (best distance, end index exclusive) of the best match of
    ``pattern`` against any substring of ``text``; earliest end wins ties."""
    m = len(pattern)
    peq: dict[str, int] = {}
    for i, ch in enumerate(pattern):
        peq[ch] = peq.get(ch, 0) | (1 << i)
    mask = (1 << m) - 1
    high = 1 << (m - 1)
    pv, mv, score = mask, 0, m
    best_score, best_end = m, 0
    for j, ch in enumerate(text):
        eq = peq.get(ch, 0)
        xv = eq | mv
        xh = ((((eq & pv) + pv) & mask) ^ pv) | eq
        ph = mv | (~(xh | pv) & mask)
        mh = pv & xh
        if ph & high:
            score += 1
        elif mh & high:
            score -= 1
        # Shifting in a 0 (not a 1) keeps the DP's top row at zero: free start.
        ph = (ph << 1) & mask
        mh = (mh << 1) & mask
        pv = mh | (~(xv | ph) & mask)
        mv = ph & xv
        if score < best_score:
            best_score, best_end = score, j + 1
            if score == 0:
                break
    return best_score, best_end


def best_match(pattern: str, text: str) -> FuzzyMatch | None:
    """Best approximate occurrence of ``pattern`` in ``text``.

    A forward scan finds where the best match ends; scanning the reversed
    pattern over the reversed window before that point finds where it starts.
    """
    if not pattern or not text:
        return None
    distance, end = _myers_scan(pattern, text)
    if distance >= len(pattern):
        return None
    lo = max(0, end - len(pattern) - distance)
    window = text[lo:end][::-1]
    _, rev_end = _myers_scan(pattern[::-1], window)
    return FuzzyMatch(start=end - rev_end, end=end, distance=distance)


def edit_distance(a: str, b: str) -> int:
    """Plain Levenshtein distance (two-row DP); the reference the tests check
    the bit-parallel search against."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]
