"""Reading-order reconstruction for OCR output.

OCR engines return word/line boxes in arbitrary order. We rebuild lines by
sweeping boxes top-to-bottom and clustering boxes whose vertical centres are
within a tolerance (half the median box height), then sort each line by x.
Cost: O(n log n) for the sort plus O(n) for the sweep.

Side-by-side blocks ("Seller:  Client:" with an address under each) would be
merged line by line, so :func:`split_label_columns` re-reads such a block
column by column. It only triggers on a header row of exactly two labels, so
tables and right-aligned "Total ... 42.00" rows keep their row order.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import median


@dataclass(frozen=True)
class OCRBox:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    confidence: float | None = None

    @property
    def y_center(self) -> float:
        return (self.y0 + self.y1) / 2

    @property
    def height(self) -> float:
        return max(self.y1 - self.y0, 1e-6)


@dataclass(frozen=True)
class OCRLine:
    boxes: tuple[OCRBox, ...]

    @property
    def text(self) -> str:
        return " ".join(b.text for b in self.boxes if b.text.strip())

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        return (
            min(b.x0 for b in self.boxes),
            min(b.y0 for b in self.boxes),
            max(b.x1 for b in self.boxes),
            max(b.y1 for b in self.boxes),
        )

    @property
    def confidence(self) -> float | None:
        confs = [b.confidence for b in self.boxes if b.confidence is not None]
        return sum(confs) / len(confs) if confs else None


def group_into_lines(boxes: Sequence[OCRBox], tolerance_ratio: float = 0.5) -> list[OCRLine]:
    """Cluster boxes into lines in reading order (top-to-bottom, left-to-right)."""
    items = [b for b in boxes if b.text.strip()]
    if not items:
        return []
    tolerance = median(b.height for b in items) * tolerance_ratio
    items.sort(key=lambda b: (b.y_center, b.x0))
    lines: list[list[OCRBox]] = [[items[0]]]
    line_center = items[0].y_center
    for box in items[1:]:
        if abs(box.y_center - line_center) <= tolerance:
            lines[-1].append(box)
            # running mean keeps slightly skewed lines together
            line_center += (box.y_center - line_center) / len(lines[-1])
        else:
            lines.append([box])
            line_center = box.y_center
    return [OCRLine(tuple(sorted(line, key=lambda b: b.x0))) for line in lines]


def _segments(line: OCRLine, min_gap: float) -> list[OCRLine]:
    """Split a line where the horizontal gap between words exceeds ``min_gap``."""
    parts: list[list[OCRBox]] = [[line.boxes[0]]]
    for prev, box in itertools.pairwise(line.boxes):
        if box.x0 - prev.x1 > min_gap:
            parts.append([box])
        else:
            parts[-1].append(box)
    return [OCRLine(tuple(p)) for p in parts]


def _is_label(segment: OCRLine) -> bool:
    text = segment.text.strip()
    return text.endswith(":") and len(text.split()) <= 4


def split_label_columns(
    lines: Sequence[OCRLine], gap_ratio: float = 2.0, block_gap_ratio: float = 2.5
) -> list[OCRLine]:
    """Re-read two-column blocks column by column.

    A block starts at a row of exactly two labels far apart ("Seller:  Client:",
    "Bill to:  Ship to:"); the gutter is where the second label starts. Rows
    below join the block while every word sits clearly on one side of the
    gutter; a word across it, a row of three or more segments (a table) or a
    large vertical gap ends it. The block is emitted left column first."""
    if len(lines) < 2:
        return list(lines)
    height = median(b.height for ln in lines for b in ln.boxes)
    min_gap = height * gap_ratio
    out: list[OCRLine] = []
    i = 0
    while i < len(lines):
        segments = _segments(lines[i], min_gap)
        if not (len(segments) == 2 and all(_is_label(seg) for seg in segments)):
            out.append(lines[i])
            i += 1
            continue
        # the column boundary sits inside the gap, just left of the second label
        boundary = segments[1].bbox[0] - min_gap / 2
        left, right = [segments[0]], [segments[1]]
        last_bottom = lines[i].bbox[3]
        i += 1
        while i < len(lines):
            line = lines[i]
            if line.bbox[1] - last_bottom > height * block_gap_ratio:
                break
            if len(_segments(line, min_gap)) > 2:
                break  # a table row
            if any(b.x0 < boundary < b.x1 for b in line.boxes):
                break  # a word straddles the boundary: no longer two columns
            lhs = tuple(b for b in line.boxes if b.x1 <= boundary)
            rhs = tuple(b for b in line.boxes if b.x0 >= boundary)
            if lhs:
                left.append(OCRLine(lhs))
            if rhs:
                right.append(OCRLine(rhs))
            last_bottom = line.bbox[3]
            i += 1
        out.extend(left)
        out.extend(right)
    return out


def lines_to_text(lines: Sequence[OCRLine], paragraph_gap_ratio: float = 1.2) -> str:
    """Join lines, inserting a blank line where the vertical gap between lines
    is larger than ``paragraph_gap_ratio`` times the typical line height, or
    where reading jumps back up (the start of the next column)."""
    if not lines:
        return ""
    heights = [ln.bbox[3] - ln.bbox[1] for ln in lines]
    typical = median(heights) or 1.0
    parts = [lines[0].text]
    for prev, cur in itertools.pairwise(lines):
        gap = cur.bbox[1] - prev.bbox[3]
        new_paragraph = gap > typical * paragraph_gap_ratio or cur.bbox[1] < prev.bbox[1]
        parts.append("\n\n" if new_paragraph else "\n")
        parts.append(cur.text)
    return "".join(parts)
