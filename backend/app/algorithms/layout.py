"""Reading-order reconstruction for OCR output.

OCR engines return word/line boxes in arbitrary order. We rebuild lines by
sweeping boxes top-to-bottom and clustering boxes whose vertical centres are
within a tolerance (half the median box height), then sort each line by x.
Cost: O(n log n) for the sort plus O(n) for the sweep.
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


def lines_to_text(lines: Sequence[OCRLine], paragraph_gap_ratio: float = 1.2) -> str:
    """Join lines, inserting a blank line where the vertical gap between lines
    is larger than ``paragraph_gap_ratio`` times the typical line height."""
    if not lines:
        return ""
    heights = [ln.bbox[3] - ln.bbox[1] for ln in lines]
    typical = median(heights) or 1.0
    parts = [lines[0].text]
    for prev, cur in itertools.pairwise(lines):
        gap = cur.bbox[1] - prev.bbox[3]
        parts.append("\n\n" if gap > typical * paragraph_gap_ratio else "\n")
        parts.append(cur.text)
    return "".join(parts)
