"""Synthetic QA generation: sample passages, ask an LLM for a grounded question.

Each generated case keeps the answer span as evidence only if that span can be
found in the source passage. Questions the passage cannot back up are dropped,
so the dataset never rewards retrieving text that doesn't exist.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Iterable, Iterator
from typing import Any, TypeVar

from app.components.base import LLM
from app.core.logging import get_logger
from app.domain.evaluation import EvalCase
from app.domain.models import ChatMessage, Chunk
from app.evaluation.scoring import EvidenceMatcher

log = get_logger(__name__)
T = TypeVar("T")

SYSTEM_PROMPT = (
    "You write evaluation questions for a document search system. Given one passage, "
    "write ONE specific factual question that the passage answers, and the answer. "
    "The answer must be a short phrase copied word for word from the passage. "
    'Reply with JSON only: {"question": "...", "answer": "..."}'
)


def reservoir_sample(items: Iterable[T], n: int, rng: random.Random) -> list[T]:
    """Algorithm R: a uniform sample of ``n`` items from a stream of unknown length,
    in one pass and O(n) memory (a collection's chunks may not fit in a list)."""
    sample: list[T] = []
    for i, item in enumerate(items):
        if i < n:
            sample.append(item)
        else:
            j = rng.randint(0, i)
            if j < n:
                sample[j] = item
    return sample


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Find the first balanced ``{...}`` in LLM output and parse it. Models often
    wrap JSON in prose or code fences; a brace-depth scan (string-aware) finds it."""
    start = text.find("{")
    while start != -1:
        depth, in_str, escaped = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        value = json.loads(text[start : i + 1])
                    except json.JSONDecodeError:
                        break
                    return value if isinstance(value, dict) else None
        start = text.find("{", start + 1)
    return None


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def _best_sentence(passage: str, answer: str, matcher: EvidenceMatcher) -> str | None:
    """Fallback evidence: the passage sentence that best contains the answer."""
    for sentence in _SENTENCE_SPLIT.split(passage):
        sentence = sentence.strip()
        if len(sentence) >= 8 and matcher.matches(answer, sentence):
            return sentence
    return None


class QuestionGenerator:
    def __init__(self, llm: LLM, *, min_chars: int = 120, seed: int = 7) -> None:
        self.llm = llm
        self.min_chars = min_chars
        self.rng = random.Random(seed)
        self.matcher = EvidenceMatcher(threshold=0.8)

    def candidates(self, chunks: Iterable[Chunk], n: int) -> list[Chunk]:
        informative: Iterator[Chunk] = (c for c in chunks if len(c.text) >= self.min_chars)
        return reservoir_sample(informative, n, self.rng)

    def case_from_chunk(self, chunk: Chunk) -> EvalCase | None:
        reply = self.llm.complete(
            [
                ChatMessage(role="system", content=SYSTEM_PROMPT),
                ChatMessage(role="user", content=f"Passage:\n{chunk.text}"),
            ]
        )
        data = extract_json_object(reply)
        if not data:
            log.info("Generator reply had no JSON; skipped chunk %s", chunk.id)
            return None
        question = str(data.get("question", "")).strip()
        answer = str(data.get("answer", "")).strip()
        if not question or not answer:
            return None
        if self.matcher.matches(answer, chunk.text):
            evidence = answer
        else:
            fallback = _best_sentence(chunk.text, answer, self.matcher)
            if fallback is None:
                log.info("Answer %r not found in its passage; skipped", answer[:60])
                return None
            evidence = fallback
        return EvalCase(
            question=question,
            reference_answer=answer,
            evidence=[evidence],
            metadata={
                "source": "generated",
                "document_id": chunk.document_id,
                "page": chunk.page,
                "passage": chunk.text[:600],
            },
        )

    def generate(self, chunks: Iterable[Chunk], n: int) -> list[EvalCase]:
        # Sample extra passages: some fail the grounding check
        cases: list[EvalCase] = []
        for chunk in self.candidates(chunks, n * 2):
            if len(cases) >= n:
                break
            case = self.case_from_chunk(chunk)
            if case is not None:
                cases.append(case)
        return cases
