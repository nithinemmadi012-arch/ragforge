"""Prompt construction for grounded, cited answers."""

from __future__ import annotations

from collections.abc import Sequence

from app.domain.models import ChatMessage, ScoredChunk

SYSTEM_PROMPT = """You are a precise assistant that answers questions using ONLY the provided sources.

Rules:
- Base every statement on the sources. If they do not contain the answer, say "I could not find this in the documents." Do not guess.
- Cite sources inline with their number in square brackets, e.g. [1] or [2][3].
- Be concise. Quote exact figures, names, dates and identifiers as written in the sources.
- Answer in the language of the question."""


def format_context(contexts: Sequence[ScoredChunk], max_chars_per_chunk: int = 2000) -> str:
    blocks = []
    for i, item in enumerate(contexts, start=1):
        c = item.chunk
        where = c.metadata.get("source", "document")
        if c.page is not None:
            where += f", page {c.page}"
        text = (
            c.text if len(c.text) <= max_chars_per_chunk else c.text[:max_chars_per_chunk] + " ..."
        )
        blocks.append(f"[{i}] ({where})\n{text}")
    return "\n\n".join(blocks)


def build_messages(question: str, contexts: Sequence[ScoredChunk]) -> list[ChatMessage]:
    user = (
        f"Sources:\n\n{format_context(contexts)}\n\n---\nQuestion: {question}"
        if contexts
        else f"No sources were retrieved.\n\nQuestion: {question}"
    )
    return [
        ChatMessage(role="system", content=SYSTEM_PROMPT),
        ChatMessage(role="user", content=user),
    ]
