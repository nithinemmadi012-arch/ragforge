"""Evaluation: metrics, evidence matching, per-case scoring, generation helpers."""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Sequence

import pytest
from pydantic import ValidationError

from app.algorithms.metrics import (
    exact_match,
    ndcg_binary_at_k,
    normalize_answer,
    percentile,
    token_f1,
)
from app.components.base import LLM
from app.domain.evaluation import EvalCase, EvalConfig, EvalRunRequest
from app.domain.models import Answer, ChatMessage, Chunk, QueryOptions, ScoredChunk
from app.evaluation.generation import QuestionGenerator, extract_json_object, reservoir_sample
from app.evaluation.scoring import (
    EvidenceMatcher,
    aggregate_latency,
    aggregate_metrics,
    final_ranking,
    score_case,
)

# --------------------------------------------------------------------------- metrics


def test_percentile_matches_numpy_linear_interpolation() -> None:
    values = [10.0, 20.0, 30.0, 40.0]
    assert percentile(values, 0) == 10.0
    assert percentile(values, 100) == 40.0
    assert percentile(values, 50) == 25.0
    assert percentile(values, 95) == pytest.approx(38.5)
    assert percentile([], 50) == 0.0
    with pytest.raises(ValueError):
        percentile(values, 101)


def test_answer_normalisation_f1_and_exact_match() -> None:
    assert normalize_answer("The Total: ₹75,000!") == ["total", "75", "000"]
    assert exact_match("the INV-1023", "INV 1023") == 1.0
    assert exact_match("INV-1024", "INV-1023") == 0.0
    # pred tokens {technova, solutions, ltd}, ref {technova, solutions}: P=2/3, R=1
    assert token_f1("TechNova Solutions Ltd", "TechNova Solutions") == pytest.approx(0.8)
    assert token_f1("nothing", "TechNova") == 0.0
    assert token_f1("", "") == 1.0


def test_ndcg_binary_uses_known_ideal_count() -> None:
    # one relevant item, found at rank 2: (1/log2(3)) / (1/log2(2))
    assert ndcg_binary_at_k([False, True, False], 1, 3) == pytest.approx(1 / math.log2(3))
    assert ndcg_binary_at_k([True, True], 2, 2) == 1.0
    # two spans to find but only one hit at rank 1: 1 / (1 + 1/log2(3))
    assert ndcg_binary_at_k([True, False], 2, 2) == pytest.approx(1 / (1 + 1 / math.log2(3)))
    assert ndcg_binary_at_k([True], 0, 3) == 0.0


# --------------------------------------------------------------------------- matching


def test_evidence_matcher_exact_fuzzy_and_whole_tokens() -> None:
    m = EvidenceMatcher(threshold=0.8)
    chunk = "Invoice #: INV-1023\nDate: 2025-06-12\nTotal Amount   ₹75,000"
    assert m.matches("INV-1023", chunk)
    assert m.matches("total amount ₹75,000", chunk)  # whitespace/case/symbols ignored
    assert not m.matches("75", "Total 750")  # whole tokens only
    # fuzzy: 4 of 5 tokens present (OCR dropped "development") passes at 0.8
    assert m.matches("backend development services cost forty", "backend services cost forty")
    assert not EvidenceMatcher(threshold=1.0).matches(
        "backend development services cost forty", "backend services cost forty"
    )
    assert not m.matches("   ", chunk)
    with pytest.raises(ValueError):
        EvidenceMatcher(threshold=0)


# --------------------------------------------------------------------------- scoring


def _sc(cid: str, text: str, score: float = 1.0) -> ScoredChunk:
    return ScoredChunk(chunk=Chunk(id=cid, document_id="d", text=text, index=0), score=score)


def _answer(contexts: list[ScoredChunk], retrieved: list[ScoredChunk], text: str | None) -> Answer:
    return Answer(
        question="q",
        answer=text,
        contexts=contexts,
        retrieved=retrieved,
        timings_ms={"retrieve": 5.0, "rerank": 1.0, "total": 6.0},
        options=QueryOptions(llm=None),
    )


def test_final_ranking_puts_reranked_first_then_remaining_candidates() -> None:
    a, b, c = _sc("a", "x"), _sc("b", "y"), _sc("c", "z")
    ranking = final_ranking(_answer([c], [a, b, c], None))
    assert [s.chunk.id for s in ranking] == ["c", "a", "b"]


def test_score_case_retrieval_and_answer_metrics() -> None:
    noise1, noise2 = _sc("n1", "Website design costs"), _sc("n2", "Maintenance six months")
    seller = _sc("s", "From: TechNova Solutions, Bangalore")
    number = _sc("i", "Invoice #: INV-1023")
    case = EvalCase(
        question="Who issued invoice INV-1023?",
        reference_answer="TechNova Solutions",
        evidence=["TechNova Solutions", "INV-1023"],
    )
    # retriever order: noise1, seller, noise2, number; reranker promotes seller
    answer = _answer(
        contexts=[seller, noise1],
        retrieved=[noise1, seller, noise2, number],
        text="TechNova Solutions issued it",
    )
    result = score_case(case, answer, [1, 3, 4], EvidenceMatcher())
    # final ranking: seller, noise1, noise2, number
    assert result.relevant_ranks == [1, 4]
    m = result.metrics
    assert m["mrr"] == 1.0 and m["mrr_before_rerank"] == 0.5  # reranker lift is visible
    assert m["recall@1"] == 0.5 and m["recall@3"] == 0.5 and m["recall@4"] == 1.0
    assert m["hit@1"] == 1.0 and m["precision@4"] == 0.5
    assert result.evidence_found == {"1": 1, "3": 1, "4": 2}
    assert 0 < m["ndcg@4"] < 1
    # stored metrics are rounded to 4 decimals
    assert m["answer_f1"] == pytest.approx(
        token_f1("TechNova Solutions issued it", "TechNova Solutions"), abs=1e-4
    )
    assert m["answer_em"] == 0.0
    assert result.top_chunk and result.top_chunk.startswith("From: TechNova")


def test_score_case_without_answer_or_hits() -> None:
    case = EvalCase(question="q?", evidence=["not present anywhere"])
    result = score_case(
        case, _answer([_sc("a", "abc")], [_sc("a", "abc")], None), [1], EvidenceMatcher()
    )
    assert result.metrics["mrr"] == 0.0 and result.metrics["recall@1"] == 0.0
    assert "answer_f1" not in result.metrics


def test_aggregation_skips_failed_cases() -> None:
    case = EvalCase(question="q?", evidence=["abc"])
    good = score_case(
        case, _answer([_sc("a", "abc")], [_sc("a", "abc")], None), [1], EvidenceMatcher()
    )
    bad = good.model_copy(update={"error": "boom", "metrics": {"mrr": 0.0}})
    agg = aggregate_metrics([good, bad])
    assert agg["mrr"] == 1.0 and agg["recall@1"] == 1.0
    lat = aggregate_latency([good, bad])
    assert lat["total"] == {"mean": 6.0, "p50": 6.0, "p95": 6.0}


# --------------------------------------------------------------------------- models


def test_eval_case_defaults_and_validation() -> None:
    case = EvalCase(question="  What is the total?  ", reference_answer="₹75,000")
    assert case.question == "What is the total?" and case.evidence == ["₹75,000"]
    with pytest.raises(ValidationError):
        EvalCase(question="no ground truth")
    with pytest.raises(ValidationError):
        EvalCase(question="   ", evidence=["x"])


def test_run_request_normalises_k_and_labels() -> None:
    req = EvalRunRequest(
        dataset_id="d", collection_ids=["a", "a", "b"], configs=[EvalConfig()], k_values=[5, 1, 5]
    )
    assert req.k_values == [1, 5] and req.collection_ids == ["a", "b"]
    assert req.configs[0].label == "dense + none"
    with pytest.raises(ValidationError):
        EvalRunRequest(dataset_id="d", collection_ids=["a"], configs=[EvalConfig()], k_values=[0])


# --------------------------------------------------------------------------- generation


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"question": "Q?", "answer": "A"}', {"question": "Q?", "answer": "A"}),
        (
            'Sure!\n```json\n{"question": "Q?", "answer": "A"}\n```',
            {"question": "Q?", "answer": "A"},
        ),
        ('{"a": {"b": "}"}, "c": 1} trailing', {"a": {"b": "}"}, "c": 1}),
        ('{not json} then {"ok": true}', {"ok": True}),
        ("no braces here", None),
        ("[1, 2, 3]", None),
    ],
)
def test_extract_json_object(text: str, expected: dict | None) -> None:
    assert extract_json_object(text) == expected


def test_reservoir_sample_is_uniform_and_bounded() -> None:
    assert reservoir_sample(range(3), 5, random.Random(0)) == [0, 1, 2]
    sample = reservoir_sample(range(1000), 10, random.Random(1))
    assert len(sample) == 10 and len(set(sample)) == 10
    # every item should be picked roughly n/N of the time
    counts: Counter[int] = Counter()
    rng = random.Random(2)
    for _ in range(4000):
        counts.update(reservoir_sample(range(20), 5, rng))
    assert all(800 < counts[i] < 1200 for i in range(20))  # expected 1000 each


class _ScriptedLLM(LLM):
    def __init__(self, replies: list[str]) -> None:
        super().__init__(name="scripted")
        self.replies = replies

    def complete(self, messages: Sequence[ChatMessage]) -> str:
        return self.replies.pop(0) if self.replies else "{}"


def test_question_generator_keeps_only_grounded_cases() -> None:
    passage = "Invoice #: INV-1023 was issued by TechNova Solutions on 2025-06-12. " * 3
    chunks = [Chunk(id=f"c{i}", document_id="d", text=passage, index=i) for i in range(4)]
    llm = _ScriptedLLM(
        [
            '{"question": "What is the invoice number?", "answer": "INV-1023"}',
            '{"question": "Who paid?", "answer": "Acme Corp"}',  # not in passage: dropped
            "I cannot help with that",  # no JSON: dropped
            '{"question": "When?", "answer": "2025-06-12"}',
        ]
    )
    cases = QuestionGenerator(llm, seed=0).generate(chunks, 2)
    assert [c.reference_answer for c in cases] == ["INV-1023", "2025-06-12"]
    assert cases[0].evidence == ["INV-1023"] and cases[0].metadata["source"] == "generated"


def test_question_generator_skips_short_chunks() -> None:
    llm = _ScriptedLLM(['{"question": "Q?", "answer": "tiny"}'])
    tiny = [Chunk(id="t", document_id="d", text="tiny", index=0)]
    assert QuestionGenerator(llm).generate(tiny, 3) == []
