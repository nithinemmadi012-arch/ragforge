from __future__ import annotations

import math

import numpy as np
import pytest

from app.algorithms import metrics, splitters
from app.algorithms.bm25 import BM25Index, tokenize
from app.algorithms.fusion import maximal_marginal_relevance, reciprocal_rank_fusion
from app.algorithms.lru import LRUCache
from app.algorithms.topk import top_k, top_k_indices

# --------------------------------------------------------------------------- top-k


def test_top_k_matches_sorting() -> None:
    rng = np.random.default_rng(0)
    values = rng.random(1000).tolist()
    assert top_k(values, 7, key=lambda v: v) == sorted(values, reverse=True)[:7]


def test_top_k_edge_cases() -> None:
    assert top_k([], 3, key=float) == []
    assert top_k([1, 2], 0, key=float) == []
    assert top_k([3, 1, 2], 10, key=float) == [3, 2, 1]


def test_top_k_ties_keep_first_seen_order() -> None:
    items = [("a", 1.0), ("b", 1.0), ("c", 0.5)]
    assert [i for i, _ in top_k(items, 2, key=lambda t: t[1])] == ["a", "b"]


def test_top_k_indices() -> None:
    scores = np.array([0.1, 0.9, 0.5, 0.7])
    assert top_k_indices(scores, 2).tolist() == [1, 3]
    assert top_k_indices(scores, 10).tolist() == [1, 3, 2, 0]
    assert top_k_indices(np.array([]), 3).tolist() == []


# --------------------------------------------------------------------------- splitters


def test_fixed_size_split_overlap() -> None:
    chunks = splitters.fixed_size_split("abcdefghij", chunk_size=4, overlap=2)
    assert chunks == ["abcd", "cdef", "efgh", "ghij"]


@pytest.mark.parametrize("size,overlap", [(0, 0), (10, 10), (10, -1)])
def test_split_rejects_bad_sizes(size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        splitters.fixed_size_split("text", size, overlap)


def test_recursive_split_respects_size_and_prefers_paragraphs() -> None:
    para = "Sentence one is here. Sentence two is here. "
    text = "\n\n".join([para * 3] * 4)
    chunks = splitters.recursive_split(text, chunk_size=150, overlap=30)
    assert all(len(c) <= 150 for c in chunks)
    assert len(chunks) >= 4
    # nothing is lost: every sentence shows up somewhere
    assert all("Sentence one" in c or "Sentence two" in c for c in chunks)


def test_recursive_split_hard_splits_unbreakable_text() -> None:
    chunks = splitters.recursive_split("x" * 1000, chunk_size=100, overlap=0)
    assert all(len(c) <= 100 for c in chunks)
    assert "".join(chunks) == "x" * 1000


def test_recursive_split_short_text_single_chunk() -> None:
    assert splitters.recursive_split("short text", 100, 10) == ["short text"]
    assert splitters.recursive_split("   ", 100, 10) == []


def test_sentence_split_never_cuts_sentences() -> None:
    text = "The invoice is due. Payment is late! Who pays? The client does."
    chunks = splitters.sentence_split(text, chunk_size=40, overlap_sentences=1)
    assert all(len(c) <= 40 for c in chunks)
    for chunk in chunks:
        assert chunk.endswith((".", "!", "?"))
    assert "Payment is late!" in chunks[1]  # overlap carried forward


def test_markdown_sections_track_header_path() -> None:
    md = (
        "# Invoice\nintro\n## Items\nline 1\n```\n# not a header\n```\n## Totals\nsum\n# Notes\nbye"
    )
    sections = splitters.markdown_sections(md)
    assert sections[0] == (["Invoice"], "intro")
    assert sections[1][0] == ["Invoice", "Items"] and "# not a header" in sections[1][1]
    assert sections[2] == (["Invoice", "Totals"], "sum")
    assert sections[3] == (["Notes"], "bye")


def test_semantic_breakpoints_detect_topic_shift() -> None:
    a, b = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    vecs = np.stack([a, a, a, b, b])
    assert splitters.semantic_breakpoints(vecs, percentile=50) == [3]
    groups = splitters.group_by_breakpoints(["s1", "s2", "s3", "s4", "s5"], [3])
    assert groups == ["s1 s2 s3", "s4 s5"]


# --------------------------------------------------------------------------- BM25


def test_tokenize_keeps_identifiers_and_drops_stopwords() -> None:
    assert tokenize("The Invoice INV-00987 total is 12.50") == [
        "invoice",
        "inv-00987",
        "total",
        "12.50",
    ]


def test_bm25_matches_hand_computed_score() -> None:
    docs = ["apple banana", "apple apple cherry", "banana cherry durian"]
    index = BM25Index(k1=1.5, b=0.75).fit(docs)
    # Hand computation for query "apple" on doc 1 (tf=2, |D|=3, avgdl=8/3, N=3, df=2)
    idf = math.log(1 + (3 - 2 + 0.5) / (2 + 0.5))
    norm = 1.5 * (1 - 0.75 + 0.75 * 3 / (8 / 3))
    expected = idf * 2 * 2.5 / (2 + norm)
    assert index.scores("apple")[1] == pytest.approx(expected)
    # doc 1 (two "apple") outranks doc 0 (one), doc 2 has none
    ranked = index.search("apple", 3)
    assert [i for i, _ in ranked] == [1, 0]


def test_bm25_empty_and_unknown_terms() -> None:
    assert BM25Index().fit([]).search("anything", 5) == []
    assert BM25Index().fit(["a doc"]).search("zzz", 5) == []


# --------------------------------------------------------------------------- fusion


def test_rrf_rewards_agreement() -> None:
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]], k=60)
    ids = [i for i, _ in fused]
    assert set(ids[:2]) == {"a", "b"}
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 62)
    assert ids[-2:] == ["c", "d"]


def test_rrf_weights() -> None:
    fused = reciprocal_rank_fusion([["a"], ["b"]], weights=[1.0, 2.0])
    assert fused[0][0] == "b"
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"]], weights=[1.0, 2.0])


def test_mmr_prefers_diversity() -> None:
    q = np.array([1.0, 0.0])
    docs = np.array([[1.0, 0.0], [0.999, 0.0447], [0.7071, 0.7071]])
    docs = docs / np.linalg.norm(docs, axis=1, keepdims=True)
    assert maximal_marginal_relevance(q, docs, 2, lambda_mult=1.0) == [0, 1]  # pure relevance
    assert maximal_marginal_relevance(q, docs, 2, lambda_mult=0.3) == [0, 2]  # skips near-dup


# --------------------------------------------------------------------------- metrics


def test_retrieval_metrics() -> None:
    retrieved = ["d3", "d1", "d7", "d2"]
    relevant = {"d1", "d2"}
    assert metrics.precision_at_k(retrieved, relevant, 2) == 0.5
    assert metrics.recall_at_k(retrieved, relevant, 4) == 1.0
    assert metrics.hit_rate_at_k(retrieved, relevant, 1) == 0.0
    assert metrics.reciprocal_rank(retrieved, relevant) == 0.5
    # nDCG: relevant at ranks 2 and 4 vs ideal ranks 1 and 2
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    idcg = 1 / math.log2(2) + 1 / math.log2(3)
    assert metrics.ndcg_at_k(retrieved, relevant, 4) == pytest.approx(dcg / idcg)
    assert metrics.ndcg_at_k(["a"], set(), 3) == 0.0


# --------------------------------------------------------------------------- LRU


def test_lru_evicts_least_recently_used() -> None:
    cache: LRUCache[str, int] = LRUCache(2)
    cache.put("a", 1)
    cache.put("b", 2)
    assert cache.get("a") == 1  # a is now most recent
    cache.put("c", 3)  # evicts b
    assert "b" not in cache and cache.get("c") == 3
    assert cache.hit_rate == pytest.approx(2 / 2)
