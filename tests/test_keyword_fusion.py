from pathlib import Path

import pytest

from shrag.models import Chunk, RetrievedChunk
from shrag.retrieval.fusion import reciprocal_rank_fusion
from shrag.retrieval.indexer import build_index
from shrag.retrieval.keyword import BM25Retriever, tokenize
from shrag.retrieval.vector_store import VectorStore

TEXTS = [
    "Error E-4012 means the license key has expired.",
    "Cats purr and chase mice around the house.",
    "The license agreement is renewed every year.",
    "Python is popular for data science work.",
    "Retrieval finds passages before answering questions.",
    "Shipping takes five business days.",
]
CHUNKS = [Chunk(f"c{i}", f"d{i}", "a.txt", t, 0) for i, t in enumerate(TEXTS)]


def hit(chunk_id: str, score: float = 0.0) -> RetrievedChunk:
    return RetrievedChunk(Chunk(chunk_id, "d", "a.txt", chunk_id, 0), score)


def test_tokenize_keeps_codes_and_their_parts() -> None:
    tokens = tokenize("Error E-4012!")
    assert {"error", "e", "4012", "e-4012"} <= set(tokens)


def test_bm25_finds_exact_code_and_its_fragment() -> None:
    bm25 = BM25Retriever(CHUNKS)
    assert [h.chunk.chunk_id for h in bm25.retrieve("E-4012", 5)] == ["c0"]
    assert [h.chunk.chunk_id for h in bm25.retrieve("4012", 5)] == ["c0"]


def test_bm25_ranks_and_limits_results() -> None:
    bm25 = BM25Retriever(CHUNKS)
    hits = bm25.retrieve("license", 1)
    assert len(hits) == 1 and hits[0].chunk.chunk_id in {"c0", "c2"} and hits[0].retrieval_score > 0
    both = bm25.retrieve("license", 5)
    assert {h.chunk.chunk_id for h in both} == {"c0", "c2"}
    assert both[0].retrieval_score >= both[1].retrieval_score


def test_bm25_no_match_blank_query_and_empty_corpus() -> None:
    assert BM25Retriever(CHUNKS).retrieve("zzzzqq", 5) == []
    assert BM25Retriever(CHUNKS).retrieve("   ", 5) == []
    assert BM25Retriever([]).retrieve("anything", 5) == []
    with pytest.raises(ValueError):
        BM25Retriever(CHUNKS).retrieve("cats", 0)


def test_rrf_rewards_chunks_found_by_both_lists() -> None:
    fused = reciprocal_rank_fusion([[hit("x"), hit("y")], [hit("y")]], k=60)
    assert [h.chunk.chunk_id for h in fused] == ["y", "x"]
    assert fused[0].retrieval_score == pytest.approx(1 / 62 + 1 / 61)
    assert fused[1].retrieval_score == pytest.approx(1 / 61)


def test_rrf_ties_keep_first_seen_order_and_merge_duplicates() -> None:
    fused = reciprocal_rank_fusion([[hit("a"), hit("b")], [hit("b"), hit("a")]])
    assert [h.chunk.chunk_id for h in fused] == ["a", "b"]  # equal totals
    assert len(reciprocal_rank_fusion([[hit("a"), hit("a")]])) == 1


def test_rrf_edge_cases() -> None:
    assert reciprocal_rank_fusion([]) == [] and reciprocal_rank_fusion([[], []]) == []
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([[hit("a")]], k=0)


def test_all_chunks_roundtrip_from_the_vector_store(tmp_path: Path, embedder) -> None:
    store = VectorStore(tmp_path / "chroma", "all-chunks", embedder.model_name)
    chunks = [Chunk(f"c{i}", f"d{i}", "a.txt", t, 0, page=i or None) for i, t in enumerate(TEXTS)]
    build_index(chunks, embedder, store)
    assert store.all_chunks() == chunks
    assert [h.chunk.chunk_id for h in BM25Retriever(store.all_chunks()).retrieve("E-4012", 3)] == ["c0"]
