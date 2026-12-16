import pytest

from shrag.models import Chunk, RetrievedChunk
from shrag.retrieval.pipeline import RetrievalStrategy, SearchPipeline


def hit(chunk_id: str, score: float = 0.5) -> RetrievedChunk:
    return RetrievedChunk(Chunk(chunk_id, "d", "a.txt", chunk_id, 0), score)


class Stub:
    """A retriever that returns scripted lists per query and records its calls."""

    def __init__(self, by_query: dict[str, list[RetrievedChunk]]) -> None:
        self.by_query, self.calls = by_query, []

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        self.calls.append((query, k))
        return self.by_query.get(query, [])[:k]


class StubExpander:
    def __init__(self, queries: list[str]) -> None:
        self.queries = queries

    def expand(self, query: str) -> list[str]:
        return self.queries


class StubReranker:
    """Reverses the candidate list and records what it was asked."""

    model_name = "stub"

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str]]] = []

    def rerank(self, query, hits):
        self.calls.append((query, [h.chunk.chunk_id for h in hits]))
        scored = [RetrievedChunk(h.chunk, h.retrieval_score, float(i)) for i, h in enumerate(hits)]
        return scored[::-1]  # later candidates get higher scores, so the list is reversed


def ids(hits) -> list[str]:
    return [h.chunk.chunk_id for h in hits]


def test_dense_only_returns_first_stage_results() -> None:
    dense = Stub({"q": [hit("a"), hit("b")]})
    result = SearchPipeline(dense).search("q", RetrievalStrategy(top_k=10), k=3)
    assert ids(result.hits) == ["a", "b"] and result.queries == ["q"]
    assert dense.calls == [("q", 10)]  # limit = max(top_k, k)
    assert set(result.timings_ms) == {"expand", "search", "rerank"}


def test_limit_grows_with_requested_k() -> None:
    dense = Stub({"q": []})
    SearchPipeline(dense).search("q", RetrievalStrategy(top_k=5), k=30)
    assert dense.calls == [("q", 30)]


def test_hybrid_fuses_dense_and_keyword() -> None:
    dense = Stub({"q": [hit("a"), hit("b")]})
    keyword = Stub({"q": [hit("b"), hit("c")]})
    result = SearchPipeline(dense, keyword).search("q", RetrievalStrategy(hybrid=True))
    assert ids(result.hits) == ["b", "a", "c"]


def test_query_expansion_searches_every_rewrite() -> None:
    dense = Stub({"q": [hit("a")], "q2": [hit("b"), hit("a")]})
    pipeline = SearchPipeline(dense, expander=StubExpander(["q", "q2"]))
    result = pipeline.search("q", RetrievalStrategy(expand_queries=True))
    assert result.queries == ["q", "q2"] and [c[0] for c in dense.calls] == ["q", "q2"]
    assert ids(result.hits) == ["a", "b"]  # 'a' is found by both rewrites


def test_rerank_judges_the_original_query_and_reorders() -> None:
    dense = Stub({"q": [hit("a"), hit("b"), hit("c")], "q2": [hit("c")]})
    reranker = StubReranker()
    pipeline = SearchPipeline(dense, reranker=reranker, expander=StubExpander(["q", "q2"]))
    result = pipeline.search("q", RetrievalStrategy(expand_queries=True, rerank=True))
    assert reranker.calls[0] == ("q", ["c", "a", "b"])  # original query; candidates fused by RRF
    assert ids(result.hits) == ["b", "a", "c"]  # the reranker's order is what comes out
    assert all(h.rerank_score is not None for h in result.hits)


def test_reranker_not_called_when_nothing_was_retrieved() -> None:
    reranker = StubReranker()
    result = SearchPipeline(Stub({}), reranker=reranker).search("q", RetrievalStrategy(rerank=True))
    assert result.hits == [] and reranker.calls == []


@pytest.mark.parametrize(
    "strategy", [RetrievalStrategy(hybrid=True), RetrievalStrategy(expand_queries=True), RetrievalStrategy(rerank=True)]
)
def test_missing_components_are_reported(strategy) -> None:
    with pytest.raises(ValueError, match="no|but"):
        SearchPipeline(Stub({})).search("q", strategy)


def test_strategy_retriever_behaves_like_any_retriever() -> None:
    dense = Stub({"q": [hit("a"), hit("b"), hit("c")]})
    retriever = SearchPipeline(dense).with_strategy(RetrievalStrategy(top_k=10))
    assert ids(retriever.retrieve(" q ", 2)) == ["a", "b"]
    with pytest.raises(ValueError):
        retriever.retrieve("  ", 2)


def test_strategy_validation() -> None:
    with pytest.raises(ValueError):
        RetrievalStrategy(top_k=0)
