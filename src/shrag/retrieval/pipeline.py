"""Configurable search: dense, keyword, fusion, query expansion and reranking.

A RetrievalStrategy says which pieces to use. The self-healing controller (Phase 10)
recovers from failures by switching strategies, so each piece is optional.
"""

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass, field

from shrag.models import RetrievedChunk
from shrag.reranking.reranker import Reranker
from shrag.retrieval.base import Retriever
from shrag.retrieval.fusion import reciprocal_rank_fusion
from shrag.retrieval.query_expansion import QueryExpander

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RetrievalStrategy:
    name: str = "dense"
    top_k: int = 20  # candidates taken from each search
    hybrid: bool = False  # also run keyword search and fuse
    expand_queries: bool = False  # also search LLM rewrites of the query
    rerank: bool = False  # re-score candidates with the cross-encoder
    rrf_k: int = 60

    def __post_init__(self) -> None:
        if self.top_k <= 0 or self.rrf_k <= 0:
            raise ValueError("top_k and rrf_k must be positive")


@dataclass(frozen=True)
class SearchResult:
    hits: list[RetrievedChunk]  # final order (reranked if enabled)
    queries: list[str]  # queries actually searched
    timings_ms: dict[str, float] = field(default_factory=dict)


class SearchPipeline:
    def __init__(
        self,
        dense: Retriever,
        keyword: Retriever | None = None,
        reranker: Reranker | None = None,
        expander: QueryExpander | None = None,
    ) -> None:
        self.dense, self.keyword, self.reranker, self.expander = dense, keyword, reranker, expander

    def search(self, query: str, strategy: RetrievalStrategy, k: int | None = None) -> SearchResult:
        """Run the strategy. At least max(strategy.top_k, k) candidates are considered."""
        if strategy.hybrid and self.keyword is None:
            raise ValueError("strategy needs hybrid search but no keyword retriever was given")
        if strategy.expand_queries and self.expander is None:
            raise ValueError("strategy needs query expansion but no expander was given")
        if strategy.rerank and self.reranker is None:
            raise ValueError("strategy needs reranking but no reranker was given")

        limit = max(strategy.top_k, k or 0)
        timings: dict[str, float] = {}

        start = time.perf_counter()
        queries = self.expander.expand(query) if strategy.expand_queries and self.expander else [query]
        timings["expand"] = _ms(start)

        start = time.perf_counter()
        rankings: list[Sequence[RetrievedChunk]] = []
        for q in queries:
            rankings.append(self.dense.retrieve(q, limit))
            if strategy.hybrid and self.keyword is not None:
                rankings.append(self.keyword.retrieve(q, limit))
        candidates = (
            rankings[0] if len(rankings) == 1
            else reciprocal_rank_fusion(rankings, strategy.rrf_k)
        )
        candidates = list(candidates[:limit])
        timings["search"] = _ms(start)

        start = time.perf_counter()
        hits = candidates
        if strategy.rerank and self.reranker is not None and candidates:
            # Judge against the user's ORIGINAL question, not the rewrites.
            hits = self.reranker.rerank(query, candidates)
        timings["rerank"] = _ms(start)
        return SearchResult(hits, queries, timings)

    def with_strategy(self, strategy: RetrievalStrategy) -> "StrategyRetriever":
        return StrategyRetriever(self, strategy)


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 3)


class StrategyRetriever:
    """Adapter: a pipeline plus a fixed strategy looks like any other Retriever."""

    def __init__(self, pipeline: SearchPipeline, strategy: RetrievalStrategy) -> None:
        self.pipeline, self.strategy = pipeline, strategy

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        if not query.strip():
            raise ValueError("query must not be empty")
        return self.pipeline.search(query.strip(), self.strategy, k).hits[:k]
