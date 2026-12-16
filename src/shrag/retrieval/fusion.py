"""Combine several ranked lists into one (Reciprocal Rank Fusion)."""

from collections.abc import Sequence

from shrag.models import RetrievedChunk


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[RetrievedChunk]], k: int = 60
) -> list[RetrievedChunk]:
    """Score each chunk by the sum of 1 / (k + rank) over every list it appears in.

    Only RANKS are used, so lists with different score scales (cosine vs BM25) can be
    mixed safely. A chunk near the top of several lists wins. The returned
    `retrieval_score` is the fused score, NOT a cosine similarity.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    totals: dict[str, float] = {}
    first_seen: dict[str, RetrievedChunk] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            chunk_id = hit.chunk.chunk_id
            totals[chunk_id] = totals.get(chunk_id, 0.0) + 1.0 / (k + rank)
            first_seen.setdefault(chunk_id, hit)
    ordered = sorted(totals, key=lambda cid: totals[cid], reverse=True)  # stable on ties
    return [RetrievedChunk(first_seen[cid].chunk, totals[cid]) for cid in ordered]
