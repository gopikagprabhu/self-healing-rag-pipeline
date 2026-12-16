"""Retrieval metrics. All take `coverage`: for each retrieved chunk (best first), the set
of evidence-phrase indexes it contains. An empty set means the chunk is not relevant."""

from collections.abc import Sequence

from shrag.evaluation.dataset import EvalCase, normalize
from shrag.models import Chunk

Coverage = Sequence[frozenset[int]]


def chunk_coverage(chunk: Chunk, case: EvalCase) -> frozenset[int]:
    """Which of the case's evidence phrases appear in this chunk (right source only)."""
    if not case.answerable or chunk.source != case.source:
        return frozenset()
    text = normalize(chunk.text)
    return frozenset(i for i, phrase in enumerate(case.evidence) if normalize(phrase) in text)


def precision_at_k(coverage: Coverage, k: int) -> float:
    """Share of the top-k chunks that are relevant (divided by how many were returned)."""
    window = coverage[:k]
    return sum(bool(c) for c in window) / len(window) if window else 0.0


def recall_at_k(coverage: Coverage, k: int, total_phrases: int) -> float:
    """Share of the evidence phrases found somewhere in the top-k chunks."""
    found: set[int] = set().union(*coverage[:k]) if coverage[:k] else set()
    return len(found) / total_phrases


def hit_at_k(coverage: Coverage, k: int) -> bool:
    """Is at least one relevant chunk in the top-k?"""
    return any(coverage[:k])


def reciprocal_rank(coverage: Coverage) -> float:
    """1 / rank of the first relevant chunk, or 0 if there is none."""
    for rank, covered in enumerate(coverage, start=1):
        if covered:
            return 1.0 / rank
    return 0.0
