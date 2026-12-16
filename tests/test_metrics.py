import pytest

from shrag.evaluation.dataset import EvalCase
from shrag.evaluation.metrics import (
    chunk_coverage,
    hit_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from shrag.models import Chunk

R = frozenset({0})  # relevant chunk covering phrase 0
B = frozenset({1})  # relevant chunk covering phrase 1
N: frozenset[int] = frozenset()  # not relevant

# Ranks:   1  2  3  4  5
COVERAGE = [N, R, N, B, N]


def test_precision_at_k() -> None:
    assert precision_at_k(COVERAGE, 1) == 0.0
    assert precision_at_k(COVERAGE, 2) == 0.5
    assert precision_at_k(COVERAGE, 4) == 0.5
    assert precision_at_k(COVERAGE, 5) == pytest.approx(0.4)


def test_precision_divides_by_returned_count_when_fewer_than_k() -> None:
    assert precision_at_k([R, N], 10) == 0.5
    assert precision_at_k([], 5) == 0.0


def test_recall_at_k_counts_evidence_phrases() -> None:
    assert recall_at_k(COVERAGE, 1, 2) == 0.0
    assert recall_at_k(COVERAGE, 2, 2) == 0.5  # only phrase 0 found
    assert recall_at_k(COVERAGE, 4, 2) == 1.0  # both found
    assert recall_at_k([], 5, 2) == 0.0


def test_duplicate_evidence_in_overlapping_chunks_is_not_double_counted() -> None:
    assert recall_at_k([R, R], 2, 1) == 1.0


def test_hit_and_reciprocal_rank() -> None:
    assert not hit_at_k(COVERAGE, 1) and hit_at_k(COVERAGE, 2)
    assert reciprocal_rank(COVERAGE) == 0.5
    assert reciprocal_rank([B]) == 1.0
    assert reciprocal_rank([N, N]) == 0.0 and reciprocal_rank([]) == 0.0


def make_case(source: str = "a.txt", answerable: bool = True) -> EvalCase:
    return EvalCase(
        "q", "question?", answerable, "ans",
        source if answerable else None, ("Return Within 30 days", "2% fee") if answerable else (),
    )


def test_chunk_coverage_matches_phrases_ignoring_case_and_layout() -> None:
    chunk = Chunk("c", "d", "a.txt", "Items:\n\nreturn   within 30 DAYS only.", 0)
    assert chunk_coverage(chunk, make_case()) == frozenset({0})


def test_chunk_coverage_requires_the_right_source() -> None:
    chunk = Chunk("c", "d", "other.txt", "return within 30 days", 0)
    assert chunk_coverage(chunk, make_case()) == frozenset()


def test_unanswerable_cases_have_no_relevant_chunks() -> None:
    chunk = Chunk("c", "d", "a.txt", "return within 30 days", 0)
    assert chunk_coverage(chunk, make_case(answerable=False)) == frozenset()
