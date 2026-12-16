import json
from pathlib import Path

import pytest

from shrag.detection.calibration import (
    calibrate_low_rerank,
    evaluate_rerank_detector,
    rerank_truth,
)
from shrag.detection.detector import DetectorThresholds, FailureDetector, first_stage_order
from shrag.evaluation.dataset import EvalCase
from shrag.evaluation.evaluator import CaseResult, RetrievalEvaluation
from shrag.models import Chunk, FailureType, RetrievedChunk


def rc(i: int, first_stage: float, rerank: float | None) -> RetrievedChunk:
    return RetrievedChunk(Chunk(f"c{i}", "d", "a.txt", "t", i), first_stage, rerank)


def detector(low_rerank: float | None = 0.0, context_size: int = 3) -> FailureDetector:
    return FailureDetector(DetectorThresholds(low_rerank=low_rerank), context_size)


def test_first_stage_order_undoes_reranking() -> None:
    hits = [rc(0, 0.2, 9.0), rc(1, 0.9, 5.0), rc(2, 0.5, 1.0)]  # listed in reranked order
    assert first_stage_order(hits) == [1, 2, 0]


def test_healthy_when_reranker_agrees_with_first_stage() -> None:
    hits = [rc(0, 0.9, 5.0), rc(1, 0.8, 1.0), rc(2, 0.7, -1.0)]
    assert detector().diagnose_reranked(hits).failure is FailureType.NONE


def test_irrelevant_results_when_best_rerank_score_is_low() -> None:
    hits = [rc(0, 0.9, -2.0), rc(1, 0.8, -3.0)]
    diagnosis = detector(low_rerank=0.0).diagnose_reranked(hits)
    assert diagnosis.failure is FailureType.IRRELEVANT_RESULTS
    assert diagnosis.signals["best_rerank_score"] == -2.0


def test_poor_ranking_when_best_chunk_was_deep_in_first_stage() -> None:
    # The reranker's favourite (c3) was only 4th by first-stage score.
    hits = [rc(3, 0.4, 8.0), rc(0, 0.9, 1.0), rc(1, 0.8, 0.5), rc(2, 0.6, 0.2)]
    diagnosis = detector(context_size=3).diagnose_reranked(hits)
    assert diagnosis.failure is FailureType.POOR_RANKING
    assert diagnosis.signals["best_first_stage_rank"] == 4.0
    assert detector(context_size=4).diagnose_reranked(hits).failure is FailureType.NONE


def test_reranked_diagnosis_guards() -> None:
    assert detector().diagnose_reranked([]).failure is FailureType.EMPTY_RETRIEVAL
    with pytest.raises(ValueError, match="not calibrated"):
        detector(low_rerank=None).diagnose_reranked([rc(0, 0.9, 1.0)])
    with pytest.raises(ValueError, match="reranked"):
        detector().diagnose_reranked([rc(0, 0.9, None)])


def test_thresholds_old_files_and_validation(tmp_path: Path) -> None:
    old = tmp_path / "thresholds.json"
    old.write_text(json.dumps({"low_top1": 0.42}), encoding="utf-8")  # a Phase 8 file
    loaded = DetectorThresholds.load(old)
    assert (loaded.low_top1, loaded.low_rerank) == (0.42, None)
    DetectorThresholds(0.42, -1.5).save(old)
    assert DetectorThresholds.load(old).low_rerank == -1.5
    with pytest.raises(ValueError):
        DetectorThresholds(low_rerank=float("nan"))


def make_result(case_id: str, scores: list[tuple[float, float]], relevant: int | None,
                answerable: bool = True) -> CaseResult:
    """`scores` are (first_stage, rerank) per hit in reranked order; `relevant` is the index
    of the hit that contains the evidence."""
    case = EvalCase(case_id, "q?", answerable, "a" if answerable else "",
                    "a.txt" if answerable else None, ("x",) if answerable else ())
    hits = [rc(i, f, r) for i, (f, r) in enumerate(scores)]
    coverage = [frozenset({0}) if i == relevant else frozenset() for i in range(len(hits))]
    return CaseResult(case, hits, coverage, 1.0)


def evaluation(*results: CaseResult, context_size: int = 2) -> RetrievalEvaluation:
    return RetrievalEvaluation(list(results), (3,), context_size)


GOOD = [(0.9, 2.0), (0.8, 0.0), (0.7, -1.0)]  # relevant hit is first in both rankings
BAD = [(0.5, -2.0), (0.4, -3.0), (0.3, -4.0)]  # nothing relevant


def test_truth_labels() -> None:
    assert rerank_truth(make_result("a", GOOD, relevant=0), 2) is FailureType.NONE
    assert rerank_truth(make_result("b", BAD, relevant=None), 2) is FailureType.IRRELEVANT_RESULTS
    assert rerank_truth(make_result("c", GOOD, None, answerable=False), 2) is FailureType.IRRELEVANT_RESULTS
    # Relevant chunk is hit 0 after reranking but only 3rd by first-stage score -> poor ranking.
    deep = [(0.3, 5.0), (0.9, 1.0), (0.8, 0.5)]
    assert rerank_truth(make_result("d", deep, relevant=0), 2) is FailureType.POOR_RANKING


def test_calibrate_low_rerank_separates_the_groups() -> None:
    ev = evaluation(
        make_result("g1", [(0.9, 2.0), (0.8, 0.5)], 0),
        make_result("g2", [(0.9, 1.0), (0.8, 0.2)], 0),
        make_result("b1", BAD, None),
        make_result("b2", [(0.5, -1.0), (0.4, -2.0)], None),
    )
    assert calibrate_low_rerank(ev) == pytest.approx(0.0)  # midpoint of -1.0 and 1.0


def test_calibrate_needs_reranked_hits() -> None:
    plain = RetrievalEvaluation(
        [CaseResult(make_result("a", GOOD, 0).case, [RetrievedChunk(Chunk("c", "d", "a", "t", 0), 0.9)],
                    [frozenset({0})], 1.0)], (3,), 2)
    with pytest.raises(ValueError, match="reranking enabled"):
        calibrate_low_rerank(plain)


def test_rerank_detector_confusion_matrix() -> None:
    deep = [(0.3, 5.0), (0.9, 1.0), (0.8, 0.5)]
    ev = evaluation(
        make_result("ok", GOOD, 0),  # truth none, predicted none
        make_result("irr", BAD, None),  # truth irrelevant, predicted irrelevant
        make_result("poor", deep, 0),  # truth poor_ranking, predicted poor_ranking
        make_result("miss", [(0.9, 3.0), (0.8, 1.0)], None),  # truth irrelevant, predicted none
    )
    report = evaluate_rerank_detector(ev, detector(low_rerank=0.0, context_size=2))
    assert report.n == 4 and report.accuracy == 0.75
    assert report.confusion == {
        "irrelevant_results->irrelevant_results": 1,
        "irrelevant_results->none": 1,
        "none->none": 1,
        "poor_ranking->poor_ranking": 1,
    }
