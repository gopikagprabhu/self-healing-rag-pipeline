from pathlib import Path

import pytest

from shrag.detection.calibration import calibrate_low_top1, evaluate_detector, needs_flag
from shrag.detection.detector import (
    DetectorThresholds,
    FailureDetector,
    compute_signals,
)
from shrag.evaluation.dataset import EvalCase
from shrag.evaluation.evaluator import CaseResult, RetrievalEvaluation
from shrag.generation.answerer import Answer
from shrag.models import Chunk, FailureType, RetrievedChunk


def hits(*scores: float) -> list[RetrievedChunk]:
    return [RetrievedChunk(Chunk(f"c{i}", "d", "a.txt", "t", i), s) for i, s in enumerate(scores)]


def test_signals() -> None:
    s = compute_signals(hits(0.9, 0.6, 0.3), context_size=2)
    assert s["n_results"] == 3 and s["top1_score"] == 0.9
    assert s["score_gap"] == pytest.approx(0.3) and s["mean_context_score"] == pytest.approx(0.75)
    assert compute_signals([], 5)["top1_score"] == 0.0


def test_empty_retrieval() -> None:
    assert FailureDetector().diagnose([]).failure is FailureType.EMPTY_RETRIEVAL


def test_low_relevance_and_boundary() -> None:
    detector = FailureDetector(DetectorThresholds(0.5))
    assert detector.diagnose(hits(0.49, 0.3)).failure is FailureType.LOW_RELEVANCE
    assert detector.diagnose(hits(0.50, 0.3)).failure is FailureType.NONE  # equal is healthy
    assert "0.490" in detector.diagnose(hits(0.49)).reason


def make_answer(answerable: bool) -> Answer:
    return Answer("q", "text", answerable, [], [], [])


def test_missing_context_only_when_retrieval_looked_fine() -> None:
    detector = FailureDetector(DetectorThresholds(0.5))
    healthy = detector.diagnose(hits(0.8))
    assert detector.diagnose_answer(healthy, make_answer(True)).failure is FailureType.NONE
    assert detector.diagnose_answer(healthy, make_answer(False)).failure is FailureType.MISSING_CONTEXT
    low = detector.diagnose(hits(0.2))
    assert detector.diagnose_answer(low, make_answer(False)).failure is FailureType.LOW_RELEVANCE


def test_thresholds_validation_and_persistence(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        DetectorThresholds(1.5)
    path = tmp_path / "eval" / "thresholds.json"
    DetectorThresholds(0.61).save(path)
    assert DetectorThresholds.load(path) == DetectorThresholds(0.61)
    with pytest.raises(FileNotFoundError):
        DetectorThresholds.load(tmp_path / "missing.json")


def result(case_id: str, top1: float, answerable: bool = True, relevant: bool = True) -> CaseResult:
    case = EvalCase(case_id, "q?", answerable, "a" if answerable else "",
                    "a.txt" if answerable else None, ("x",) if answerable else ())
    coverage = [frozenset({0}) if relevant and answerable else frozenset()]
    return CaseResult(case, hits(top1), coverage, 1.0)


def make_evaluation(*results: CaseResult) -> RetrievalEvaluation:
    return RetrievalEvaluation(list(results), (1,), 1)


def test_needs_flag_ground_truth() -> None:
    assert not needs_flag(result("a", 0.8), 1)
    assert needs_flag(result("b", 0.4, relevant=False), 1)  # answerable but missed
    assert needs_flag(result("c", 0.7, answerable=False), 1)  # not in the documents


def test_calibration_picks_midpoint_between_groups() -> None:
    evaluation = make_evaluation(
        result("g1", 0.80), result("g2", 0.75), result("g3", 0.70),
        result("b1", 0.50, relevant=False), result("b2", 0.40, relevant=False),
        result("u1", 0.35, answerable=False),
    )
    assert calibrate_low_top1(evaluation) == pytest.approx(0.6)


def test_calibration_needs_both_groups() -> None:
    with pytest.raises(ValueError, match="both healthy and failing"):
        calibrate_low_top1(make_evaluation(result("g1", 0.8), result("g2", 0.7)))


def test_detector_report_counts() -> None:
    evaluation = make_evaluation(
        result("g1", 0.80),  # healthy, not flagged     -> TN
        result("g2", 0.45),  # healthy, flagged         -> FP
        result("b1", 0.40, relevant=False),  # problem, flagged -> TP
        result("b2", 0.70, relevant=False),  # problem, missed  -> FN
    )
    report = evaluate_detector(evaluation, FailureDetector(DetectorThresholds(0.5), 1))
    assert (report.true_positives, report.false_positives) == (1, 1)
    assert (report.false_negatives, report.true_negatives) == (1, 1)
    assert report.precision == report.recall == report.f1 == 0.5
