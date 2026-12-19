
"""Pick detector thresholds from labelled data, and measure how good the detector is."""

from dataclasses import asdict, dataclass

from shrag.detection.detector import (
    FailureDetector,
    first_stage_order,
)
from shrag.evaluation.evaluator import CaseResult, RetrievalEvaluation
from shrag.models import FailureType


def needs_flag(result: CaseResult, context_size: int) -> bool:
    """Ground truth for the first-stage detector."""
    return (
        not result.case.answerable
        or not result.hit_at(context_size)
    )


def calibrate_low_top1(evaluation: RetrievalEvaluation) -> float:
    """Choose the top-1 score cut-off with the best F1."""

    points = sorted(
        (
            result.top1_score,
            needs_flag(result, evaluation.context_size),
        )
        for result in evaluation.results
    )

    if len({flag for _, flag in points}) < 2:
        raise ValueError(
            "calibration needs both healthy and failing questions in the dataset"
        )

    scores = sorted({score for score, _ in points})

    candidates = [
        (a + b) / 2
        for a, b in zip(scores, scores[1:])
    ]

    if not candidates:
        raise ValueError("all questions have the same top score; cannot calibrate")

    def f1(cut: float) -> float:
        tp = sum(1 for score, flag in points if score < cut and flag)
        fp = sum(1 for score, flag in points if score < cut and not flag)
        fn = sum(1 for score, flag in points if score >= cut and flag)

        return 2 * tp / (2 * tp + fp + fn) if tp else 0.0

    return round(max(candidates, key=lambda cut: (f1(cut), -cut)), 4)


def rerank_truth(
    result: CaseResult,
    context_size: int,
) -> FailureType:
    """Determine the expected reranker failure type from labelled evidence."""

    if not result.case.answerable:
        return FailureType.IRRELEVANT_RESULTS

    relevant_indices = [
        index
        for index, coverage in enumerate(result.coverage)
        if coverage
    ]

    if not relevant_indices:
        return FailureType.IRRELEVANT_RESULTS

    original_order = first_stage_order(result.hits)

    original_ranks = {
        index: rank + 1
        for rank, index in enumerate(original_order)
    }

    # At least one relevant chunk was already inside the first-stage context.
    if any(
        original_ranks[index] <= context_size
        for index in relevant_indices
    ):
        return FailureType.NONE

    return FailureType.POOR_RANKING


def _rerank_details(result: CaseResult) -> float | None:
    """Return the highest reranker score for a question."""

    if not result.hits:
        return None

    if any(hit.rerank_score is None for hit in result.hits):
        raise ValueError(
            "Reranking enabled is required for reranker calibration."
        )

    return max(float(hit.rerank_score) for hit in result.hits)


def calibrate_low_rerank(evaluation: RetrievalEvaluation) -> float:
    """Choose the reranker score threshold that maximises failure-detection F1."""

    points = []

    for result in evaluation.results:
        score = _rerank_details(result)
        truth = rerank_truth(result, evaluation.context_size)

        points.append(
            (score, truth is not FailureType.NONE)
        )

    if not points:
        raise ValueError("Cannot calibrate on an empty evaluation dataset.")

    if len({actual for _, actual in points}) < 2:
        raise ValueError(
            "Calibration needs both healthy and failing questions."
        )

    scores = sorted({
        score
        for score, _ in points
        if score is not None
    })

    if not scores:
        raise ValueError("No reranker scores available for calibration.")

    candidates = [
        (a + b) / 2
        for a, b in zip(scores, scores[1:])
    ]

    if not candidates:
        raise ValueError("Cannot calibrate with identical reranker scores.")

    def f1(cut: float) -> float:
        tp = fp = fn = 0

        for score, actual in points:
            predicted = score is None or score < cut

            tp += predicted and actual
            fp += predicted and not actual
            fn += not predicted and actual

        return (
            2 * tp / (2 * tp + fp + fn)
            if tp
            else 0.0
        )

    best_threshold = max(
        candidates,
        key=lambda cut: (f1(cut), -cut),
    )

    return round(best_threshold, 4)


@dataclass(frozen=True)
class DetectorReport:
    true_positives: int
    false_positives: int
    false_negatives: int
    true_negatives: int
    precision: float
    recall: float
    f1: float

    def as_dict(self) -> dict[str, float | int]:
        return asdict(self)


def evaluate_detector(
    evaluation: RetrievalEvaluation,
    detector: FailureDetector,
) -> DetectorReport:
    """Compare first-stage detector alarms with the ground truth."""

    tp = fp = fn = tn = 0

    for result in evaluation.results:
        flagged = (
            detector.diagnose(result.hits).failure
            is not FailureType.NONE
        )

        problem = needs_flag(result, evaluation.context_size)

        tp += flagged and problem
        fp += flagged and not problem
        fn += not flagged and problem
        tn += not flagged and not problem

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    return DetectorReport(
        tp,
        fp,
        fn,
        tn,
        round(precision, 4),
        round(recall, 4),
        round(f1, 4),
    )


@dataclass(frozen=True)
class RerankDetectorReport:
    """Performance report for the reranker-based detector."""

    accuracy: float
    n: int
    confusion: dict[str, int]

    def as_dict(self) -> dict:
        return asdict(self)


def evaluate_rerank_detector(
    evaluation: RetrievalEvaluation,
    detector: FailureDetector,
) -> RerankDetectorReport:
    """Evaluate reranker failure detection against labelled data."""

    if not evaluation.results:
        raise ValueError("Cannot evaluate an empty dataset.")

    confusion: dict[str, int] = {}
    correct = 0

    for result in evaluation.results:
        expected = rerank_truth(result, evaluation.context_size)
        predicted = detector.diagnose_reranked(result.hits).failure

        key = f"{expected.value}->{predicted.value}"
        confusion[key] = confusion.get(key, 0) + 1

        correct += expected is predicted

    total = len(evaluation.results)

    return RerankDetectorReport(
        accuracy=round(correct / total, 4),
        n=total,
        confusion=confusion,
    )
