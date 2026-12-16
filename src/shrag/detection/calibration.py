
"""Pick detector thresholds from labelled data, and measure how good the detector is."""

import math
from dataclasses import asdict, dataclass

from shrag.detection.detector import FailureDetector
from shrag.evaluation.evaluator import CaseResult, RetrievalEvaluation
from shrag.models import FailureType


def needs_flag(result: CaseResult, context_size: int) -> bool:
    """Ground truth: should the detector raise an alarm for this question?

    Yes if the answer is not in the documents, or if it is but no relevant chunk
    reached the LLM's context.
    """
    return (not result.case.answerable) or (not result.hit_at(context_size))


def calibrate_low_top1(evaluation: RetrievalEvaluation) -> float:
    """Choose the top-1 score cut-off with the best F1 for spotting problem questions.

    A question is flagged when its top score is BELOW the cut-off.
    Ties go to the lower cut-off (fewer false alarms).
    """
    points = sorted(
        (r.top1_score, needs_flag(r, evaluation.context_size))
        for r in evaluation.results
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

    return round(max(candidates, key=lambda c: (f1(c), -c)), 4)


def _rerank_details(result: CaseResult) -> tuple[float, int] | None:
    """Return the best reranker score and its original retrieval rank."""

    hits = result.hits

    if not hits:
        return None

    if any(hit.rerank_score is None for hit in hits):
        raise ValueError(
            "Reranker calibration requires rerank_score on every retrieved chunk."
        )

    best_index = max(
        range(len(hits)),
        key=lambda index: hits[index].rerank_score,
    )

    best_score = float(hits[best_index].rerank_score)

    if not math.isfinite(best_score):
        raise ValueError("Reranker scores must be finite.")

    original_rank = sorted(
        range(len(hits)),
        key=lambda index: hits[index].retrieval_score,
        reverse=True,
    ).index(best_index) + 1

    return best_score, original_rank


def calibrate_low_rerank(evaluation: RetrievalEvaluation) -> float:
    """Choose the reranker score threshold that maximises failure-detection F1."""

    points = []

    for result in evaluation.results:
        details = _rerank_details(result)
        actual_failure = needs_flag(result, evaluation.context_size)

        if details is None:
            points.append((None, True, actual_failure))
        else:
            best_score, original_rank = details
            ranking_failure = original_rank > evaluation.context_size

            points.append(
                (best_score, ranking_failure, actual_failure)
            )

    if not points:
        raise ValueError("Cannot calibrate on an empty evaluation dataset.")

    if len({actual for _, _, actual in points}) < 2:
        raise ValueError(
            "Calibration needs both healthy and failing questions."
        )

    scores = sorted({
        score
        for score, _, _ in points
        if score is not None
    })

    if not scores:
        raise ValueError("No reranker scores available for calibration.")

    candidates = [
        math.nextafter(scores[0], -math.inf),
        *[
            (a + b) / 2
            for a, b in zip(scores, scores[1:])
        ],
        math.nextafter(scores[-1], math.inf),
    ]

    def f1(cut: float) -> float:
        tp = fp = fn = 0

        for score, ranking_failure, actual in points:
            predicted = (
                ranking_failure
                or score is None
                or score < cut
            )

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
    """Compare the first-stage detector's alarms with the ground truth."""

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
    """Evaluate reranker-based failure detection against labelled data."""

    if not evaluation.results:
        raise ValueError("Cannot evaluate a detector on an empty dataset.")

    confusion = {
        "problem->flagged": 0,
        "problem->not_flagged": 0,
        "healthy->flagged": 0,
        "healthy->not_flagged": 0,
    }

    correct = 0

    for result in evaluation.results:
        diagnosis = detector.diagnose_reranked(result.hits)

        predicted = diagnosis.failure is not FailureType.NONE
        actual = needs_flag(result, evaluation.context_size)

        if actual and predicted:
            confusion["problem->flagged"] += 1
        elif actual and not predicted:
            confusion["problem->not_flagged"] += 1
        elif not actual and predicted:
            confusion["healthy->flagged"] += 1
        else:
            confusion["healthy->not_flagged"] += 1

        correct += predicted == actual

    total = len(evaluation.results)

    return RerankDetectorReport(
        accuracy=round(correct / total, 4),
        n=total,
        confusion=confusion,
    )
