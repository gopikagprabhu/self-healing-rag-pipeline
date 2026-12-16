"""Detect retrieval failures from signals that need NO answer labels (so they work live).

Implemented now:
  EMPTY_RETRIEVAL  nothing came back
  LOW_RELEVANCE    even the best chunk scores below a threshold
  MISSING_CONTEXT  retrieval looked fine, but the LLM found no answer (after generation)
Added in Phase 9, once a reranker gives a second opinion (diagnose_reranked):
  IRRELEVANT_RESULTS  even the reranker's best chunk scores below a threshold
  POOR_RANKING        the reranker's best chunk was NOT among the first-stage top chunks
"""

import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from shrag.generation.answerer import Answer
from shrag.models import Diagnosis, FailureType, RetrievedChunk


@dataclass(frozen=True)
class DetectorThresholds:
    """Cut-offs on cosine similarity. The default is an UNCALIBRATED placeholder:
    run scripts/evaluate.py --calibrate on your dev set to replace it with a measured value."""

    low_top1: float = 0.5
    # Reranker scores have no fixed scale, so there is no sensible default: None until calibrated.
    low_rerank: float | None = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.low_top1 <= 1.0:
            raise ValueError("low_top1 must be between 0 and 1")
        if self.low_rerank is not None and not math.isfinite(self.low_rerank):
            raise ValueError("low_rerank must be a finite number")

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "DetectorThresholds":
        return cls(**json.loads(path.read_text(encoding="utf-8")))


def first_stage_order(hits: Sequence[RetrievedChunk]) -> list[int]:
    """Indexes of `hits` sorted by first-stage score, best first (undoes any reranking)."""
    return sorted(range(len(hits)), key=lambda i: hits[i].retrieval_score, reverse=True)


def compute_signals(hits: Sequence[RetrievedChunk], context_size: int) -> dict[str, float]:
    """Numbers describing how healthy a result list looks. Also useful for the dashboard."""
    scores = [h.retrieval_score for h in hits]
    context = scores[:context_size]
    return {
        "n_results": float(len(hits)),
        "top1_score": scores[0] if scores else 0.0,
        "score_gap": scores[0] - scores[1] if len(scores) > 1 else 0.0,
        "mean_context_score": sum(context) / len(context) if context else 0.0,
    }


class FailureDetector:
    def __init__(self, thresholds: DetectorThresholds | None = None, context_size: int = 5) -> None:
        self.thresholds = thresholds or DetectorThresholds()
        self.context_size = context_size

    def diagnose(self, hits: Sequence[RetrievedChunk]) -> Diagnosis:
        """Judge a retrieval result before any answer is generated."""
        signals = compute_signals(hits, self.context_size)
        if not hits:
            return Diagnosis(FailureType.EMPTY_RETRIEVAL, "the index returned no chunks", signals)
        top1, limit = signals["top1_score"], self.thresholds.low_top1
        if top1 < limit:
            return Diagnosis(
                FailureType.LOW_RELEVANCE,
                f"best match scores {top1:.3f}, below the threshold {limit:.3f}",
                signals,
            )
        return Diagnosis(FailureType.NONE, "retrieval looks healthy", signals)

    def diagnose_reranked(self, hits: Sequence[RetrievedChunk]) -> Diagnosis:
        """Judge reranked candidates (all of them, each carrying both scores)."""
        if not hits:
            return Diagnosis(FailureType.EMPTY_RETRIEVAL, "the index returned no chunks", {})
        limit = self.thresholds.low_rerank
        if limit is None:
            raise ValueError("low_rerank is not calibrated: run scripts/compare_strategies.py --calibrate")
        if any(h.rerank_score is None for h in hits):
            raise ValueError("diagnose_reranked needs hits that have been reranked")

        best = max(range(len(hits)), key=lambda i: hits[i].rerank_score)  # type: ignore[arg-type,return-value]
        best_score = float(hits[best].rerank_score)  # type: ignore[arg-type]
        first_stage_rank = first_stage_order(hits).index(best) + 1  # 1-based
        signals = {
            "best_rerank_score": best_score,
            "best_first_stage_rank": float(first_stage_rank),
            "n_candidates": float(len(hits)),
        }
        if best_score < limit:
            return Diagnosis(
                FailureType.IRRELEVANT_RESULTS,
                f"best reranker score {best_score:.3f} is below {limit:.3f}: none of the "
                "retrieved chunks seems to answer the question",
                signals,
            )
        if first_stage_rank > self.context_size:
            return Diagnosis(
                FailureType.POOR_RANKING,
                f"the best chunk was only #{first_stage_rank} in the first-stage ranking, "
                f"outside the top {self.context_size} the LLM would see",
                signals,
            )
        return Diagnosis(FailureType.NONE, "reranked results look healthy", signals)

    def diagnose_answer(self, retrieval: Diagnosis, answer: Answer) -> Diagnosis:
        """Add what the generated answer reveals. An earlier retrieval failure takes priority."""
        if retrieval.failure is not FailureType.NONE or answer.answerable:
            return retrieval
        return Diagnosis(
            FailureType.MISSING_CONTEXT,
            "retrieval scored well but the LLM found no answer: the answer may be split "
            "across chunks, or may not be in the documents at all",
            retrieval.signals,
        )
