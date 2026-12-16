"""Run a retriever over an evaluation set and summarise the results."""

import json
import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

from shrag.evaluation.dataset import EvalCase
from shrag.evaluation.metrics import (
    chunk_coverage,
    hit_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from shrag.models import RetrievedChunk
from shrag.retrieval.base import Retriever

logger = logging.getLogger(__name__)

DEFAULT_K_VALUES = (1, 3, 5, 10, 20)


@dataclass(frozen=True)
class CaseResult:
    case: EvalCase
    hits: list[RetrievedChunk]
    coverage: list[frozenset[int]]
    retrieval_ms: float

    @property
    def top1_score(self) -> float:
        return self.hits[0].retrieval_score if self.hits else 0.0

    def hit_at(self, k: int) -> bool:
        return hit_at_k(self.coverage, k)


@dataclass(frozen=True)
class RetrievalEvaluation:
    results: list[CaseResult]
    k_values: tuple[int, ...]
    context_size: int  # how many chunks the LLM would actually see

    @property
    def answerable(self) -> list[CaseResult]:
        return [r for r in self.results if r.case.answerable]

    def failures(self) -> list[CaseResult]:
        """Answerable questions where no relevant chunk reached the LLM's context."""
        return [r for r in self.answerable if not r.hit_at(self.context_size)]

    def summary(self) -> dict[str, float | int]:
        """Average metrics over answerable questions (unanswerable ones have no right chunk)."""
        answerable = self.answerable
        if not answerable:
            raise ValueError("no answerable questions to evaluate")
        out: dict[str, float | int] = {
            "n_answerable": len(answerable),
            "n_unanswerable": len(self.results) - len(answerable),
            "mrr": mean(reciprocal_rank(r.coverage) for r in answerable),
        }
        for k in self.k_values:
            out[f"precision@{k}"] = mean(precision_at_k(r.coverage, k) for r in answerable)
            out[f"recall@{k}"] = mean(
                recall_at_k(r.coverage, k, len(r.case.evidence)) for r in answerable
            )
            out[f"hit@{k}"] = mean(float(r.hit_at(k)) for r in answerable)
        out["context_failure_rate"] = len(self.failures()) / len(answerable)
        out["mean_retrieval_ms"] = mean(r.retrieval_ms for r in self.results)
        out["answerable_mean_top1"] = mean(r.top1_score for r in answerable)
        unanswerable = [r for r in self.results if not r.case.answerable]
        if unanswerable:
            out["unanswerable_mean_top1"] = mean(r.top1_score for r in unanswerable)
        return {k: round(v, 4) if isinstance(v, float) else v for k, v in out.items()}


def evaluate_retrieval(
    retriever: Retriever,
    cases: Sequence[EvalCase],
    k_values: Sequence[int] = DEFAULT_K_VALUES,
    context_size: int = 5,
) -> RetrievalEvaluation:
    """Retrieve for every case once (at the largest k) and score the results."""
    ks = tuple(sorted(set(k_values)))
    if not ks or ks[0] <= 0:
        raise ValueError("k_values must be positive numbers")
    if not 0 < context_size <= ks[-1]:
        raise ValueError("context_size must be between 1 and the largest k")

    results: list[CaseResult] = []
    for case in cases:
        start = time.perf_counter()
        hits = retriever.retrieve(case.question, ks[-1])
        elapsed = (time.perf_counter() - start) * 1000
        coverage = [chunk_coverage(h.chunk, case) for h in hits]
        results.append(CaseResult(case, hits, coverage, elapsed))
    logger.info("Evaluated %d questions", len(results))
    return RetrievalEvaluation(results, ks, context_size)


def save_report(evaluation: RetrievalEvaluation, path: Path, meta: dict[str, Any]) -> None:
    """Write summary and per-question detail as JSON, for before/after comparisons."""
    rows = [
        {
            "id": r.case.case_id,
            "question": r.case.question,
            "answerable": r.case.answerable,
            "top1_score": round(r.top1_score, 4),
            "first_relevant_rank": next((i for i, c in enumerate(r.coverage, 1) if c), None),
            "context_hit": r.hit_at(evaluation.context_size) if r.case.answerable else None,
            "retrieved_chunk_ids": [h.chunk.chunk_id for h in r.hits[: evaluation.context_size]],
        }
        for r in evaluation.results
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    report = {"meta": meta, "summary": evaluation.summary(), "cases": rows}
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
