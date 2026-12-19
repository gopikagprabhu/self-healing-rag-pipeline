"""Rates with honest uncertainty, and a paired comparison of two systems."""

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from shrag.benchmark.records import CATEGORIES, QuestionRecord


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval for a rate. Wide when n is small - which is the point."""
    if n == 0:
        return 0.0, 1.0
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


@dataclass(frozen=True)
class Rate:
    k: int
    n: int

    @property
    def value(self) -> float | None:
        return self.k / self.n if self.n else None

    def text(self) -> str:
        if not self.n:
            return "n/a"
        lo, hi = wilson_interval(self.k, self.n)
        return f"{self.k / self.n:.2f} ({self.k}/{self.n}) [{lo:.2f}-{hi:.2f}]"


def _rate(flags: Sequence[bool]) -> Rate:
    return Rate(sum(flags), len(flags))


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(q * len(ordered)) - 1)]


def summarize(records: Sequence[QuestionRecord]) -> dict[str, object]:
    ans = [r for r in records if r.answerable]
    unans = [r for r in records if not r.answerable]
    judged_f = [r.faithful for r in records if r.faithful is not None]
    judged_c = [r.judged_correct for r in ans if r.judged_correct is not None]
    relevance = [r.context_relevance for r in records if r.context_relevance is not None]
    times = [r.total_ms for r in records]
    return {
        "overall_correct": _rate([r.correct for r in records]),
        "answerable_correct": _rate([r.correct for r in ans]),
        "evidence_in_context": _rate([r.evidence_in_context for r in ans]),
        "wrongly_abstained": _rate([not r.answered for r in ans]),
        "unanswerable_abstained": _rate([not r.answered for r in unans]),
        "faithful": _rate(judged_f),
        "judged_correct": _rate(judged_c),
        "context_relevance": round(sum(relevance) / len(relevance), 3) if relevance else None,
        "mean_ms": round(sum(times) / len(times), 1) if times else 0.0,
        "p95_ms": round(percentile(times, 0.95), 1),
        "mean_attempts": round(sum(r.n_attempts for r in records) / len(records), 2) if records else 0.0,
        "outcomes": dict(Counter(r.outcome for r in records)),
        "errors": {c: sum(r.category == c for r in records) for c in CATEGORIES},
    }


@dataclass(frozen=True)
class Paired:
    both_right: int
    both_wrong: int
    only_b_right: int  # the second system (self-healing) fixed it
    only_a_right: int  # the second system broke it
    p_value: float  # exact two-sided sign test on the disagreements


def sign_test_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def paired_comparison(a: Sequence[QuestionRecord], b: Sequence[QuestionRecord]) -> Paired:
    """Compare two systems question by question. Only the disagreements say who is better."""
    by_id = {r.case_id: r for r in a}
    both_right = both_wrong = only_b = only_a = 0
    for rb in b:
        ra = by_id.get(rb.case_id)
        if ra is None:
            continue
        if ra.correct and rb.correct:
            both_right += 1
        elif not ra.correct and not rb.correct:
            both_wrong += 1
        elif rb.correct:
            only_b += 1
        else:
            only_a += 1
    return Paired(both_right, both_wrong, only_b, only_a, round(sign_test_p(only_b, only_a), 4))
