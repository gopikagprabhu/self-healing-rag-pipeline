"""Turn recent questions into a health summary, and decide when index-level repair is warranted."""

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class HealthSnapshot:
    n: int
    ok: int
    healed: int
    fallback: int
    heal_rate: float
    fallback_rate: float
    failure_counts: dict[str, int]  # initial failure type -> questions
    mean_total_ms: float
    p95_total_ms: float


@dataclass(frozen=True)
class HealthPolicy:
    """When to call the situation degraded. These are PLACEHOLDERS: set them from what is
    normal for your traffic (questions your documents cannot answer always produce fallbacks)."""

    min_questions: int = 20  # too few questions say nothing
    max_fallback_rate: float = 0.25
    max_heal_rate: float = 0.40


def compute_health(rows: Sequence[dict[str, Any]]) -> HealthSnapshot:
    n = len(rows)
    outcomes = Counter(r["outcome"] for r in rows)
    failures = Counter(r["initial_failure"] for r in rows if r["initial_failure"] != "none")
    times = sorted(float(r["total_ms"] or 0.0) for r in rows)
    p95 = times[min(n - 1, math.ceil(0.95 * n) - 1)] if n else 0.0
    return HealthSnapshot(
        n=n,
        ok=outcomes["ok"],
        healed=outcomes["healed"],
        fallback=outcomes["fallback"],
        heal_rate=round(outcomes["healed"] / n, 4) if n else 0.0,
        fallback_rate=round(outcomes["fallback"] / n, 4) if n else 0.0,
        failure_counts=dict(sorted(failures.items())),
        mean_total_ms=round(sum(times) / n, 1) if n else 0.0,
        p95_total_ms=round(p95, 1),
    )


def degradation_reason(snapshot: HealthSnapshot, policy: HealthPolicy) -> str | None:
    """Why index-level recovery should run, or None if things look normal."""
    if snapshot.n < policy.min_questions:
        return None
    if snapshot.fallback_rate > policy.max_fallback_rate:
        return f"fallback rate {snapshot.fallback_rate:.0%} exceeds {policy.max_fallback_rate:.0%}"
    if snapshot.heal_rate > policy.max_heal_rate:
        return f"{snapshot.heal_rate:.0%} of questions needed healing (limit {policy.max_heal_rate:.0%})"
    return None
