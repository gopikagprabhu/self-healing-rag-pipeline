"""Turn benchmark records into a Markdown report that states its own limits."""

from collections.abc import Mapping, Sequence
from typing import Any

from shrag.benchmark.records import CATEGORIES, QuestionRecord
from shrag.benchmark.summary import Rate, paired_comparison, summarize

BASE, HEAL = "baseline", "self_healing"

ROWS = [
    ("Overall correct", "overall_correct"),
    ("Answerable: correct + cited evidence", "answerable_correct"),
    ("Answerable: evidence reached the LLM", "evidence_in_context"),
    ("Answerable: wrongly said 'not found'", "wrongly_abstained"),
    ("Unanswerable: correctly abstained", "unanswerable_abstained"),
    ("Judge: answers faithful to context", "faithful"),
    ("Judge: answer matches expected", "judged_correct"),
]


def _cell(value: Any) -> str:
    return value.text() if isinstance(value, Rate) else ("n/a" if value is None else str(value))


def render_markdown(
    meta: Mapping[str, Any],
    results: Mapping[str, Mapping[str, Sequence[QuestionRecord]]],
    controls: Mapping[str, Any] | None = None,
) -> str:
    out = ["# Benchmark: baseline RAG vs self-healing RAG", ""]
    out += [f"- {k}: {v}" for k, v in meta.items()]
    out += ["", "Rates show value (k/n) [95% confidence interval]. Intervals this wide mean the "
            "difference between two rates is often NOT distinguishable from chance.", ""]
    for condition, systems in results.items():
        base, heal = systems[BASE], systems[HEAL]
        sb, sh = summarize(base), summarize(heal)
        out += [f"## Condition: {condition}", "", f"| Metric | {BASE} | {HEAL} |", "|---|---|---|"]
        for label, key in ROWS:
            if sb[key].n == 0 and sh[key].n == 0:  # type: ignore[union-attr]
                continue
            out.append(f"| {label} | {_cell(sb[key])} | {_cell(sh[key])} |")
        if sb["context_relevance"] is not None or sh["context_relevance"] is not None:
            out.append(f"| Judge: context relevance (mean) | {_cell(sb['context_relevance'])} | {_cell(sh['context_relevance'])} |")
        out.append(f"| Mean / p95 latency (ms) | {sb['mean_ms']} / {sb['p95_ms']} | {sh['mean_ms']} / {sh['p95_ms']} |")
        out.append(f"| Mean recovery attempts | - | {sh['mean_attempts']} |")
        out.append(f"| Outcomes | {sb['outcomes']} | {sh['outcomes']} |")
        p = paired_comparison(base, heal)
        out += ["", f"Question by question: both right {p.both_right}, both wrong {p.both_wrong}, "
                    f"**healing fixed {p.only_b_right}**, healing broke {p.only_a_right} "
                    f"(sign test p = {p.p_value}).", "",
                "Why answers were wrong:", "", f"| Cause | {BASE} | {HEAL} |", "|---|---|---|"]
        for cat in CATEGORIES[1:]:
            out.append(f"| {cat} | {sb['errors'][cat]} | {sh['errors'][cat]} |")  # type: ignore[index]
        out.append("")
    if controls:
        out += ["## Judge self-check", "", f"{dict(controls)}", "",
                "Accuracy on pairs with a known verdict. Below about 0.9, ignore the judged rows.", ""]
    out += [
        "## How to read this honestly", "",
        "- **Correct** (answerable) = the system answered AND cited a passage containing the labelled "
        "evidence. It does not read the answer text; 'Judge: matches expected' does, noisily.",
        "- **Correct** (unanswerable) = the system said 'not found'.",
        "- Injected conditions break only the dense first stage, on purpose. Gains there show the "
        "recovery ladder works when its tools are healthy; they do not predict gains on your real traffic.",
        "- The baseline is dense-only; self-healing also has keyword search, a reranker and query "
        "expansion. Some gain on `clean` is simply from having those tools.",
        "- Small test sets: trust the intervals, not the point estimates.",
        "- The test split must be run for REPORTING only. Changing thresholds or settings after seeing "
        "it turns it into a second dev set.", "",
    ]
    return "\n".join(out)
