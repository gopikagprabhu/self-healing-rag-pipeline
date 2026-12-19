"""Optional LLM-as-judge: faithfulness, context relevance, answer correctness.

CAUTION: a small local model judging answers (often its own) is noisy and biased. Every judge
call must be answerable with YES or NO, anything else counts as "unjudged", and `judge_controls`
tests the judge on cases whose right verdict we know. Read judged numbers as rough signals only.
"""

import re
from collections.abc import Sequence
from typing import Any

from shrag.benchmark.records import QuestionRecord
from shrag.evaluation.dataset import EvalCase
from shrag.generation.answerer import Answer
from shrag.generation.llm import LLM

SYSTEM = "You are a strict evaluator. Reply with exactly one word: YES or NO."
_VERDICT = re.compile(r"^\W*(yes|no)\b", re.IGNORECASE)


def parse_verdict(reply: str) -> bool | None:
    match = _VERDICT.match(reply.strip())
    return None if match is None else match.group(1).lower() == "yes"


class LLMJudge:
    def __init__(self, llm: LLM) -> None:
        self.llm = llm
        self.calls = 0
        self.unparsed = 0

    def _ask(self, prompt: str) -> bool | None:
        self.calls += 1
        verdict = parse_verdict(self.llm.generate(SYSTEM, prompt))
        if verdict is None:
            self.unparsed += 1
        return verdict

    def faithful(self, answer: str, context: Sequence[str]) -> bool | None:
        passages = "\n\n".join(f"[{i}] {t}" for i, t in enumerate(context, 1))
        return self._ask(
            f"PASSAGES:\n{passages}\n\nANSWER:\n{answer}\n\n"
            "Is every factual statement in the ANSWER supported by the PASSAGES? YES or NO."
        )

    def relevant(self, question: str, passage: str) -> bool | None:
        return self._ask(
            f"QUESTION:\n{question}\n\nPASSAGE:\n{passage}\n\n"
            "Does the PASSAGE contain information that helps answer the QUESTION? YES or NO."
        )

    def matches(self, answer: str, expected: str) -> bool | None:
        return self._ask(
            f"EXPECTED ANSWER:\n{expected}\n\nGIVEN ANSWER:\n{answer}\n\n"
            "Does the GIVEN ANSWER state the same facts as the EXPECTED ANSWER? YES or NO."
        )


def judge_record(judge: LLMJudge, case: EvalCase, answer: Answer, record: QuestionRecord) -> None:
    """Fill the judged fields. Abstentions have nothing to judge, so they stay None."""
    if not answer.context:
        return
    texts = [h.chunk.text for h in answer.context]
    relevance = [judge.relevant(case.question, t) for t in texts]
    scored = [r for r in relevance if r is not None]
    record.context_relevance = round(sum(scored) / len(scored), 3) if scored else None
    if answer.answerable:
        record.faithful = judge.faithful(answer.text, texts)
        if case.answerable:
            record.judged_correct = judge.matches(answer.text, case.expected_answer)


def judge_controls(judge: LLMJudge, cases: Sequence[EvalCase], limit: int = 8) -> dict[str, Any]:
    """Try the judge on pairs with a known verdict: the right passage/answer vs another question's.

    Returns accuracy per task. Below ~0.9 the judged columns should not be trusted.
    """
    pool = [c for c in cases if c.answerable and c.evidence and c.expected_answer][:limit]
    if len(pool) < 2:
        return {"n": 0, "note": "need at least 2 answerable cases with evidence and expected answers"}
    results: dict[str, list[bool | None]] = {"relevance": [], "correctness": []}
    for i, case in enumerate(pool):
        other = pool[(i + 1) % len(pool)]
        results["relevance"] += [judge.relevant(case.question, case.evidence[0]) is True,
                                 judge.relevant(case.question, other.evidence[0]) is False]
        results["correctness"] += [judge.matches(case.expected_answer, case.expected_answer) is True,
                                   judge.matches(other.expected_answer, case.expected_answer) is False]
    out: dict[str, Any] = {"n": len(pool), "unparsed_replies": judge.unparsed}
    for task, flags in results.items():
        out[task] = round(sum(bool(f) for f in flags) / len(flags), 3)
    return out
