"""Run one system over a list of questions and score every answer."""

from collections.abc import Callable, Sequence

from shrag.benchmark.judge import LLMJudge, judge_record
from shrag.benchmark.records import QuestionRecord, build_record
from shrag.evaluation.dataset import EvalCase
from shrag.generation.answerer import Answer, BaselineRAG
from shrag.recovery.controller import SelfHealingRAG

# answer, outcome label, total ms, number of recovery attempts, first failure detected
Reply = tuple[Answer, str, float, int, str]
AskFn = Callable[[str], Reply]


def baseline_ask(rag: BaselineRAG) -> AskFn:
    def ask(question: str) -> Reply:
        answer = rag.ask(question)
        return (answer, "answered" if answer.answerable else "abstained",
                answer.retrieval_ms + answer.generation_ms, 0, "none")
    return ask


def healing_ask(rag: SelfHealingRAG) -> AskFn:
    def ask(question: str) -> Reply:
        healed = rag.ask(question)
        return (healed.answer, healed.outcome, healed.total_ms, len(healed.attempts),
                healed.initial_failure.value)
    return ask


def run_system(
    system: str,
    condition: str,
    ask: AskFn,
    cases: Sequence[EvalCase],
    judge: LLMJudge | None = None,
    on_record: Callable[[QuestionRecord], None] | None = None,
) -> list[QuestionRecord]:
    """Errors from the system (e.g. Ollama down) are NOT swallowed: a silent failure would
    be scored as a wrong answer and make a system look worse than it is."""
    records: list[QuestionRecord] = []
    for case in cases:
        answer, outcome, ms, attempts, failure = ask(case.question)
        record = build_record(system, condition, case, answer, outcome, ms, attempts, failure)
        if judge is not None:
            judge_record(judge, case, answer, record)
        records.append(record)
        if on_record:
            on_record(record)
    return records
