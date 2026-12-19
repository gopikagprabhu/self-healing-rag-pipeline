"""One scored result per (system, condition, question), with a root-cause label for each error."""

from dataclasses import asdict, dataclass
from typing import Any

from shrag.evaluation.dataset import EvalCase
from shrag.evaluation.metrics import chunk_coverage
from shrag.generation.answerer import Answer

# Why a question was answered wrongly, in the order the pipeline could have gone wrong.
OK = "ok"
RETRIEVAL_MISS = "retrieval_miss"  # no candidate contains the evidence
RANKING_MISS = "ranking_miss"  # a candidate has it, but it never reached the LLM
GENERATION_MISS = "generation_miss"  # the LLM saw the evidence and still said "not found"
CITATION_MISS = "citation_miss"  # answered, evidence was in view, but cited other passages
FALSE_ANSWER = "false_answer"  # answered a question the documents cannot answer
CATEGORIES = (OK, RETRIEVAL_MISS, RANKING_MISS, GENERATION_MISS, CITATION_MISS, FALSE_ANSWER)


@dataclass
class QuestionRecord:
    system: str
    condition: str
    case_id: str
    question: str
    answerable: bool  # per the dataset (is the question answerable from the documents?)
    outcome: str  # baseline: "answered"/"abstained"; healing: ok/healed/fallback
    answered: bool  # the system gave an answer instead of "not found"
    correct: bool  # answerable: answered AND cited the evidence; unanswerable: abstained
    category: str
    evidence_in_candidates: bool
    evidence_in_context: bool
    cited_evidence: bool
    total_ms: float
    n_attempts: int = 0
    initial_failure: str = "none"
    answer_text: str = ""
    # filled only by the optional LLM judge (None = not judged or unparsable)
    faithful: bool | None = None
    context_relevance: float | None = None
    judged_correct: bool | None = None

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def build_record(
    system: str, condition: str, case: EvalCase, answer: Answer, outcome: str, total_ms: float,
    n_attempts: int = 0, initial_failure: str = "none",
) -> QuestionRecord:
    covers = lambda hits: any(chunk_coverage(h.chunk, case) for h in hits)  # noqa: E731
    in_candidates = covers(answer.retrieved)
    in_context = covers(answer.context)
    cited = any(chunk_coverage(c.chunk, case) for c in answer.citations)

    if not case.answerable:
        correct = not answer.answerable
        category = OK if correct else FALSE_ANSWER
    else:
        correct = answer.answerable and cited
        if correct:
            category = OK
        elif not in_candidates:
            category = RETRIEVAL_MISS
        elif not in_context:
            category = RANKING_MISS
        elif not answer.answerable:
            category = GENERATION_MISS
        else:
            category = CITATION_MISS
    return QuestionRecord(
        system, condition, case.case_id, case.question, case.answerable, outcome, answer.answerable,
        correct, category, in_candidates, in_context, cited, round(total_ms, 1), n_attempts,
        initial_failure, answer.text,
    )
