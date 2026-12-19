"""Recovery actions and the policy that maps a diagnosed cause to an ordered list of fixes."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from shrag.models import FailureType
from shrag.retrieval.pipeline import RetrievalStrategy


@dataclass(frozen=True)
class RecoveryAction:
    name: str  # unique; each action is tried at most once per question
    description: str  # shown in the trace so a human can see WHY it was chosen
    strategy: RetrievalStrategy | None = None  # None = keep the chunks, change how many are shown
    context_multiplier: int = 1  # for strategy-less actions: show this many times more chunks


class RecoveryPolicy:
    """Ordered ladders of actions per failure type: cheapest and most likely first."""

    def __init__(self, ladders: Mapping[FailureType, Sequence[RecoveryAction]]) -> None:
        self._ladders = {failure: list(actions) for failure, actions in ladders.items()}

    def next_action(self, failure: FailureType, tried: set[str]) -> RecoveryAction | None:
        """First action for this failure that has not been tried yet, or None."""
        for action in self._ladders.get(failure, []):
            if action.name not in tried:
                return action
        return None


def default_policy(top_k: int) -> RecoveryPolicy:
    """Cheapest-first ladders. The ORDER is a design guess until Phase 13 measures it:
    compare it with the strategy table from scripts/compare_strategies.py."""
    rerank = RecoveryAction(
        "rerank",
        "the answer may be among the candidates but ranked too low: re-score them",
        RetrievalStrategy("dense+rerank", top_k, rerank=True),
    )
    hybrid = RecoveryAction(
        "hybrid_rerank",
        "add keyword search so exact terms (codes, names) can match",
        RetrievalStrategy("hybrid+rerank", top_k, hybrid=True, rerank=True),
    )
    expand = RecoveryAction(
        "expand_hybrid_rerank",
        "also search LLM rewrites of the question to bridge wording differences",
        RetrievalStrategy("hybrid+expand+rerank", top_k, hybrid=True, expand_queries=True, rerank=True),
    )
    wider = RecoveryAction(
        "wider_context",
        "the LLM found no answer in the chunks it saw: show it twice as many",
        context_multiplier=2,
    )
    return RecoveryPolicy({
        FailureType.LOW_RELEVANCE: [rerank, hybrid, expand],
        FailureType.POOR_RANKING: [rerank, hybrid, expand],
        # Reranking the SAME candidates cannot help when none of them is relevant.
        FailureType.IRRELEVANT_RESULTS: [hybrid, expand],
        FailureType.MISSING_CONTEXT: [wider, expand],
    })
