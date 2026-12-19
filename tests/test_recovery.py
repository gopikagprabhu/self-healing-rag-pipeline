import json
from pathlib import Path

import pytest

from shrag.detection.detector import DetectorThresholds, FailureDetector
from shrag.generation.answerer import AnswerGenerator
from shrag.generation.prompts import NOT_FOUND
from shrag.models import Chunk, FailureType, RetrievedChunk
from shrag.monitoring.trace_log import JsonlTraceLog
from shrag.recovery.actions import RecoveryPolicy, default_policy
from shrag.recovery.controller import HealingConfig, SelfHealingRAG
from shrag.retrieval.pipeline import RetrievalStrategy, SearchPipeline

CTX, TOP_K = 2, 6


def hit(chunk_id: str, score: float) -> RetrievedChunk:
    return RetrievedChunk(Chunk(chunk_id, "d", "a.txt", f"text of {chunk_id}", 0), score)


def dense_list(top: float) -> list[RetrievedChunk]:
    """c0..c5 with falling first-stage scores starting at `top`."""
    return [hit(f"c{i}", round(top - 0.05 * i, 3)) for i in range(6)]


class Stub:
    def __init__(self, hits: list[RetrievedChunk], error: Exception | None = None) -> None:
        self.hits, self.error = hits, error

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        if self.error:
            raise self.error
        return self.hits[:k] if query == "q" else []  # rewrites ("q alt") find nothing new


class ScoreReranker:
    """Scores chunks from a fixed table (default -5 = clearly irrelevant)."""

    model_name = "stub"

    def __init__(self, scores: dict[str, float]) -> None:
        self.scores, self.calls = scores, 0

    def rerank(self, query, hits):
        self.calls += 1
        scored = [RetrievedChunk(h.chunk, h.retrieval_score, self.scores.get(h.chunk.chunk_id, -5.0)) for h in hits]
        return sorted(scored, key=lambda h: h.rerank_score, reverse=True)


class StubExpander:
    def expand(self, query: str) -> list[str]:
        return [query, query + " alt"]


class ScriptedLLM:
    model_name = "scripted"

    def __init__(self, replies: list[str]) -> None:
        self.replies, self.prompts = replies, []

    def generate(self, system: str, user: str) -> str:
        self.prompts.append(user)
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]


def build(dense, scores=None, keyword=None, keyword_error=None, replies=("Answer [1].",),
          always_probe=False, min_gain=0.0, max_attempts=2, low_rerank=0.0):
    reranker = ScoreReranker(scores or {})
    pipeline = SearchPipeline(Stub(dense), Stub(keyword or [], keyword_error), reranker, StubExpander())
    llm = ScriptedLLM(list(replies))
    detector = FailureDetector(DetectorThresholds(low_top1=0.5, low_rerank=low_rerank), CTX)
    config = HealingConfig(RetrievalStrategy("dense", TOP_K), CTX, max_attempts, min_gain, always_probe)
    return SelfHealingRAG(pipeline, AnswerGenerator(llm), detector, config), reranker, llm


def test_healthy_retrieval_takes_the_cheap_path() -> None:
    rag, reranker, llm = build(dense_list(0.9))
    healed = rag.ask("q")
    assert healed.outcome == "ok" and healed.initial_failure is FailureType.NONE
    assert reranker.calls == 0 and len(llm.prompts) == 1 and healed.attempts == []


def test_poor_ranking_is_healed_by_reranking() -> None:
    rag, reranker, llm = build(dense_list(0.4), scores={"c4": 3.0})
    healed = rag.ask("q")
    assert healed.initial_failure is FailureType.POOR_RANKING
    assert [(a.action, a.accepted) for a in healed.attempts] == [("rerank", True)]
    assert healed.attempts[0].quality_before == -5.0 and healed.attempts[0].quality_after == 3.0
    assert healed.outcome == "healed" and "text of c4" in llm.prompts[0]
    assert healed.answer.citations[0].chunk.chunk_id == "c4"


def test_irrelevant_results_skip_plain_reranking_and_use_keyword_search() -> None:
    rag, _, _ = build(dense_list(0.4), scores={"k1": 2.0}, keyword=[hit("k1", 9.0)])
    healed = rag.ask("q")
    assert healed.initial_failure is FailureType.IRRELEVANT_RESULTS
    assert [a.action for a in healed.attempts] == ["hybrid_rerank"] and healed.attempts[0].accepted
    assert healed.outcome == "healed" and healed.answer.context[0].chunk.chunk_id == "k1"


def test_unrecoverable_question_falls_back_without_calling_the_llm() -> None:
    rag, _, llm = build(dense_list(0.4))
    healed = rag.ask("q")
    assert healed.outcome == "fallback" and healed.answer.text == NOT_FOUND
    assert [a.action for a in healed.attempts] == ["hybrid_rerank", "expand_hybrid_rerank"]
    assert not any(a.accepted for a in healed.attempts)  # rolled back every time
    assert llm.prompts == [] and [h.chunk.chunk_id for h in healed.fallback_sources] == ["c0", "c1"]
    assert healed.final_failure is FailureType.IRRELEVANT_RESULTS


def test_empty_index_falls_back_immediately() -> None:
    rag, reranker, llm = build([])
    healed = rag.ask("q")
    assert healed.outcome == "fallback" and healed.attempts == [] and reranker.calls == 0
    assert healed.initial_failure is FailureType.EMPTY_RETRIEVAL
    assert "no_recovery" in [e["event"] for e in healed.events] and llm.prompts == []


def test_dense_false_alarm_is_overruled_by_the_reranker() -> None:
    rag, _, llm = build(dense_list(0.4), scores={"c0": 2.0})
    healed = rag.ask("q")
    assert healed.outcome == "ok" and healed.attempts == [] and len(llm.prompts) == 1
    assert healed.initial_failure is FailureType.NONE


def test_a_fix_must_beat_min_gain_or_it_is_rolled_back() -> None:
    rag, _, _ = build(dense_list(0.4), scores={"c4": 3.0}, min_gain=100.0)
    healed = rag.ask("q")
    assert [a.accepted for a in healed.attempts] == [False, False] and healed.outcome == "fallback"
    assert "no measurable improvement" in healed.attempts[0].reason


def test_missing_context_is_healed_by_showing_more_chunks() -> None:
    rag, _, llm = build(dense_list(0.9), replies=[NOT_FOUND, "Found it [3]."])
    healed = rag.ask("q")
    assert healed.initial_failure is FailureType.MISSING_CONTEXT and healed.outcome == "healed"
    assert [(a.action, a.accepted) for a in healed.attempts] == [("wider_context", True)]
    assert "[4]" in llm.prompts[1] and "[3]" not in llm.prompts[0]
    assert healed.answer.citations[0].chunk.chunk_id == "c2"


def test_missing_context_that_cannot_be_fixed_keeps_the_honest_answer() -> None:
    rag, _, llm = build(dense_list(0.9), scores={"c0": 1.0}, replies=[NOT_FOUND])
    healed = rag.ask("q")
    assert healed.outcome == "fallback" and not healed.answer.answerable
    assert [a.action for a in healed.attempts] == ["wider_context", "expand_hybrid_rerank"]
    assert len(llm.prompts) == 3 and healed.final_failure is FailureType.MISSING_CONTEXT


def test_ungrounded_answers_are_not_accepted() -> None:
    # The retry "answers" but cites a source number that does not exist.
    rag, _, _ = build(dense_list(0.9), replies=[NOT_FOUND, "Sure [9]."], max_attempts=1)
    healed = rag.ask("q")
    assert healed.attempts[0].accepted is False and healed.outcome == "fallback"


def test_a_failing_action_never_breaks_the_query() -> None:
    rag, _, _ = build(dense_list(0.4), keyword_error=RuntimeError("boom"))
    healed = rag.ask("q")
    assert healed.outcome == "fallback"
    assert [a.error for a in healed.attempts] == ["boom", "boom"]


def test_always_probe_catches_poor_ranking_behind_a_healthy_looking_top_score() -> None:
    scores = {"c4": 3.0}
    off, reranker_off, _ = build(dense_list(0.9), scores=scores, always_probe=False)
    assert off.ask("q").outcome == "ok" and reranker_off.calls == 0
    on, _, _ = build(dense_list(0.9), scores=scores, always_probe=True)
    healed = on.ask("q")
    assert healed.outcome == "healed" and healed.initial_failure is FailureType.POOR_RANKING


def test_zero_attempts_means_detect_and_fall_back_only() -> None:
    rag, _, _ = build(dense_list(0.4), scores={"c4": 3.0}, max_attempts=0)
    healed = rag.ask("q")
    assert healed.outcome == "fallback" and healed.attempts == []


def test_blank_question_and_construction_guards() -> None:
    rag, _, _ = build(dense_list(0.9))
    with pytest.raises(ValueError):
        rag.ask("  ")
    pipeline, generator = rag.pipeline, rag.generator
    config = HealingConfig(RetrievalStrategy("dense", TOP_K), CTX)
    with pytest.raises(ValueError, match="not calibrated"):
        SelfHealingRAG(pipeline, generator, FailureDetector(DetectorThresholds(), CTX), config)
    with pytest.raises(ValueError, match="reranker"):
        SelfHealingRAG(SearchPipeline(Stub([])), generator, rag.detector, config)
    with pytest.raises(ValueError, match="must match"):
        SelfHealingRAG(pipeline, generator, FailureDetector(DetectorThresholds(low_rerank=0.0), 3), config)
    with pytest.raises(ValueError):
        HealingConfig(RetrievalStrategy("dense", 3), context_size=5)


def test_policy_skips_tried_actions_and_unknown_causes() -> None:
    policy = default_policy(20)
    first = policy.next_action(FailureType.POOR_RANKING, set())
    assert first is not None and first.name == "rerank"
    second = policy.next_action(FailureType.POOR_RANKING, {"rerank"})
    assert second is not None and second.name == "hybrid_rerank"
    irrelevant = policy.next_action(FailureType.IRRELEVANT_RESULTS, set())
    assert irrelevant is not None and irrelevant.name == "hybrid_rerank"
    assert policy.next_action(FailureType.POOR_RANKING, {"rerank", "hybrid_rerank", "expand_hybrid_rerank"}) is None
    assert policy.next_action(FailureType.NONE, set()) is None
    assert RecoveryPolicy({}).next_action(FailureType.LOW_RELEVANCE, set()) is None


def test_every_question_leaves_a_json_safe_trace(tmp_path: Path) -> None:
    rag, _, _ = build(dense_list(0.4), scores={"c4": 3.0})
    healed = rag.ask("q")
    names = [e["event"] for e in healed.events]
    assert names == ["search", "probe", "diagnosis", "action_selected", "search", "decision", "generate"]
    record = healed.to_record()
    assert json.loads(json.dumps(record))["outcome"] == "healed"

    log = JsonlTraceLog(tmp_path / "logs" / "traces.jsonl")
    assert log.read_all() == []
    log.write(healed)
    log.write(rag.ask("q"))
    with log.path.open("a", encoding="utf-8") as handle:
        handle.write("{damaged\n")
    rows = log.read_all()
    assert len(rows) == 2 and rows[0]["ts"] and rows[0]["attempts"][0]["action"] == "rerank"
