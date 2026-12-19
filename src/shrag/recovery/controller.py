"""The self-healing controller: detect -> diagnose -> act -> re-measure -> accept or roll back.

Per question:
  1. Search with the base strategy (cheap) and check retrieval health.
  2. If unhealthy, find the likely cause with a reranker "probe" of the same candidates.
  3. Pick the next untried action for that cause, run it, re-measure on the SAME scale
     (best reranker score among the chunks the LLM would see).
  4. Keep the result only if it improved by more than `min_gain`; otherwise keep the old one.
  5. Generate. If the LLM still finds no answer although retrieval looks healthy
     (MISSING_CONTEXT), try the answer-level actions, and keep one only if the new answer is
     grounded (answerable, with valid citations).
  6. If the attempt budget runs out, fall back honestly instead of guessing.
Index-level recovery (re-chunking, re-indexing) is not here: it needs the evaluation set and
version rollback, so it arrives in Phase 11.
"""

import logging
import time
from dataclasses import asdict, dataclass
from typing import Any

from shrag.detection.detector import FailureDetector
from shrag.generation.answerer import Answer, AnswerGenerator
from shrag.generation.prompts import NOT_FOUND
from shrag.models import Diagnosis, FailureType, RetrievedChunk
from shrag.recovery.actions import RecoveryPolicy, default_policy
from shrag.recovery.trace import Trace, rounded
from shrag.retrieval.pipeline import RetrievalStrategy, SearchPipeline

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class HealingConfig:
    base_strategy: RetrievalStrategy  # the first, cheap attempt
    context_size: int = 5  # chunks shown to the LLM
    max_attempts: int = 2  # recovery attempts per question (retrieval + answer level together)
    min_gain: float = 0.0  # a fix must beat the current best reranker score by MORE than this
    always_probe: bool = False  # also rerank-check healthy-looking dense results (slower, catches more)

    def __post_init__(self) -> None:
        if not 0 < self.context_size <= self.base_strategy.top_k:
            raise ValueError("context_size must be between 1 and the strategy's top_k")
        if self.max_attempts < 0 or self.min_gain < 0:
            raise ValueError("max_attempts and min_gain must not be negative")


@dataclass(frozen=True)
class AttemptRecord:
    action: str
    accepted: bool
    quality_before: float | None  # best reranker score in the LLM's context, before
    quality_after: float | None
    reason: str
    error: str | None = None


@dataclass(frozen=True)
class HealedAnswer:
    answer: Answer
    outcome: str  # "ok" (no healing needed) | "healed" | "fallback"
    initial_failure: FailureType
    final_failure: FailureType
    attempts: list[AttemptRecord]
    events: list[dict[str, Any]]
    total_ms: float
    fallback_sources: list[RetrievedChunk]  # closest passages, shown when we fall back

    def to_record(self) -> dict[str, Any]:
        """A JSON-safe summary for logs and the dashboard (chunk IDs and scores, not full text)."""
        a = self.answer
        return {
            "question": a.question,
            "outcome": self.outcome,
            "initial_failure": self.initial_failure.value,
            "final_failure": self.final_failure.value,
            "answerable": a.answerable,
            "citations": [c.chunk.chunk_id for c in a.citations],
            "context": [
                {"chunk_id": h.chunk.chunk_id, "retrieval_score": rounded(h.retrieval_score),
                 "rerank_score": rounded(h.rerank_score)}
                for h in a.context
            ],
            "attempts": [asdict(t) for t in self.attempts],
            "events": self.events,
            "retrieval_ms": round(a.retrieval_ms, 1),
            "generation_ms": round(a.generation_ms, 1),
            "total_ms": round(self.total_ms, 1),
        }


@dataclass
class _Attempt:
    name: str
    strategy: RetrievalStrategy
    hits: list[RetrievedChunk]  # in the order the LLM would see them
    quality: float | None  # best reranker score within the first context_size hits, if measured
    healthy: bool
    diagnosis: Diagnosis
    ms: float


class SelfHealingRAG:
    def __init__(
        self,
        pipeline: SearchPipeline,
        generator: AnswerGenerator,
        detector: FailureDetector,
        config: HealingConfig,
        policy: RecoveryPolicy | None = None,
    ) -> None:
        if detector.thresholds.low_rerank is None:
            raise ValueError(
                "low_rerank is not calibrated: run scripts/compare_strategies.py --calibrate first"
            )
        if pipeline.reranker is None:
            raise ValueError("the controller needs a reranker in the pipeline")
        if detector.context_size != config.context_size:
            raise ValueError("detector.context_size and config.context_size must match")
        self.pipeline, self.generator, self.detector, self.config = pipeline, generator, detector, config
        self.policy = policy or default_policy(config.base_strategy.top_k)
        self._low_rerank: float = detector.thresholds.low_rerank

    # ------------------------------------------------------------------ public

    def ask(self, question: str) -> HealedAnswer:
        question = question.strip()
        if not question:
            raise ValueError("question must not be empty")
        cfg, start, trace = self.config, time.perf_counter(), Trace()
        attempts: list[AttemptRecord] = []
        tried = {"baseline"}

        cur = self._run(question, cfg.base_strategy, "baseline", trace)
        initial_failure = cur.diagnosis.failure
        trace.add("diagnosis", stage="retrieval", failure=initial_failure.value,
                  reason=cur.diagnosis.reason, quality=rounded(cur.quality))

        used = 0
        if not cur.healthy:
            if initial_failure is FailureType.EMPTY_RETRIEVAL:
                trace.add("no_recovery", reason="the index returned nothing; add documents or rebuild it")
            else:
                cur, used = self._heal_retrieval(question, cur, tried, attempts, trace)
        if not cur.healthy:
            return self._fallback_retrieval(question, cur, initial_failure, attempts, trace, start)

        answer = self.generator.generate(question, cur.hits, cfg.context_size, cur.ms)
        trace.add("generate", answerable=answer.answerable, citations=len(answer.citations),
                  invalid_citations=answer.invalid_citations, generation_ms=round(answer.generation_ms, 1))
        if not answer.answerable:
            if initial_failure is FailureType.NONE:
                initial_failure = FailureType.MISSING_CONTEXT
            trace.add("diagnosis", stage="answer", failure=FailureType.MISSING_CONTEXT.value,
                      reason="retrieval looked healthy but the LLM found no answer")
            answer, cur = self._heal_answer(question, cur, answer, tried, attempts, trace, used)

        fallback = not answer.answerable
        if fallback:
            trace.add("fallback", reason="no grounded answer after recovery attempts")
        outcome = "fallback" if fallback else ("healed" if any(a.accepted for a in attempts) else "ok")
        return HealedAnswer(
            answer, outcome, initial_failure,
            FailureType.MISSING_CONTEXT if fallback else FailureType.NONE,
            attempts, trace.events, (time.perf_counter() - start) * 1000,
            cur.hits[: cfg.context_size] if fallback else [],
        )

    # --------------------------------------------------------------- measuring

    def _run(self, question: str, strategy: RetrievalStrategy, name: str, trace: Trace) -> _Attempt:
        """Search with a strategy, then measure how healthy the result looks."""
        cfg, detector = self.config, self.detector
        begin = time.perf_counter()
        result = self.pipeline.search(question, strategy)
        hits = list(result.hits)
        trace.add("search", action=name, strategy=strategy.name, hits=len(hits), queries=result.queries)

        def done(healthy: bool, diagnosis: Diagnosis, quality: float | None, final: list[RetrievedChunk]) -> _Attempt:
            return _Attempt(name, strategy, final, quality, healthy, diagnosis,
                            (time.perf_counter() - begin) * 1000)

        if not hits:
            return done(False, Diagnosis(FailureType.EMPTY_RETRIEVAL, "the index returned no chunks", {}), None, hits)

        if strategy.rerank:  # candidates already carry reranker scores
            quality = max(h.rerank_score for h in hits[: cfg.context_size])  # type: ignore[type-var]
            healthy = quality >= self._low_rerank
            cause = detector.diagnose_reranked(hits)
            diagnosis = cause if not healthy else Diagnosis(FailureType.NONE, "reranked context is healthy", cause.signals)
            return done(healthy, diagnosis, quality, hits)

        dense = detector.diagnose(hits)  # cheap first check on cosine similarity
        if dense.failure is FailureType.NONE and not cfg.always_probe:
            return done(True, dense, None, hits)

        # Probe: let the reranker judge the SAME candidates. This both measures quality on the
        # common scale and reveals the cause (poor ranking vs. nothing relevant retrieved).
        reranked = self.pipeline.reranker.rerank(question, hits)  # type: ignore[union-attr]
        by_id = {h.chunk.chunk_id: h.rerank_score for h in reranked}
        hits = [RetrievedChunk(h.chunk, h.retrieval_score, by_id[h.chunk.chunk_id]) for h in hits]
        quality = max(h.rerank_score for h in hits[: cfg.context_size])  # type: ignore[type-var]
        healthy = quality >= self._low_rerank
        cause = detector.diagnose_reranked(reranked)
        trace.add("probe", dense_failure=dense.failure.value, best_rerank=rounded(cause.signals["best_rerank_score"]),
                  context_rerank=rounded(quality), cause=cause.failure.value, healthy=healthy)
        if healthy:
            note = "reranker overruled the dense alarm" if dense.failure is not FailureType.NONE else dense.reason
            return done(True, Diagnosis(FailureType.NONE, note, cause.signals), quality, hits)
        return done(False, cause, quality, hits)

    # ----------------------------------------------------------------- healing

    def _heal_retrieval(
        self, question: str, cur: _Attempt, tried: set[str], attempts: list[AttemptRecord], trace: Trace
    ) -> tuple[_Attempt, int]:
        used = 0
        while used < self.config.max_attempts and not cur.healthy:
            action = self.policy.next_action(cur.diagnosis.failure, tried)
            if action is None or action.strategy is None:
                trace.add("no_recovery", reason=f"no untried action for {cur.diagnosis.failure.value}")
                break
            tried.add(action.name)
            used += 1
            trace.add("action_selected", action=action.name, why=action.description,
                      cause=cur.diagnosis.failure.value)
            before = cur.quality
            try:
                cand = self._run(question, action.strategy, action.name, trace)
            except Exception as exc:  # a failing action must never break the user's query
                logger.warning("Recovery action %s failed", action.name, exc_info=True)
                self._record(attempts, trace, action.name, False, before, None, "the action raised an error", str(exc))
                continue
            baseline = before if before is not None else float("-inf")
            accepted = cand.quality is not None and cand.quality > baseline + self.config.min_gain
            reason = (
                "quality improved" if accepted
                else "no measurable improvement; keeping the previous result"
            )
            self._record(attempts, trace, action.name, accepted, before, cand.quality, reason)
            if accepted:
                cur = cand
        return cur, used

    def _heal_answer(
        self, question: str, cur: _Attempt, answer: Answer, tried: set[str],
        attempts: list[AttemptRecord], trace: Trace, used: int,
    ) -> tuple[Answer, _Attempt]:
        cfg = self.config
        while used < cfg.max_attempts and not answer.answerable:
            action = self.policy.next_action(FailureType.MISSING_CONTEXT, tried)
            if action is None:
                trace.add("no_recovery", reason="no untried action for missing_context")
                break
            tried.add(action.name)
            used += 1
            trace.add("action_selected", action=action.name, why=action.description,
                      cause=FailureType.MISSING_CONTEXT.value)
            try:
                if action.strategy is None:  # same chunks, more of them in the prompt
                    size = min(cfg.context_size * action.context_multiplier, len(cur.hits))
                    if size <= cfg.context_size:
                        self._record(attempts, trace, action.name, False, None, None, "no additional chunks to show")
                        continue
                    cand = cur
                    new_answer = self.generator.generate(question, cur.hits, size, cur.ms)
                else:
                    cand = self._run(question, action.strategy, action.name, trace)
                    if not cand.healthy:
                        self._record(attempts, trace, action.name, False, None, cand.quality,
                                     "the new retrieval did not look healthy")
                        continue
                    new_answer = self.generator.generate(question, cand.hits, cfg.context_size, cand.ms)
            except Exception as exc:
                logger.warning("Recovery action %s failed", action.name, exc_info=True)
                self._record(attempts, trace, action.name, False, None, None, "the action raised an error", str(exc))
                continue
            grounded = new_answer.answerable and bool(new_answer.citations) and not new_answer.invalid_citations
            self._record(attempts, trace, action.name, grounded, None, cand.quality,
                         "answer found with valid citations" if grounded else "still no grounded answer")
            if grounded:
                answer, cur = new_answer, cand
        return answer, cur

    def _fallback_retrieval(
        self, question: str, cur: _Attempt, initial: FailureType,
        attempts: list[AttemptRecord], trace: Trace, start: float,
    ) -> HealedAnswer:
        trace.add("fallback", reason="retrieval stayed unhealthy; not asking the LLM to guess",
                  failure=cur.diagnosis.failure.value)
        answer = Answer(question, NOT_FOUND, False, [], cur.hits, [], retrieval_ms=cur.ms)
        return HealedAnswer(
            answer, "fallback", initial, cur.diagnosis.failure, attempts, trace.events,
            (time.perf_counter() - start) * 1000, cur.hits[: self.config.context_size],
        )

    @staticmethod
    def _record(
        attempts: list[AttemptRecord], trace: Trace, action: str, accepted: bool,
        before: float | None, after: float | None, reason: str, error: str | None = None,
    ) -> None:
        attempts.append(AttemptRecord(action, accepted, rounded(before), rounded(after), reason, error))
        trace.add("decision", action=action, accepted=accepted, before=rounded(before),
                  after=rounded(after), reason=reason, error=error)
