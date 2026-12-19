"""Index-level recovery: try other chunk settings, keep one only if the DEV set proves it better.

Per-question healing (Phase 10) cannot fix an index whose chunks are badly cut: if the answer
is split across two chunks, no re-ranking brings it back. This optimizer rebuilds the index
with other (size, overlap) settings as NEW named versions, scores each on the dev questions,
and promotes a winner only when the gain is real. The previous version stays on disk, so
`rollback` is instant. The test split is never used here.
"""

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from shrag.chunking.splitter import chunk_documents
from shrag.embeddings.encoder import Embedder
from shrag.evaluation.dataset import EvalCase
from shrag.evaluation.evaluator import RetrievalEvaluation, evaluate_retrieval
from shrag.models import Document
from shrag.retrieval.base import Retriever
from shrag.retrieval.indexer import build_index
from shrag.retrieval.registry import IndexRegistry, IndexVersion, RegistryError
from shrag.retrieval.retriever import DenseRetriever
from shrag.retrieval.vector_store import VectorStore

logger = logging.getLogger(__name__)

RetrieverFactory = Callable[[VectorStore], Retriever]
EventSink = Callable[..., None]  # (kind, index_name, **detail)


@dataclass(frozen=True)
class OptimizerConfig:
    # (chunk_size, chunk_overlap) in WORDS. Sizes stay below ~350 words (see Phase 5 notes).
    candidates: tuple[tuple[int, int], ...] = ((96, 15), (128, 20), (192, 30), (256, 40), (320, 50))
    context_size: int = 5  # chunks the LLM sees; the success measure is hit@context_size
    k_values: tuple[int, ...] = (1, 3, 5, 10, 20)
    min_gain: float = 0.05  # required rise in hit@context (raised to 1 question if the dev set is small)
    max_mrr_drop: float = 0.02  # a winner may not rank answers noticeably worse

    def __post_init__(self) -> None:
        for size, overlap in self.candidates:
            if size <= 0 or not 0 <= overlap < size:
                raise ValueError(f"bad candidate (size={size}, overlap={overlap})")


@dataclass(frozen=True)
class DevScores:
    hit_at_context: float
    mrr: float
    n_answerable: int
    n_failures: int


@dataclass
class CandidateResult:
    name: str
    chunk_size: int
    chunk_overlap: int
    n_chunks: int = 0
    scores: DevScores | None = None
    accepted: bool = False
    reason: str = ""
    error: str | None = None


@dataclass
class OptimizationReport:
    status: str  # "skipped" | "no_improvement" | "promoted"
    reason: str
    active_before: str
    baseline: DevScores | None = None
    candidates: list[CandidateResult] = field(default_factory=list)
    promoted: str | None = None


def score(evaluation: RetrievalEvaluation) -> DevScores:
    summary = evaluation.summary()
    failures = len(evaluation.failures())
    n = int(summary["n_answerable"])
    return DevScores(round(1 - failures / n, 4), float(summary["mrr"]), n, failures)


def candidate_name(size: int, overlap: int) -> str:
    return f"s{size}-o{overlap}"


def gate(baseline: DevScores, candidate: DevScores, config: OptimizerConfig) -> tuple[bool, str]:
    """Accept only a real improvement. One question is the smallest change a dev set can show."""
    needed = max(config.min_gain, 1 / baseline.n_answerable)
    gain = candidate.hit_at_context - baseline.hit_at_context
    drop = baseline.mrr - candidate.mrr
    if gain < needed - 1e-9:
        return False, f"hit@{config.context_size} gain {gain:+.3f} is below the required {needed:.3f}"
    if drop > config.max_mrr_drop + 1e-9:
        return False, f"MRR fell by {drop:.3f} (limit {config.max_mrr_drop})"
    return True, f"hit@{config.context_size} {gain:+.3f}, MRR {-drop:+.3f}"


class IndexOptimizer:
    def __init__(
        self,
        registry: IndexRegistry,
        store_path: Path,
        embedder: Embedder,
        embedding_model: str,
        documents: Sequence[Document],
        dev_cases: Sequence[EvalCase],
        config: OptimizerConfig | None = None,
        retriever_factory: RetrieverFactory | None = None,
        on_event: EventSink | None = None,
    ) -> None:
        if not any(c.answerable for c in dev_cases):
            raise ValueError("the dev set needs answerable questions to judge an index")
        if any(c.split != "dev" for c in dev_cases):
            raise ValueError("the optimizer may only use the dev split (never the test split)")
        self.registry, self.store_path = registry, store_path
        self.embedder, self.embedding_model = embedder, embedding_model
        self.documents, self.cases = list(documents), list(dev_cases)
        self.config = config or OptimizerConfig()
        self._factory = retriever_factory or (lambda store: DenseRetriever(embedder, store))
        self._emit = on_event or (lambda *a, **k: None)

    # ----------------------------------------------------------------- helpers

    def _store(self, name: str) -> VectorStore:
        return VectorStore(self.store_path, name, self.embedding_model)

    def _evaluate(self, name: str) -> DevScores:
        ks = tuple(sorted(set(self.config.k_values) | {self.config.context_size}))
        evaluation = evaluate_retrieval(
            self._factory(self._store(name)), self.cases, ks, self.config.context_size
        )
        return score(evaluation)

    def _discard(self, name: str) -> None:
        try:
            self._store(name).delete()
        except Exception:  # noqa: BLE001 - cleanup must never hide the real result
            logger.warning("Could not delete index data for %s", name, exc_info=True)

    def _try(self, size: int, overlap: int, baseline: DevScores) -> CandidateResult:
        name = candidate_name(size, overlap)
        result = CandidateResult(name, size, overlap)
        try:
            chunks = chunk_documents(self.documents, size, overlap)
            result.n_chunks = build_index(chunks, self.embedder, self._store(name))
            if result.n_chunks == 0:
                raise RuntimeError("no chunks were produced")
            self.registry.register(
                IndexVersion(name, size, overlap, self.embedding_model, result.n_chunks), overwrite=True
            )
            result.scores = self._evaluate(name)
            result.accepted, result.reason = gate(baseline, result.scores, self.config)
        except Exception as exc:  # noqa: BLE001 - one bad candidate must not stop the others
            logger.exception("Candidate %s failed", name)
            result.error = f"{type(exc).__name__}: {exc}"
            result.reason = "build or evaluation failed"
        return result

    # --------------------------------------------------------------------- run

    def run(self, force: bool = False) -> OptimizationReport:
        active = self.registry.active_name()
        if active is None:
            raise RegistryError("no active index: build one with scripts/build_index.py first")
        baseline = self._evaluate(active)
        report = OptimizationReport("skipped", "", active, baseline)
        if self.registry.get(active):
            self.registry.update(active, metrics=_metrics(baseline))  # so `manage_index list` can compare
        self._emit("optimizer_started", active, hit_at_context=baseline.hit_at_context, mrr=baseline.mrr)

        if baseline.n_failures == 0 and not force:
            report.reason = "the active index already finds the answer for every dev question"
            self._emit("optimizer_skipped", active, reason=report.reason)
            return report

        current = self.registry.get(active)
        for size, overlap in self.config.candidates:
            name = candidate_name(size, overlap)
            if current and (current.chunk_size, current.chunk_overlap) == (size, overlap):
                continue  # identical to what is live
            if self.registry.get(name) and not force:
                report.candidates.append(CandidateResult(
                    name, size, overlap, reason="already tried (use --force to try again)"))
                continue
            result = self._try(size, overlap, baseline)
            report.candidates.append(result)
            self._emit("candidate_evaluated", name, accepted=result.accepted, reason=result.reason,
                       error=result.error, scores=result.scores.__dict__ if result.scores else None)

        accepted = [c for c in report.candidates if c.accepted and c.scores]
        winner = max(accepted, key=lambda c: (c.scores.hit_at_context, c.scores.mrr), default=None)

        for c in report.candidates:
            if c.n_chunks == 0 and c.error is None:
                continue  # skipped candidate: nothing was built
            if c is winner:
                continue
            self._discard(c.name)  # keep the disk tidy; the registry keeps the record
            note = c.error or (c.reason if not c.accepted else "beaten by a better candidate")
            if self.registry.get(c.name):
                self.registry.update(c.name, status="rejected", note=note, metrics=_metrics(c.scores))

        if winner is None:
            report.status = "no_improvement"
            report.reason = "no candidate beat the active index by the required margin"
            self._emit("optimizer_finished", active, status=report.status)
            return report

        self.registry.update(winner.name, metrics=_metrics(winner.scores), note=winner.reason)
        self.registry.promote(winner.name)
        report.status, report.promoted = "promoted", winner.name
        report.reason = f"{winner.name}: {winner.reason}"
        self._emit("index_promoted", winner.name, previous=active, reason=winner.reason)
        return report


def _metrics(scores: DevScores | None) -> dict[str, float]:
    if scores is None:
        return {}
    return {"dev_hit_at_context": scores.hit_at_context, "dev_mrr": round(scores.mrr, 4)}
