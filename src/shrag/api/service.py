"""The long-lived service object behind the API: builds the pipeline once, records every question.

It also follows the registry: when an index is promoted or rolled back (Phase 11), the very next
question is answered from the new live index - no restart needed.
"""

import logging
import threading
from collections.abc import Callable
from pathlib import Path

from shrag.config import Settings
from shrag.detection.detector import DetectorThresholds, FailureDetector
from shrag.embeddings.encoder import SentenceEmbedder
from shrag.generation.answerer import AnswerGenerator
from shrag.generation.llm import OllamaLLM
from shrag.monitoring.store import HealingStore
from shrag.monitoring.trace_log import JsonlTraceLog
from shrag.recovery.controller import HealedAnswer, HealingConfig, SelfHealingRAG
from shrag.reranking.reranker import CrossEncoderReranker
from shrag.retrieval.keyword import BM25Retriever
from shrag.retrieval.pipeline import RetrievalStrategy, SearchPipeline
from shrag.retrieval.query_expansion import QueryExpander
from shrag.retrieval.registry import resolve_index_name
from shrag.retrieval.retriever import DenseRetriever
from shrag.retrieval.vector_store import VectorStore

logger = logging.getLogger(__name__)


class NotReadyError(RuntimeError):
    """The pipeline cannot answer yet (no index, or thresholds not calibrated)."""


def build_healing_rag(settings: Settings, index_name: str, always_probe: bool = False) -> SelfHealingRAG:
    """Wire the whole pipeline for one index version. Loads models, so it is slow (seconds)."""
    thresholds_path = settings.eval_dir / "thresholds.json"
    thresholds = DetectorThresholds.load(thresholds_path) if thresholds_path.exists() else DetectorThresholds()
    if thresholds.low_rerank is None:
        raise NotReadyError(
            "The reranker threshold is not calibrated. Run scripts/evaluate.py --calibrate, "
            "then scripts/compare_strategies.py --calibrate."
        )
    store = VectorStore(settings.index_dir / "chroma", index_name, settings.embedding_model)
    if store.count() == 0:
        raise NotReadyError(f"Index '{index_name}' is empty. Run scripts/build_index.py first.")
    llm = OllamaLLM(settings.llm_model, settings.ollama_host)
    pipeline = SearchPipeline(
        dense=DenseRetriever(SentenceEmbedder(settings.embedding_model), store),
        keyword=BM25Retriever(store.all_chunks()),
        reranker=CrossEncoderReranker(settings.reranker_model),
        expander=QueryExpander(llm),
    )
    config = HealingConfig(
        base_strategy=RetrievalStrategy("dense", settings.top_k),
        context_size=settings.rerank_top_n,
        max_attempts=settings.max_recovery_attempts,
        always_probe=always_probe,
    )
    return SelfHealingRAG(
        pipeline, AnswerGenerator(llm), FailureDetector(thresholds, settings.rerank_top_n), config
    )


class HealingService:
    """Serialises questions (one at a time), logs them, and reloads when the live index changes."""

    def __init__(
        self,
        registry_path: Path,
        store: HealingStore,
        trace_log: JsonlTraceLog | None,
        factory: Callable[[str], SelfHealingRAG],
    ) -> None:
        self.registry_path, self.store, self.trace_log, self._factory = registry_path, store, trace_log, factory
        self._lock = threading.Lock()
        self._rag: SelfHealingRAG | None = None
        self._loaded: str | None = None

    def live_index(self) -> str:
        return resolve_index_name(None, self.registry_path)

    def ask(self, question: str) -> tuple[HealedAnswer, str]:
        """Answer one question. Returns the result and the name of the index that served it."""
        with self._lock:
            name = self.live_index()
            if self._rag is None or name != self._loaded:
                logger.info("Loading index %s (was %s)", name, self._loaded)
                self._rag, self._loaded = self._factory(name), name  # a failure leaves the old one in place
            healed = self._rag.ask(question)
        try:  # a logging problem must never lose the user's answer
            self.store.record_question(healed, name)
            if self.trace_log:
                self.trace_log.write(healed)
        except Exception:  # noqa: BLE001
            logger.exception("Could not record the question")
        return healed, name
