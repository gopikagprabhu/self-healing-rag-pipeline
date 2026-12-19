"""Ask a question through the self-healing pipeline and show what it did.

Usage:  python scripts/ask_healing.py "your question" [--name baseline] [--probe]

Needs calibrated thresholds: run `evaluate.py --calibrate` and then
`compare_strategies.py --calibrate` first. Every question is also appended to
logs/healing_traces.jsonl.
"""

import argparse

from shrag.config import get_settings
from shrag.detection.detector import DetectorThresholds, FailureDetector
from shrag.embeddings.encoder import SentenceEmbedder
from shrag.generation.answerer import AnswerGenerator
from shrag.generation.llm import OllamaLLM
from shrag.logging_setup import setup_logging
from shrag.monitoring.trace_log import JsonlTraceLog
from shrag.recovery.controller import HealingConfig, SelfHealingRAG
from shrag.reranking.reranker import CrossEncoderReranker
from shrag.retrieval.keyword import BM25Retriever
from shrag.retrieval.pipeline import RetrievalStrategy, SearchPipeline
from shrag.retrieval.query_expansion import QueryExpander
from shrag.retrieval.retriever import DenseRetriever
from shrag.retrieval.vector_store import VectorStore


def main() -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Ask the self-healing RAG pipeline.")
    parser.add_argument("question")
    parser.add_argument("--name", default="baseline")
    parser.add_argument("--probe", action="store_true", help="always rerank-check, even when dense looks fine")
    args = parser.parse_args()
    setup_logging()

    thresholds_path = settings.eval_dir / "thresholds.json"
    thresholds = DetectorThresholds.load(thresholds_path) if thresholds_path.exists() else DetectorThresholds()
    if thresholds.low_rerank is None:
        print("The reranker threshold is not calibrated yet.\n"
              "Run: python scripts/evaluate.py --calibrate\n"
              "then: python scripts/compare_strategies.py --calibrate")
        return 1

    store = VectorStore(settings.index_dir / "chroma", args.name, settings.embedding_model)
    if store.count() == 0:
        print(f"Index '{args.name}' is empty. Run scripts/build_index.py first.")
        return 1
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
        always_probe=args.probe,
    )
    rag = SelfHealingRAG(
        pipeline, AnswerGenerator(llm), FailureDetector(thresholds, settings.rerank_top_n), config
    )

    try:
        healed = rag.ask(args.question)
    except RuntimeError as exc:
        print(f"LLM problem: {exc}")
        return 1
    JsonlTraceLog(settings.log_dir / "healing_traces.jsonl").write(healed)

    print(f"\nANSWER:\n{healed.answer.text}\n")
    print(f"Outcome: {healed.outcome} | initial problem: {healed.initial_failure.value} "
          f"| final: {healed.final_failure.value} | {healed.total_ms:.0f} ms")
    for c in healed.answer.citations:
        page = f" p.{c.chunk.page}" if c.chunk.page else ""
        print(f"  [{c.number}] {c.chunk.source}{page}  ({c.chunk.chunk_id})")
    if healed.fallback_sources:
        print("\nClosest passages found (low confidence):")
        for h in healed.fallback_sources:
            print(f"  {h.chunk.source}: {h.chunk.text[:120]!r}")
    print("\nWhat the controller did:")
    for event in healed.events:
        detail = {k: v for k, v in event.items() if k not in ("event", "t_ms")}
        print(f"  {event['t_ms']:>8.0f} ms  {event['event']:<16}{detail}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
