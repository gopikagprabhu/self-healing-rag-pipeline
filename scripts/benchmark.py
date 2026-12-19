"""Benchmark baseline RAG against self-healing RAG, under clean and deliberately broken retrieval.

Usage:
  python scripts/benchmark.py --split dev --max-questions 5     # quick rehearsal
  python scripts/benchmark.py --split test                      # the real, held-out report
  python scripts/benchmark.py --split test --judge              # + LLM-judged faithfulness etc. (slow)
  python scripts/benchmark.py --conditions clean typos

Cost: every question is answered by an LLM twice per condition (once per system), so a run of
N questions and 4 conditions makes about 8*N LLM calls (+ ~7 per judged answer with --judge).
Needs: eval.jsonl, a built index, calibrated thresholds (evaluate.py / compare_strategies.py --calibrate).
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

from shrag.api.service import NotReadyError
from shrag.benchmark.injection import CONDITIONS
from shrag.benchmark.judge import LLMJudge, judge_controls
from shrag.benchmark.report import BASE, HEAL, render_markdown
from shrag.benchmark.runner import baseline_ask, healing_ask, run_system
from shrag.config import get_settings
from shrag.detection.detector import DetectorThresholds, FailureDetector
from shrag.embeddings.encoder import SentenceEmbedder
from shrag.evaluation.dataset import (
    dataset_fingerprint, load_dataset, select_split, validate_against_corpus,
)
from shrag.generation.answerer import AnswerGenerator, BaselineRAG
from shrag.generation.llm import OllamaLLM
from shrag.ingestion.pipeline import load_directory
from shrag.logging_setup import setup_logging
from shrag.recovery.controller import HealingConfig, SelfHealingRAG
from shrag.reranking.reranker import CrossEncoderReranker
from shrag.retrieval.keyword import BM25Retriever
from shrag.retrieval.pipeline import RetrievalStrategy, SearchPipeline
from shrag.retrieval.query_expansion import QueryExpander
from shrag.retrieval.registry import resolve_index_name
from shrag.retrieval.retriever import DenseRetriever
from shrag.retrieval.vector_store import VectorStore


def main() -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Benchmark baseline vs self-healing RAG.")
    parser.add_argument("--name", default=None, help="index version (default: the active one)")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    parser.add_argument("--max-questions", type=int, default=None, help="use only the first N questions")
    parser.add_argument("--judge", action="store_true", help="LLM-judged faithfulness etc., on 'clean' only")
    args = parser.parse_args()
    args.name = resolve_index_name(args.name, settings.index_dir / "registry.json")
    setup_logging()

    dataset = settings.eval_dir / "eval.jsonl"
    if not dataset.exists():
        print(f"No evaluation set at {dataset}. See Phase 8.")
        return 1
    thresholds_path = settings.eval_dir / "thresholds.json"
    thresholds = DetectorThresholds.load(thresholds_path) if thresholds_path.exists() else DetectorThresholds()
    if thresholds.low_rerank is None:
        print("Thresholds are not calibrated. Run evaluate.py --calibrate, then compare_strategies.py --calibrate.")
        return 1
    documents = load_directory(settings.raw_data_dir).documents
    all_cases = load_dataset(dataset)
    problems = validate_against_corpus(all_cases, documents)
    if problems:
        print("Evaluation set does not match your documents:\n  " + "\n  ".join(problems[:10]))
        return 1
    cases = select_split(all_cases, args.split)[: args.max_questions]
    if not any(c.answerable for c in cases):
        print(f"No answerable questions in the '{args.split}' split.")
        return 1

    store = VectorStore(settings.index_dir / "chroma", args.name, settings.embedding_model)
    if store.count() == 0:
        print(f"Index '{args.name}' is empty. Run scripts/build_index.py first.")
        return 1
    llm = OllamaLLM(settings.llm_model, settings.ollama_host)
    dense = DenseRetriever(SentenceEmbedder(settings.embedding_model), store)
    keyword = BM25Retriever(store.all_chunks())
    reranker = CrossEncoderReranker(settings.reranker_model)
    expander = QueryExpander(llm)
    judge = LLMJudge(llm) if args.judge else None

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = settings.eval_dir / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = out_dir / f"benchmark-{args.split}-{stamp}.jsonl"
    print(f"Index '{args.name}' | split '{args.split}' | {len(cases)} questions | conditions {args.conditions}")

    results: dict[str, dict[str, list]] = {}
    try:
        with jsonl.open("w", encoding="utf-8") as sink:
            def save(record) -> None:
                sink.write(json.dumps(record.to_json(), ensure_ascii=False) + "\n")
                sink.flush()  # a crash on question 40 must not lose questions 1-39

            for condition in args.conditions:
                broken = CONDITIONS[condition](dense)
                baseline = BaselineRAG(broken, llm, settings.top_k, settings.rerank_top_n)
                healing = SelfHealingRAG(
                    SearchPipeline(dense=broken, keyword=keyword, reranker=reranker, expander=expander),
                    AnswerGenerator(llm),
                    FailureDetector(thresholds, settings.rerank_top_n),
                    HealingConfig(RetrievalStrategy("dense", settings.top_k), settings.rerank_top_n,
                                  settings.max_recovery_attempts),
                )
                use_judge = judge if condition == "clean" else None
                print(f"  {condition}: baseline ...", end="", flush=True)
                base = run_system(BASE, condition, baseline_ask(baseline), cases, use_judge, save)
                print(" self-healing ...", end="", flush=True)
                heal = run_system(HEAL, condition, healing_ask(healing), cases, use_judge, save)
                print(" done")
                results[condition] = {BASE: base, HEAL: heal}
    except (RuntimeError, NotReadyError) as exc:
        print(f"\nStopped: {exc}\nQuestions finished so far are in {jsonl}")
        return 1

    controls = judge_controls(judge, all_cases) if judge else None
    meta = {
        "date": stamp, "index": args.name, "split": args.split, "questions": len(cases),
        "dataset fingerprint": dataset_fingerprint(dataset), "llm": settings.llm_model,
        "embedder": settings.embedding_model, "reranker": settings.reranker_model,
        "top_k / context": f"{settings.top_k} / {settings.rerank_top_n}",
        "thresholds": thresholds.__dict__,
    }
    report = render_markdown(meta, results, controls)
    md_path = out_dir / f"benchmark-{args.split}-{stamp}.md"
    md_path.write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"Saved: {md_path}\n       {jsonl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
