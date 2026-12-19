"""Compare retrieval strategies (dense, hybrid, reranked, expanded) on the evaluation set.

Usage:
  python scripts/compare_strategies.py                       # dev split, no LLM needed
  python scripts/compare_strategies.py --with-expansion      # also test LLM query expansion (slower)
  python scripts/compare_strategies.py --calibrate           # also calibrate the reranker threshold (dev only)
  python scripts/compare_strategies.py --split test          # held-out report; never tune on it
"""

import argparse
import json
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from shrag.config import get_settings
from shrag.detection.calibration import calibrate_low_rerank, evaluate_rerank_detector
from shrag.detection.detector import DetectorThresholds, FailureDetector
from shrag.embeddings.encoder import SentenceEmbedder
from shrag.evaluation.dataset import (
    DatasetError,
    dataset_fingerprint,
    load_dataset,
    select_split,
    validate_against_corpus,
)
from shrag.evaluation.evaluator import evaluate_retrieval
from shrag.generation.llm import OllamaLLM
from shrag.ingestion.pipeline import load_directory
from shrag.logging_setup import setup_logging
from shrag.reranking.reranker import CrossEncoderReranker
from shrag.retrieval.keyword import BM25Retriever
from shrag.retrieval.pipeline import RetrievalStrategy, SearchPipeline
from shrag.retrieval.query_expansion import QueryExpander
from shrag.retrieval.retriever import DenseRetriever
from shrag.retrieval.registry import resolve_index_name
from shrag.retrieval.vector_store import VectorStore


def main() -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Compare retrieval strategies.")
    parser.add_argument("--name", default=None, help="index version (default: the active one)")
    parser.add_argument("--dataset", default=str(settings.eval_dir / "eval.jsonl"))
    parser.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    parser.add_argument("--with-expansion", action="store_true")
    parser.add_argument("--calibrate", action="store_true")
    args = parser.parse_args()
    args.name = resolve_index_name(args.name, settings.index_dir / "registry.json")
    if args.calibrate and args.split != "dev":
        print("Calibrate on the dev split only; using test questions would leak into the result.")
        return 1
    if args.calibrate and not (settings.eval_dir / "thresholds.json").exists():
        print("Run  python scripts/evaluate.py --calibrate  first (Phase 8). It creates thresholds.json "
              "with the dense threshold, which this script then extends.")
        return 1

    setup_logging()
    dataset_path = Path(args.dataset)
    try:
        all_cases = load_dataset(dataset_path)
    except FileNotFoundError:
        print(f"Dataset not found: {dataset_path} (see Phase 8)")
        return 1
    except DatasetError as exc:
        print(f"Dataset problems:\n{exc}")
        return 1
    problems = validate_against_corpus(all_cases, load_directory(settings.raw_data_dir).documents)
    if problems:
        print("Labels do not match your documents:\n" + "\n".join(f"  {p}" for p in problems))
        return 1
    cases = select_split(all_cases, args.split)
    if not any(c.answerable for c in cases):
        print(f"No answerable questions in the '{args.split}' split.")
        return 1

    store = VectorStore(settings.index_dir / "chroma", args.name, settings.embedding_model)
    if store.count() == 0:
        print(f"Index '{args.name}' is empty. Run scripts/build_index.py first.")
        return 1
    expander = None
    if args.with_expansion:
        expander = QueryExpander(OllamaLLM(settings.llm_model, settings.ollama_host))
    pipeline = SearchPipeline(
        dense=DenseRetriever(SentenceEmbedder(settings.embedding_model), store),
        keyword=BM25Retriever(store.all_chunks()),
        reranker=CrossEncoderReranker(settings.reranker_model),
        expander=expander,
    )

    top_k = settings.top_k
    strategies = [
        RetrievalStrategy("dense", top_k),
        RetrievalStrategy("dense+rerank", top_k, rerank=True),
        RetrievalStrategy("hybrid", top_k, hybrid=True),
        RetrievalStrategy("hybrid+rerank", top_k, hybrid=True, rerank=True),
    ]
    if args.with_expansion:
        strategies += [
            RetrievalStrategy("dense+expand+rerank", top_k, expand_queries=True, rerank=True),
            RetrievalStrategy("hybrid+expand+rerank", top_k, hybrid=True, expand_queries=True, rerank=True),
        ]

    ctx = settings.rerank_top_n
    ks = tuple(sorted({1, 3, 5, 10, 20, ctx} & set(range(1, top_k + 1))))
    print(f"Index '{args.name}' ({store.count()} chunks) | split '{args.split}' | "
          f"{len(cases)} questions | context size {ctx}\n")
    header = f"{'strategy':<22}{'MRR':>7}{'hit@'+str(ctx):>8}{'recall@'+str(ctx):>10}{'prec@'+str(ctx):>9}{'miss rate':>11}{'ms/query':>10}"
    print(header)
    print("-" * len(header))

    summaries: dict[str, dict] = {}
    evaluations = {}
    for strategy in strategies:
        evaluation = evaluate_retrieval(pipeline.with_strategy(strategy), cases, ks, ctx)
        evaluations[strategy.name] = evaluation
        s = evaluation.summary()
        summaries[strategy.name] = s
        print(f"{strategy.name:<22}{s['mrr']:>7.3f}{s[f'hit@{ctx}']:>8.3f}{s[f'recall@{ctx}']:>10.3f}"
              f"{s[f'precision@{ctx}']:>9.3f}{s['context_failure_rate']:>11.3f}{s['mean_retrieval_ms']:>10.1f}")
    if sum(c.answerable for c in cases) < 10:
        print("\nWARNING: fewer than 10 answerable questions; differences below are mostly noise.")

    thresholds_path = settings.eval_dir / "thresholds.json"
    thresholds = DetectorThresholds.load(thresholds_path) if thresholds_path.exists() else DetectorThresholds()
    rerank_eval = evaluations["dense+rerank"]
    if args.calibrate:
        thresholds = replace(thresholds, low_rerank=round(calibrate_low_rerank(rerank_eval), 4))
        thresholds.save(thresholds_path)
        print(f"\nCalibrated low_rerank = {thresholds.low_rerank} (saved to {thresholds_path})")
    detector_report = None
    if thresholds.low_rerank is not None:
        detector_report = evaluate_rerank_detector(rerank_eval, FailureDetector(thresholds, ctx))
        print(f"\nReranker-stage failure detector (low_rerank = {thresholds.low_rerank}):")
        print(f"  accuracy {detector_report.accuracy} over {detector_report.n} questions")
        for key, count in detector_report.confusion.items():
            print(f"  truth->predicted  {key:<40}{count}")
    else:
        print("\nReranker threshold not calibrated yet (run with --calibrate on the dev split).")

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    report_path = settings.eval_dir / "reports" / f"strategies-{args.split}-{stamp}.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps({
        "meta": {"index": args.name, "split": args.split, "dataset": dataset_fingerprint(dataset_path),
                 "embedding_model": settings.embedding_model, "reranker_model": settings.reranker_model,
                 "context_size": ctx, "low_rerank": thresholds.low_rerank},
        "summaries": summaries,
        "rerank_detector": detector_report.as_dict() if detector_report else None,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nReport saved to {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
