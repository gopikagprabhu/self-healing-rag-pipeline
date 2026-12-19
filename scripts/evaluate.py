"""Measure retrieval quality and failure detection on the evaluation dataset.

Usage:
  python scripts/evaluate.py                      # dev split, default settings
  python scripts/evaluate.py --calibrate          # also pick and save a detector threshold (dev only)
  python scripts/evaluate.py --split test         # held-out questions: report only, never tune on this
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

from shrag.config import get_settings
from shrag.detection.calibration import calibrate_low_top1, evaluate_detector
from shrag.detection.detector import DetectorThresholds, FailureDetector
from shrag.embeddings.encoder import SentenceEmbedder
from shrag.evaluation.dataset import (
    DatasetError,
    dataset_fingerprint,
    load_dataset,
    select_split,
    validate_against_corpus,
)
from shrag.evaluation.evaluator import evaluate_retrieval, save_report
from shrag.ingestion.pipeline import load_directory
from shrag.logging_setup import setup_logging
from shrag.retrieval.retriever import DenseRetriever
from shrag.retrieval.registry import resolve_index_name
from shrag.retrieval.vector_store import VectorStore


def main() -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Evaluate retrieval.")
    parser.add_argument("--name", default=None, help="index version (default: the active one)", help="index to evaluate")
    parser.add_argument("--dataset", default=str(settings.eval_dir / "eval.jsonl"))
    parser.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    parser.add_argument("--calibrate", action="store_true")
    args = parser.parse_args()
    args.name = resolve_index_name(args.name, settings.index_dir / "registry.json")
    if args.calibrate and args.split != "dev":
        print("Calibrate on the dev split only; using test questions would leak into the result.")
        return 1

    setup_logging()
    dataset_path = Path(args.dataset)
    try:
        all_cases = load_dataset(dataset_path)
    except FileNotFoundError:
        print(f"Dataset not found: {dataset_path}")
        print("Copy data/eval/eval_template.jsonl to data/eval/eval.jsonl and edit it.")
        return 1
    except DatasetError as exc:
        print(f"Dataset problems:\n{exc}")
        return 1

    problems = validate_against_corpus(all_cases, load_directory(settings.raw_data_dir).documents)
    if problems:
        print("Labels do not match your documents (fix these first):")
        print("\n".join(f"  {p}" for p in problems))
        return 1

    cases = select_split(all_cases, args.split)
    if not any(c.answerable for c in cases):
        print(f"No answerable questions in the '{args.split}' split.")
        return 1
    if sum(c.answerable for c in cases) < 10:
        print("WARNING: fewer than 10 answerable questions; the numbers below are very noisy.\n")

    store = VectorStore(settings.index_dir / "chroma", args.name, settings.embedding_model)
    retriever = DenseRetriever(SentenceEmbedder(settings.embedding_model), store)
    evaluation = evaluate_retrieval(retriever, cases, context_size=settings.rerank_top_n)

    print(f"Index '{args.name}' ({store.count()} chunks) | split '{args.split}' | {len(cases)} questions")
    for key, value in evaluation.summary().items():
        print(f"  {key:<24}{value}")

    thresholds_path = settings.eval_dir / "thresholds.json"
    if args.calibrate:
        thresholds = DetectorThresholds(calibrate_low_top1(evaluation))
        thresholds.save(thresholds_path)
        print(f"\nCalibrated low_top1 = {thresholds.low_top1} (saved to {thresholds_path})")
    elif thresholds_path.exists():
        thresholds = DetectorThresholds.load(thresholds_path)
        print(f"\nUsing calibrated low_top1 = {thresholds.low_top1}")
    else:
        thresholds = DetectorThresholds()
        print(f"\nUsing UNCALIBRATED placeholder low_top1 = {thresholds.low_top1} (run with --calibrate)")

    detector_report = evaluate_detector(evaluation, FailureDetector(thresholds, settings.rerank_top_n))
    print("Failure detector vs ground truth:")
    for key, value in detector_report.as_dict().items():
        print(f"  {key:<24}{value}")

    failures = evaluation.failures()
    print(f"\n{len(failures)} answerable question(s) where no relevant chunk reached the LLM context:")
    for r in failures:
        print(f"  {r.case.case_id}: {r.case.question!r} (top score {r.top1_score:.3f})")

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    report_path = settings.eval_dir / "reports" / f"{args.name}-{args.split}-{stamp}.json"
    save_report(
        evaluation, report_path,
        {
            "index": args.name, "split": args.split, "dataset": dataset_fingerprint(dataset_path),
            "embedding_model": settings.embedding_model, "context_size": settings.rerank_top_n,
            "low_top1": thresholds.low_top1, "detector": detector_report.as_dict(),
        },
    )
    print(f"\nReport saved to {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
