"""Index-level recovery: try other chunk settings and keep one only if the DEV set improves.

Usage:
  python scripts/optimize_index.py                 # run now if the active index has dev failures
  python scripts/optimize_index.py --if-degraded   # run only if recent live traffic looks unhealthy
  python scripts/optimize_index.py --force         # also run when nothing fails; retry rejected settings
Undo a promotion with:  python scripts/manage_index.py rollback
"""

import argparse

from shrag.config import get_settings
from shrag.embeddings.encoder import SentenceEmbedder
from shrag.evaluation.dataset import load_dataset, select_split, validate_against_corpus
from shrag.ingestion.pipeline import load_directory
from shrag.logging_setup import setup_logging
from shrag.monitoring.health import HealthPolicy, compute_health, degradation_reason
from shrag.monitoring.store import HealingStore
from shrag.recovery.index_optimizer import IndexOptimizer, OptimizerConfig
from shrag.retrieval.registry import IndexRegistry, RegistryError


def main() -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Try better chunk settings and promote only proven wins.")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--if-degraded", action="store_true", help="skip unless live traffic looks unhealthy")
    parser.add_argument("--window", type=int, default=50, help="recent questions to judge health on")
    args = parser.parse_args()
    setup_logging()

    store = HealingStore(settings.log_dir / "monitoring.db")
    if args.if_degraded and not args.force:
        snapshot = compute_health(store.recent_questions(args.window))
        reason = degradation_reason(snapshot, HealthPolicy())
        if reason is None:
            print(f"Healthy enough ({snapshot.n} recent questions): nothing to do. Use --force to run anyway.")
            return 0
        print(f"Degraded: {reason}")

    dataset = settings.eval_dir / "eval.jsonl"
    if not dataset.exists():
        print(f"No evaluation set at {dataset}. See Phase 8.")
        return 1
    documents = load_directory(settings.raw_data_dir).documents
    cases = load_dataset(dataset)
    problems = validate_against_corpus(cases, documents)
    if problems:
        print("Evaluation set does not match your documents:\n  " + "\n  ".join(problems[:10]))
        return 1
    dev = select_split(cases, "dev")

    registry = IndexRegistry(settings.index_dir / "registry.json")
    optimizer = IndexOptimizer(
        registry, settings.index_dir / "chroma", SentenceEmbedder(settings.embedding_model),
        settings.embedding_model, documents, dev,
        OptimizerConfig(context_size=settings.rerank_top_n),
        on_event=lambda kind, name, **detail: store.record_index_event(kind, name, **detail),
    )
    try:
        report = optimizer.run(force=args.force)
    except RegistryError as exc:
        print(f"Cannot optimize: {exc}")
        return 1

    b = report.baseline
    print(f"\nActive index: {report.active_before}  (dev hit@{settings.rerank_top_n} = {b.hit_at_context:.3f}, "
          f"MRR = {b.mrr:.3f}, {b.n_failures} of {b.n_answerable} questions fail)")
    for c in report.candidates:
        scores = f"hit {c.scores.hit_at_context:.3f}  MRR {c.scores.mrr:.3f}" if c.scores else "-"
        verdict = "ACCEPT" if c.accepted else "reject"
        print(f"  {c.name:<10} {c.n_chunks:>5} chunks  {scores:<24} {verdict}  {c.error or c.reason}")
    print(f"\nResult: {report.status.upper()} - {report.reason}")
    if report.promoted:
        print(f"'{report.promoted}' is now live. Undo with: python scripts/manage_index.py rollback")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
