"""Ask a question through the self-healing pipeline and show what it did.

Usage:  python scripts/ask_healing.py "your question" [--name baseline] [--probe]

Needs calibrated thresholds: run `evaluate.py --calibrate` and then
`compare_strategies.py --calibrate` first. Every question is also appended to
logs/healing_traces.jsonl and recorded in logs/monitoring.db.
"""

import argparse

from shrag.api.service import NotReadyError, build_healing_rag
from shrag.config import get_settings
from shrag.logging_setup import setup_logging
from shrag.monitoring.store import HealingStore
from shrag.monitoring.trace_log import JsonlTraceLog
from shrag.retrieval.registry import resolve_index_name


def main() -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Ask the self-healing RAG pipeline.")
    parser.add_argument("question")
    parser.add_argument("--name", default=None, help="index version (default: the active one)")
    parser.add_argument("--probe", action="store_true", help="always rerank-check, even when dense looks fine")
    args = parser.parse_args()
    args.name = resolve_index_name(args.name, settings.index_dir / "registry.json")
    setup_logging()

    try:
        rag = build_healing_rag(settings, args.name, always_probe=args.probe)
    except NotReadyError as exc:
        print(exc)
        return 1

    try:
        healed = rag.ask(args.question)
    except RuntimeError as exc:
        print(f"LLM problem: {exc}")
        return 1
    JsonlTraceLog(settings.log_dir / "healing_traces.jsonl").write(healed)
    HealingStore(settings.log_dir / "monitoring.db").record_question(healed, args.name)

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
