"""List, promote, roll back or delete index versions.

Usage:
  python scripts/manage_index.py list
  python scripts/manage_index.py promote NAME
  python scripts/manage_index.py rollback
  python scripts/manage_index.py delete NAME
"""

import argparse

from shrag.config import get_settings
from shrag.monitoring.store import HealingStore
from shrag.retrieval.registry import IndexRegistry, IndexVersion, RegistryError
from shrag.retrieval.vector_store import VectorStore, list_indexes


def main() -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Manage index versions.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list")
    sub.add_parser("rollback")
    for name in ("promote", "delete"):
        sub.add_parser(name).add_argument("name")
    args = parser.parse_args()

    chroma = settings.index_dir / "chroma"
    registry = IndexRegistry(settings.index_dir / "registry.json")
    events = HealingStore(settings.log_dir / "monitoring.db")
    try:
        if args.command == "list":
            on_disk = set(list_indexes(chroma))
            versions = {v.name: v for v in registry.versions()}
            for name in sorted(on_disk - set(versions)):  # built before the registry existed
                versions[name] = IndexVersion(name, 0, 0, "?", 0, status="unregistered")
            active = registry.active_name()
            print(f"{'':2}{'NAME':<12}{'STATUS':<13}{'SIZE/OVERLAP':<14}{'CHUNKS':<8}{'ON DISK':<8}DEV hit / MRR")
            for v in versions.values():
                m = v.metrics
                dev = f"{m['dev_hit_at_context']:.3f} / {m['dev_mrr']:.3f}" if m else "-"
                print(f"{'*' if v.name == active else ' ':2}{v.name:<12}{v.status:<13}"
                      f"{f'{v.chunk_size}/{v.chunk_overlap}':<14}{v.n_chunks:<8}"
                      f"{'yes' if v.name in on_disk else 'NO':<8}{dev}")
            print("\n* = live index")
        elif args.command == "promote":
            if args.name not in list_indexes(chroma):
                print(f"No index data named '{args.name}'. Run 'list'.")
                return 1
            if registry.get(args.name) is None:
                registry.register(IndexVersion(args.name, 0, 0, settings.embedding_model,
                                               VectorStore(chroma, args.name, settings.embedding_model).count()))
            before = registry.active_name()
            registry.promote(args.name)
            events.record_index_event("index_promoted", args.name, previous=before, manual=True)
            print(f"'{args.name}' is now live (was '{before}').")
        elif args.command == "rollback":
            before = registry.active_name()
            restored = registry.rollback()
            if restored not in list_indexes(chroma):
                print(f"Warning: data for '{restored}' is missing from disk; rebuild it.")
            events.record_index_event("index_rolled_back", restored, previous=before)
            print(f"Rolled back: '{restored}' is live again ('{before}' marked rolled_back).")
        else:
            if args.name == registry.active_name():
                print("Refusing to delete the live index. Promote another one first.")
                return 1
            VectorStore(chroma, args.name, settings.embedding_model).delete()
            registry.forget(args.name)
            events.record_index_event("index_deleted", args.name)
            print(f"Deleted '{args.name}'.")
    except (RegistryError, ValueError) as exc:
        print(f"Error: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
