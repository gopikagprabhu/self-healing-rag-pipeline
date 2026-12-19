"""Print a health report from logs/monitoring.db (the same data the Phase 12 dashboard will show).

Usage:  python scripts/monitor_report.py [--window 50]
"""

import argparse

from shrag.config import get_settings
from shrag.monitoring.health import HealthPolicy, compute_health, degradation_reason
from shrag.monitoring.store import HealingStore
from shrag.retrieval.registry import IndexRegistry, RegistryError


def main() -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Show pipeline health.")
    parser.add_argument("--window", type=int, default=50)
    args = parser.parse_args()

    db = settings.log_dir / "monitoring.db"
    if not db.exists():
        print("No monitoring data yet. Ask some questions with scripts/ask_healing.py first.")
        return 0
    store = HealingStore(db)
    snap = compute_health(store.recent_questions(args.window))
    try:
        live = IndexRegistry(settings.index_dir / "registry.json").active_name()
    except RegistryError:
        live = "?"
    print(f"Live index: {live}")
    print(f"Last {snap.n} question(s): ok {snap.ok}, healed {snap.healed} ({snap.heal_rate:.0%}), "
          f"fallback {snap.fallback} ({snap.fallback_rate:.0%})")
    print(f"Latency: mean {snap.mean_total_ms:.0f} ms, p95 {snap.p95_total_ms:.0f} ms")
    print(f"Problems seen first: {snap.failure_counts or 'none'}")
    reason = degradation_reason(snap, HealthPolicy())
    print(f"Status: {'DEGRADED - ' + reason if reason else 'no sign of degradation (needs >= 20 questions to judge)'}")
    stats = store.attempt_stats()
    if stats:
        print("\nRecovery actions (tried / accepted / errors):")
        for action, s in stats.items():
            print(f"  {action:<22}{s['tried']:>4} / {s['accepted']:>3} / {s['errors']:>3}")
    events = store.index_events(5)
    if events:
        print("\nRecent index events:")
        for e in events:
            print(f"  {e['ts']}  {e['kind']:<20}{e['index_name']}  {e['detail']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
