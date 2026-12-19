import json
import sqlite3

import pytest

from shrag.chunking.splitter import chunk_documents
from shrag.evaluation.dataset import EvalCase
from shrag.models import Document, FailureType
from shrag.monitoring.health import HealthPolicy, HealthSnapshot, compute_health, degradation_reason
from shrag.monitoring.store import HealingStore
from shrag.recovery.index_optimizer import (
    DevScores, IndexOptimizer, OptimizerConfig, candidate_name, gate,
)
from shrag.retrieval.indexer import build_index
from shrag.retrieval.registry import IndexRegistry, IndexVersion, RegistryError, resolve_index_name
from shrag.retrieval.vector_store import VectorStore, list_indexes
from tests.test_recovery import build, dense_list

MODEL = "fake-embedder"

FACTS = [
    ("a.txt", "The refund window lasts thirty days after purchase.", "refund window lasts thirty days", "How long is the refund window?"),
    ("b.txt", "Support agents answer tickets within four business hours.", "answer tickets within four business hours", "How fast do support agents answer tickets?"),
    ("c.txt", "Backups are encrypted using AES with rotating keys.", "encrypted using AES with rotating keys", "How are backups encrypted?"),
]


def docs() -> list[Document]:
    return [Document(f"d{i}", src, text) for i, (src, text, _, _) in enumerate(FACTS)]


def cases(split: str = "dev") -> list[EvalCase]:
    return [EvalCase(f"q{i}", q, True, "x", src, (ev,), split) for i, (src, _, ev, q) in enumerate(FACTS)]


def v(name: str, size: int = 10, overlap: int = 0, **kw) -> IndexVersion:
    return IndexVersion(name, size, overlap, MODEL, 5, **kw)


# ------------------------------------------------------------------ registry

def test_registry_promote_and_rollback(tmp_path) -> None:
    reg = IndexRegistry(tmp_path / "registry.json")
    assert reg.active_name() is None
    reg.register(v("one"))
    reg.register(v("two"))
    reg.promote("one")
    reg.promote("two")
    assert reg.active_name() == "two" and reg.get("one").status == "retired"
    assert reg.rollback() == "one"
    assert reg.active_name() == "one" and reg.get("two").status == "rolled_back"
    with pytest.raises(RegistryError):
        reg.rollback()  # only one version left in history


def test_registry_rejects_duplicates_unknowns_and_damaged_files(tmp_path) -> None:
    path = tmp_path / "registry.json"
    reg = IndexRegistry(path)
    reg.register(v("one"))
    with pytest.raises(RegistryError):
        reg.register(v("one"))
    with pytest.raises(RegistryError):
        reg.promote("ghost")
    with pytest.raises(ValueError):
        v("bad", status="nonsense")
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(RegistryError, match="damaged"):
        reg.active_name()
    assert resolve_index_name(None, path) == "baseline"  # scripts never crash on a damaged file


def test_registry_protects_the_active_version(tmp_path) -> None:
    reg = IndexRegistry(tmp_path / "r.json")
    reg.register(v("one"))
    reg.promote("one")
    with pytest.raises(RegistryError):
        reg.update("one", status="rejected")
    with pytest.raises(RegistryError):
        reg.forget("one")


def test_resolve_index_name_prefers_request_then_active_then_baseline(tmp_path) -> None:
    path = tmp_path / "r.json"
    assert resolve_index_name(None, path) == "baseline"
    reg = IndexRegistry(path)
    reg.ensure_active(v("live"))
    assert resolve_index_name(None, path) == "live"
    assert resolve_index_name("other", path) == "other"
    reg.ensure_active(v("second"))  # already has an active version: no change
    assert reg.active_name() == "live"


def test_registry_write_is_atomic_json(tmp_path) -> None:
    reg = IndexRegistry(tmp_path / "r.json")
    reg.register(v("one"))
    assert json.loads((tmp_path / "r.json").read_text())["versions"]["one"]["chunk_size"] == 10
    assert not (tmp_path / "r.tmp").exists()


# --------------------------------------------------------------------- store

def test_store_records_questions_attempts_and_events(tmp_path) -> None:
    rag, _, _ = build(dense_list(0.4), scores={"c4": 3.0})
    healed = rag.ask("q")
    store = HealingStore(tmp_path / "m.db")
    qid = store.record_question(healed, "baseline")
    store.record_index_event("index_promoted", "s128-o20", previous="baseline")
    rows = store.recent_questions()
    assert rows[0]["id"] == qid and rows[0]["outcome"] == "healed" and rows[0]["index_name"] == "baseline"
    assert rows[0]["initial_failure"] == FailureType.POOR_RANKING.value
    assert store.attempt_stats() == {"rerank": {"tried": 1, "accepted": 1, "errors": 0}}
    assert store.index_events()[0]["detail"] == {"previous": "baseline"}
    assert sum(d["n"] for d in store.daily_outcomes()) == 1


def test_store_survives_reopening(tmp_path) -> None:
    rag, _, _ = build(dense_list(0.9))
    HealingStore(tmp_path / "m.db").record_question(rag.ask("q"), None)
    assert len(HealingStore(tmp_path / "m.db").recent_questions()) == 1


def test_store_turns_unserialisable_event_details_into_text(tmp_path) -> None:
    store = HealingStore(tmp_path / "m.db")
    store.record_index_event("kind", "n", path=tmp_path)
    assert store.index_events()[0]["detail"] == {"path": str(tmp_path)}


# -------------------------------------------------------------------- health

def row(outcome: str, ms: float = 100.0, failure: str = "none") -> dict:
    return {"outcome": outcome, "total_ms": ms, "initial_failure": failure}


def test_compute_health_counts_rates_and_latency() -> None:
    rows = [row("ok", 100)] * 6 + [row("healed", 200, "poor_ranking")] * 2 + [row("fallback", 400, "irrelevant_results")] * 2
    h = compute_health(rows)
    assert (h.n, h.ok, h.healed, h.fallback) == (10, 6, 2, 2)
    assert h.heal_rate == 0.2 and h.fallback_rate == 0.2
    assert h.failure_counts == {"irrelevant_results": 2, "poor_ranking": 2}
    assert h.mean_total_ms == 180.0 and h.p95_total_ms == 400.0
    assert compute_health([]).n == 0


def test_degradation_needs_enough_questions_and_a_breached_limit() -> None:
    policy = HealthPolicy(min_questions=10, max_fallback_rate=0.25, max_heal_rate=0.4)
    few = compute_health([row("fallback")] * 5)
    assert degradation_reason(few, policy) is None  # too little evidence
    fallbacks = compute_health([row("ok")] * 6 + [row("fallback")] * 4)
    assert "fallback rate 40%" in degradation_reason(fallbacks, policy)
    healed = compute_health([row("ok")] * 5 + [row("healed")] * 5)
    assert "needed healing" in degradation_reason(healed, policy)
    assert degradation_reason(compute_health([row("ok")] * 10), policy) is None


# ----------------------------------------------------------------- optimizer

def make_active(tmp_path, embedder, size=3, overlap=0):
    store = VectorStore(tmp_path / "chroma", "baseline", MODEL)
    n = build_index(chunk_documents(docs(), size, overlap), embedder, store)
    reg = IndexRegistry(tmp_path / "registry.json")
    reg.register(IndexVersion("baseline", size, overlap, MODEL, n))
    reg.promote("baseline")
    return reg


def optimizer(tmp_path, embedder, reg, candidates, dev=None, events=None, **cfg):
    config = OptimizerConfig(candidates=candidates, context_size=1, k_values=(1, 3), **cfg)
    sink = (lambda kind, name, **d: events.append((kind, name))) if events is not None else None
    return IndexOptimizer(reg, tmp_path / "chroma", embedder, MODEL, docs(), dev or cases(), config, on_event=sink)


def test_a_better_chunking_is_promoted_and_rollback_restores_the_old_one(tmp_path, embedder) -> None:
    reg = make_active(tmp_path, embedder)  # 3-word chunks can never hold a 4-word evidence phrase
    events: list = []
    report = optimizer(tmp_path, embedder, reg, ((40, 5), (6, 0)), events=events).run()
    assert report.baseline.n_failures == 3 and report.baseline.hit_at_context == 0.0
    assert report.status == "promoted" and report.promoted == "s40-o5"
    assert reg.active_name() == "s40-o5" and reg.get("baseline").status == "retired"
    assert reg.get("s40-o5").metrics["dev_hit_at_context"] == 1.0
    assert ("index_promoted", "s40-o5") in events
    assert "s40-o5" in list_indexes(tmp_path / "chroma") and "baseline" in list_indexes(tmp_path / "chroma")
    assert reg.rollback() == "baseline"


def test_losing_candidates_are_rejected_and_deleted(tmp_path, embedder) -> None:
    reg = make_active(tmp_path, embedder)
    optimizer(tmp_path, embedder, reg, ((40, 5), (30, 0))).run()
    names = list_indexes(tmp_path / "chroma")
    assert "s30-o0" not in names  # tied with the winner but not better: removed from disk
    assert reg.get("s30-o0").status == "rejected" or reg.active_name() == "s30-o0"


def test_no_promotion_when_nothing_beats_the_active_index(tmp_path, embedder) -> None:
    reg = make_active(tmp_path, embedder)
    report = optimizer(tmp_path, embedder, reg, ((4, 0), (3, 1))).run()
    assert report.status == "no_improvement" and reg.active_name() == "baseline"
    assert list_indexes(tmp_path / "chroma") == ["baseline"]
    assert all(reg.get(c.name).status == "rejected" for c in report.candidates)


def test_a_healthy_index_is_left_alone_unless_forced(tmp_path, embedder) -> None:
    reg = make_active(tmp_path, embedder, size=40, overlap=5)
    report = optimizer(tmp_path, embedder, reg, ((60, 5),)).run()
    assert report.status == "skipped" and report.baseline.n_failures == 0 and report.candidates == []
    forced = optimizer(tmp_path, embedder, reg, ((60, 5),)).run(force=True)
    assert len(forced.candidates) == 1 and reg.active_name() == "baseline"  # no gain -> no switch


def test_a_failing_candidate_does_not_stop_the_others(tmp_path, embedder) -> None:
    reg = make_active(tmp_path, embedder)
    opt = optimizer(tmp_path, embedder, reg, ((40, 5), (50, 5)))
    original = opt.embedder.embed_documents
    calls = {"n": 0}

    def flaky(texts):
        calls["n"] += 1
        if calls["n"] == 1:  # the first candidate's build
            raise RuntimeError("disk full")
        return original(texts)

    opt.embedder.embed_documents = flaky
    report = opt.run()
    broken = [c for c in report.candidates if c.error]
    assert len(broken) == 1 and "disk full" in broken[0].error
    assert report.status == "promoted"  # the other candidate still won
    assert report.promoted != broken[0].name


def test_already_tried_candidates_are_skipped(tmp_path, embedder) -> None:
    reg = make_active(tmp_path, embedder)
    optimizer(tmp_path, embedder, reg, ((4, 0),)).run()
    again = optimizer(tmp_path, embedder, reg, ((4, 0),)).run()
    assert again.candidates[0].reason.startswith("already tried")


def test_optimizer_refuses_test_split_and_missing_active(tmp_path, embedder) -> None:
    reg = make_active(tmp_path, embedder)
    with pytest.raises(ValueError, match="dev split"):
        optimizer(tmp_path, embedder, reg, ((40, 5),), dev=cases("test"))
    empty = IndexRegistry(tmp_path / "other.json")
    with pytest.raises(RegistryError, match="no active index"):
        optimizer(tmp_path, embedder, empty, ((40, 5),)).run()


def test_gate_requires_real_gain_and_bounded_mrr_loss() -> None:
    cfg = OptimizerConfig(candidates=((10, 0),), min_gain=0.05, max_mrr_drop=0.02)
    base = DevScores(0.5, 0.5, 10, 5)
    assert gate(base, DevScores(0.6, 0.5, 10, 4), cfg)[0]
    assert not gate(base, DevScores(0.5, 0.9, 10, 5), cfg)[0]  # no coverage gain
    assert not gate(base, DevScores(0.9, 0.4, 10, 1), cfg)[0]  # ranks answers worse
    small = DevScores(0.5, 0.5, 4, 2)  # one question = 0.25 > min_gain
    assert not gate(small, DevScores(0.5, 0.5, 4, 2), cfg)[0]
    assert candidate_name(128, 20) == "s128-o20"
    with pytest.raises(ValueError):
        OptimizerConfig(candidates=((10, 10),))
