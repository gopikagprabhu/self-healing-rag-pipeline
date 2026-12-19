import pytest
from fastapi.testclient import TestClient

from shrag.api.app import create_app
from shrag.api.service import HealingService, NotReadyError
from shrag.monitoring.store import HealingStore
from shrag.retrieval.registry import IndexRegistry, IndexVersion
from tests.test_recovery import build, dense_list


class Setup:
    def __init__(self, tmp_path, make_rag):
        self.registry = IndexRegistry(tmp_path / "registry.json")
        for name in ("one", "two"):
            self.registry.register(IndexVersion(name, 10, 0, "m", 5))
        self.registry.promote("one")
        self.store = HealingStore(tmp_path / "m.db")
        self.loaded: list[str] = []

        def factory(name):
            self.loaded.append(name)
            return make_rag(name)

        self.service = HealingService(tmp_path / "registry.json", self.store, None, factory)
        self.client = TestClient(create_app(self.service, self.store, tmp_path / "registry.json"))


@pytest.fixture
def healthy(tmp_path):
    return Setup(tmp_path, lambda name: build(dense_list(0.9))[0])


def test_health_is_instant_and_does_not_load_models(healthy) -> None:
    r = healthy.client.get("/health")
    assert r.json() == {"status": "ok", "live_index": "one"} and healthy.loaded == []


def test_ask_returns_answer_citations_and_index(healthy) -> None:
    r = healthy.client.post("/ask", json={"question": "q"})
    body = r.json()
    assert r.status_code == 200 and body["outcome"] == "ok" and body["index_name"] == "one"
    assert body["citations"][0]["chunk_id"] == "c0" and body["answerable"] is True
    assert body["closest_passages"] == [] and body["attempts"] == []


def test_a_healed_question_reports_what_the_controller_did(tmp_path) -> None:
    s = Setup(tmp_path, lambda n: build(dense_list(0.4), scores={"c4": 3.0})[0])
    body = s.client.post("/ask", json={"question": "q"}).json()
    assert body["outcome"] == "healed" and body["initial_failure"] == "poor_ranking"
    assert body["attempts"][0]["action"] == "rerank" and body["attempts"][0]["accepted"] is True


def test_a_fallback_returns_closest_passages_not_a_guess(tmp_path) -> None:
    s = Setup(tmp_path, lambda n: build(dense_list(0.4))[0])
    body = s.client.post("/ask", json={"question": "q"}).json()
    assert body["outcome"] == "fallback" and body["answerable"] is False
    assert [p["source"] for p in body["closest_passages"]] == ["a.txt", "a.txt"]


@pytest.mark.parametrize("payload", [{"question": ""}, {"question": "   "}, {}, {"question": "x" * 2001}])
def test_bad_questions_are_rejected_before_any_work(healthy, payload) -> None:
    assert healthy.client.post("/ask", json=payload).status_code == 422
    assert healthy.loaded == []


def test_pipeline_not_ready_gives_503_with_the_reason(tmp_path) -> None:
    def broken(name):
        raise NotReadyError("The reranker threshold is not calibrated.")

    s = Setup(tmp_path, broken)
    r = s.client.post("/ask", json={"question": "q"})
    assert r.status_code == 503 and "not calibrated" in r.json()["detail"]


def test_llm_failure_gives_502(tmp_path) -> None:
    class Down:
        def ask(self, question):
            raise RuntimeError("Ollama is not running")

    s = Setup(tmp_path, lambda n: Down())
    r = s.client.post("/ask", json={"question": "q"})
    assert r.status_code == 502 and "Ollama" in r.json()["detail"]
    assert s.store.recent_questions() == []  # nothing recorded for a question that got no answer


def test_pipeline_is_built_once_and_questions_are_recorded(healthy) -> None:
    for _ in range(3):
        healthy.client.post("/ask", json={"question": "q"})
    assert healthy.loaded == ["one"]
    rows = healthy.client.get("/monitor/questions?limit=2").json()
    assert len(rows) == 2 and rows[0]["index_name"] == "one"
    assert healthy.client.get("/monitor/summary").json()["n"] == 3


def test_promotion_and_rollback_take_effect_without_a_restart(healthy) -> None:
    healthy.client.post("/ask", json={"question": "q"})
    healthy.registry.promote("two")
    assert healthy.client.post("/ask", json={"question": "q"}).json()["index_name"] == "two"
    healthy.registry.rollback()
    assert healthy.client.post("/ask", json={"question": "q"}).json()["index_name"] == "one"
    assert healthy.loaded == ["one", "two", "one"]


def test_a_failed_reload_keeps_serving_the_old_index(tmp_path) -> None:
    def make(name):
        if name == "two":
            raise NotReadyError("index 'two' is empty")
        return build(dense_list(0.9))[0]

    s = Setup(tmp_path, make)
    assert s.client.post("/ask", json={"question": "q"}).status_code == 200
    s.registry.promote("two")
    assert s.client.post("/ask", json={"question": "q"}).status_code == 503
    s.registry.rollback()
    assert s.client.post("/ask", json={"question": "q"}).json()["index_name"] == "one"


def test_monitoring_endpoints(healthy) -> None:
    healthy.client.post("/ask", json={"question": "q"})
    healthy.store.record_index_event("index_promoted", "two", previous="one")
    summary = healthy.client.get("/monitor/summary").json()
    assert summary["ok"] == 1 and summary["degraded_reason"] is None
    assert healthy.client.get("/monitor/actions").json() == {}
    assert healthy.client.get("/monitor/events").json()[0]["detail"] == {"previous": "one"}
    indexes = healthy.client.get("/monitor/indexes").json()
    assert indexes["active"] == "one" and {v["name"] for v in indexes["versions"]} == {"one", "two"}
    assert healthy.client.get("/monitor/summary?window=0").status_code == 422


def test_logging_failure_does_not_lose_the_answer(healthy, monkeypatch) -> None:
    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(healthy.store, "record_question", boom)
    assert healthy.client.post("/ask", json={"question": "q"}).status_code == 200
