"""FastAPI application: ask questions, read monitoring data.

Deliberately read-only apart from /ask: promoting or rolling back an index stays a command-line
action (scripts/manage_index.py), because this API has no authentication. Run it on localhost.
"""

from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field, field_validator

from shrag.api.service import HealingService, NotReadyError
from shrag.monitoring.health import HealthPolicy, compute_health, degradation_reason
from shrag.monitoring.store import HealingStore
from shrag.recovery.controller import HealedAnswer
from shrag.retrieval.registry import IndexRegistry, RegistryError


class AskRequest(BaseModel):
    question: str = Field(max_length=2000)

    @field_validator("question")
    @classmethod
    def not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question must not be empty")
        return value


class CitationOut(BaseModel):
    number: int
    source: str
    page: int | None
    chunk_id: str


class PassageOut(BaseModel):
    source: str
    text: str


class AskResponse(BaseModel):
    answer: str
    outcome: str  # ok | healed | fallback
    answerable: bool
    initial_failure: str
    final_failure: str
    index_name: str
    total_ms: float
    citations: list[CitationOut]
    closest_passages: list[PassageOut]  # only filled on fallback; low confidence
    attempts: list[dict[str, Any]]


def to_response(healed: HealedAnswer, index_name: str) -> AskResponse:
    a = healed.answer
    return AskResponse(
        answer=a.text,
        outcome=healed.outcome,
        answerable=a.answerable,
        initial_failure=healed.initial_failure.value,
        final_failure=healed.final_failure.value,
        index_name=index_name,
        total_ms=round(healed.total_ms, 1),
        citations=[CitationOut(number=c.number, source=c.chunk.source, page=c.chunk.page,
                               chunk_id=c.chunk.chunk_id) for c in a.citations],
        closest_passages=[PassageOut(source=h.chunk.source, text=h.chunk.text[:300])
                          for h in healed.fallback_sources],
        attempts=[asdict(t) for t in healed.attempts],
    )


def create_app(service: HealingService, store: HealingStore, registry_path: Path) -> FastAPI:
    app = FastAPI(title="Self-healing RAG", version="0.1.0")
    registry = IndexRegistry(registry_path)

    @app.get("/health")
    def health() -> dict[str, Any]:
        """Liveness only: never loads models, so it answers instantly."""
        return {"status": "ok", "live_index": service.live_index()}

    # A plain `def` endpoint runs in a worker thread, so a slow LLM call does not freeze the server.
    @app.post("/ask", response_model=AskResponse)
    def ask(request: AskRequest) -> AskResponse:
        try:
            healed, name = service.ask(request.question)
        except NotReadyError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except RuntimeError as exc:  # e.g. Ollama not running
            raise HTTPException(status_code=502, detail=f"Language model problem: {exc}") from exc
        return to_response(healed, name)

    @app.get("/monitor/summary")
    def summary(window: int = Query(50, ge=1, le=1000)) -> dict[str, Any]:
        snap = compute_health(store.recent_questions(window))
        return {**asdict(snap), "degraded_reason": degradation_reason(snap, HealthPolicy())}

    @app.get("/monitor/questions")
    def questions(limit: int = Query(50, ge=1, le=500)) -> list[dict[str, Any]]:
        return store.recent_questions(limit)

    @app.get("/monitor/actions")
    def actions() -> dict[str, dict[str, int]]:
        return store.attempt_stats()

    @app.get("/monitor/events")
    def events(limit: int = Query(50, ge=1, le=500)) -> list[dict[str, Any]]:
        return store.index_events(limit)

    @app.get("/monitor/indexes")
    def indexes() -> dict[str, Any]:
        try:
            return {"active": registry.active_name(), "versions": [asdict(v) for v in registry.versions()]}
        except RegistryError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    return app


def create_default_app() -> FastAPI:
    """Entry point for uvicorn: builds everything from the project settings."""
    from shrag.api.service import build_healing_rag
    from shrag.config import get_settings
    from shrag.monitoring.trace_log import JsonlTraceLog

    settings = get_settings()
    store = HealingStore(settings.log_dir / "monitoring.db")
    registry_path = settings.index_dir / "registry.json"
    service = HealingService(
        registry_path, store, JsonlTraceLog(settings.log_dir / "healing_traces.jsonl"),
        lambda name: build_healing_rag(settings, name),
    )
    return create_app(service, store, registry_path)
