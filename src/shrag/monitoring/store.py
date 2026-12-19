"""SQLite store for monitoring: every healed question, every action, every index decision.

Connections are short-lived (one per call), so the API and the dashboard can read while a
script writes. WAL mode lets readers and a writer work at the same time.
"""

import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from shrag.recovery.controller import HealedAnswer

_SCHEMA = """
CREATE TABLE IF NOT EXISTS questions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    index_name TEXT,
    question TEXT NOT NULL,
    outcome TEXT NOT NULL,
    initial_failure TEXT NOT NULL,
    final_failure TEXT NOT NULL,
    answerable INTEGER NOT NULL,
    retrieval_ms REAL,
    generation_ms REAL,
    total_ms REAL,
    n_attempts INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    question_id INTEGER NOT NULL REFERENCES questions(id),
    action TEXT NOT NULL,
    accepted INTEGER NOT NULL,
    quality_before REAL,
    quality_after REAL,
    reason TEXT,
    error TEXT
);
CREATE TABLE IF NOT EXISTS index_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    kind TEXT NOT NULL,
    index_name TEXT,
    detail TEXT NOT NULL
);
"""


class HealingStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(_SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.path, timeout=10)) as conn:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys=ON")
            with conn:  # commit on success, roll back on error
                yield conn

    @staticmethod
    def _now() -> str:
        return datetime.now(UTC).isoformat(timespec="seconds")

    # ----------------------------------------------------------------- writes

    def record_question(self, healed: HealedAnswer, index_name: str | None) -> int:
        a = healed.answer
        with self._connect() as conn:
            cursor = conn.execute(
                "INSERT INTO questions (ts, index_name, question, outcome, initial_failure, final_failure,"
                " answerable, retrieval_ms, generation_ms, total_ms, n_attempts) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (self._now(), index_name, a.question, healed.outcome, healed.initial_failure.value,
                 healed.final_failure.value, int(a.answerable), a.retrieval_ms, a.generation_ms,
                 healed.total_ms, len(healed.attempts)),
            )
            question_id = int(cursor.lastrowid)
            conn.executemany(
                "INSERT INTO attempts (question_id, action, accepted, quality_before, quality_after, reason, error)"
                " VALUES (?,?,?,?,?,?,?)",
                [(question_id, t.action, int(t.accepted), t.quality_before, t.quality_after, t.reason, t.error)
                 for t in healed.attempts],
            )
        return question_id

    def record_index_event(self, kind: str, index_name: str | None, **detail: Any) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO index_events (ts, kind, index_name, detail) VALUES (?,?,?,?)",
                (self._now(), kind, index_name, json.dumps(detail, ensure_ascii=False, default=str)),
            )

    # ------------------------------------------------------------------ reads

    def recent_questions(self, limit: int = 50) -> list[dict[str, Any]]:
        """Newest first."""
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM questions ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    def attempt_stats(self) -> dict[str, dict[str, int]]:
        """Per recovery action: how often it was tried and how often it was accepted."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT action, COUNT(*) AS tried, SUM(accepted) AS accepted, SUM(error IS NOT NULL) AS errors"
                " FROM attempts GROUP BY action ORDER BY action"
            ).fetchall()
        return {r["action"]: {"tried": r["tried"], "accepted": r["accepted"] or 0, "errors": r["errors"] or 0}
                for r in rows}

    def daily_outcomes(self) -> list[dict[str, Any]]:
        """Questions per day and outcome (for the dashboard's trend chart)."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT substr(ts, 1, 10) AS day, outcome, COUNT(*) AS n FROM questions"
                " GROUP BY day, outcome ORDER BY day, outcome"
            ).fetchall()
        return [dict(r) for r in rows]

    def index_events(self, limit: int = 50) -> list[dict[str, Any]]:
        """Newest first, with `detail` decoded."""
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM index_events ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [{**dict(r), "detail": json.loads(r["detail"])} for r in rows]
