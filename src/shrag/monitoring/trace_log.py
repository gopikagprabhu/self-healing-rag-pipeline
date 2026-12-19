"""Append-only JSON Lines log of healing outcomes (one line per question)."""

import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from shrag.recovery.controller import HealedAnswer

logger = logging.getLogger(__name__)


class JsonlTraceLog:
    def __init__(self, path: Path) -> None:
        self.path = path

    def write(self, healed: HealedAnswer) -> None:
        record = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), **healed.to_record()}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    def read_all(self) -> list[dict[str, Any]]:
        """All records, oldest first. A damaged line is skipped, never fatal."""
        if not self.path.exists():
            return []
        records: list[dict[str, Any]] = []
        for number, line in enumerate(self.path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                logger.warning("Skipping damaged line %d in %s", number, self.path)
        return records
