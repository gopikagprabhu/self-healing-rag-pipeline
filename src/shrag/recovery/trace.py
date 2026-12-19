"""A step-by-step record of what the controller saw, decided and did for one question."""

import logging
import time
from typing import Any

logger = logging.getLogger("shrag.recovery.trace")


class Trace:
    """Collects events (plain dicts, JSON-safe) and mirrors each one to the log."""

    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        self._start = time.perf_counter()

    def add(self, name: str, **data: Any) -> None:
        event = {"event": name, "t_ms": round((time.perf_counter() - self._start) * 1000, 1), **data}
        self.events.append(event)
        logger.info("healing %s %s", name, data)


def rounded(value: float | None) -> float | None:
    return None if value is None else round(value, 4)
