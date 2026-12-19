"""Index version registry: which index is live, which were tried, and how to roll back.

The vector database holds the data; this small JSON file holds the DECISIONS. Promoting a
version is one atomic file write, so a crash can never leave the system half-switched,
and the previous version stays on disk so rollback is instant.
"""

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

STATUSES = ("candidate", "active", "retired", "rejected", "rolled_back")
DEFAULT_INDEX = "baseline"


class RegistryError(RuntimeError):
    """The registry file is damaged, or the requested operation is not possible."""


@dataclass
class IndexVersion:
    name: str
    chunk_size: int
    chunk_overlap: int
    embedding_model: str
    n_chunks: int
    status: str = "candidate"
    created: str = field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))
    metrics: dict[str, float] = field(default_factory=dict)  # dev-set results when evaluated
    note: str = ""

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}")


class IndexRegistry:
    def __init__(self, path: Path) -> None:
        self.path = path

    # ---------------------------------------------------------------- storage

    def _read(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"active": None, "history": [], "versions": {}}
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise RegistryError(f"{self.path} is damaged ({exc.msg}); fix or delete it") from exc

    def _write(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_suffix(".tmp")
        temp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        os.replace(temp, self.path)  # atomic: readers see the old file or the new one

    # ------------------------------------------------------------------ reads

    def active_name(self) -> str | None:
        return self._read()["active"]

    def get(self, name: str) -> IndexVersion | None:
        raw = self._read()["versions"].get(name)
        return IndexVersion(**raw) if raw else None

    def versions(self) -> list[IndexVersion]:
        found = [IndexVersion(**raw) for raw in self._read()["versions"].values()]
        return sorted(found, key=lambda v: (v.created, v.name))

    def history(self) -> list[str]:
        """Names that have been active, oldest first. The last one is live."""
        return list(self._read()["history"])

    # ----------------------------------------------------------------- writes

    def register(self, version: IndexVersion, overwrite: bool = False) -> None:
        data = self._read()
        if version.name in data["versions"] and not overwrite:
            raise RegistryError(f"index version {version.name!r} is already registered")
        if version.name == data["active"] and version.status != "active":
            raise RegistryError("cannot change the status of the active version this way")
        data["versions"][version.name] = asdict(version)
        self._write(data)

    def update(self, name: str, **changes: Any) -> None:
        data = self._read()
        if name not in data["versions"]:
            raise RegistryError(f"unknown index version {name!r}")
        if changes.get("status") is not None and changes["status"] not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}")
        if name == data["active"] and changes.get("status", "active") != "active":
            raise RegistryError("promote another version instead of retiring the active one")
        data["versions"][name].update(changes)
        self._write(data)

    def promote(self, name: str) -> None:
        """Make `name` the live index. The previous one is kept (as 'retired') for rollback."""
        data = self._read()
        if name not in data["versions"]:
            raise RegistryError(f"unknown index version {name!r}")
        if data["active"] == name:
            return
        if data["active"] is not None:
            data["versions"][data["active"]]["status"] = "retired"
        data["versions"][name]["status"] = "active"
        data["active"] = name
        data["history"].append(name)
        self._write(data)

    def rollback(self) -> str:
        """Return to the previously active version. Returns its name."""
        data = self._read()
        if len(data["history"]) < 2:
            raise RegistryError("nothing to roll back to: only one version has been active")
        current = data["history"].pop()
        previous = data["history"][-1]
        data["versions"][current]["status"] = "rolled_back"
        data["versions"][previous]["status"] = "active"
        data["active"] = previous
        self._write(data)
        return previous

    def forget(self, name: str) -> None:
        """Remove a non-active version from the registry (its data is deleted separately)."""
        data = self._read()
        if name == data["active"]:
            raise RegistryError("cannot forget the active version")
        data["versions"].pop(name, None)
        data["history"] = [n for n in data["history"] if n != name]
        self._write(data)

    def ensure_active(self, version: IndexVersion) -> None:
        """Adopt an index built before the registry existed, if nothing is active yet."""
        if self.active_name() is not None:
            return
        version.status = "candidate"
        self.register(version, overwrite=True)
        self.promote(version.name)


def resolve_index_name(requested: str | None, registry_path: Path) -> str:
    """The index a script should use: the one asked for, else the active one, else 'baseline'."""
    if requested:
        return requested
    try:
        return IndexRegistry(registry_path).active_name() or DEFAULT_INDEX
    except RegistryError:
        return DEFAULT_INDEX
