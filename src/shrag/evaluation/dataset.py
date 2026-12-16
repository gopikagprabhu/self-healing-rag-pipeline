"""Evaluation dataset: load, validate and split labelled questions.

Relevance is labelled by WHAT THE TEXT SAYS, not by chunk ID: each answerable
question names a source file and short evidence phrases copied from it. A chunk
counts as relevant if it comes from that file and contains a phrase. Because
chunk IDs change whenever we re-chunk, labelling by ID would break recovery tests.
"""

import hashlib
import json
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from shrag.models import Document

SPLITS = ("dev", "test")
_ALLOWED_KEYS = {"id", "question", "answerable", "expected_answer", "source", "evidence", "split"}


class DatasetError(ValueError):
    """The dataset file has problems. The message lists all of them."""


@dataclass(frozen=True)
class EvalCase:
    case_id: str
    question: str
    answerable: bool
    expected_answer: str = ""
    source: str | None = None
    evidence: tuple[str, ...] = ()
    split: str = "dev"


def normalize(text: str) -> str:
    """Lower-case and collapse whitespace so matching ignores layout differences."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _text(data: dict, key: str, required: bool = True) -> str:
    value = data.get(key, "")
    if not isinstance(value, str):
        raise ValueError(f"'{key}' must be text")
    value = value.strip()
    if required and not value:
        raise ValueError(f"'{key}' is required")
    return value


def _evidence(data: dict) -> tuple[str, ...]:
    raw = data.get("evidence", [])
    items = [raw] if isinstance(raw, str) else raw
    if not isinstance(items, list) or not all(isinstance(i, str) for i in items):
        raise ValueError("'evidence' must be a phrase or a list of phrases")
    return tuple(i.strip() for i in items if i.strip())


def _parse_line(line: str) -> EvalCase:
    try:
        data = json.loads(line)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON ({exc.msg})") from exc
    if not isinstance(data, dict):
        raise ValueError("each line must be a JSON object")
    unknown = set(data) - _ALLOWED_KEYS
    if unknown:
        raise ValueError(f"unknown field(s) {sorted(unknown)}; allowed: {sorted(_ALLOWED_KEYS)}")

    answerable = data.get("answerable", True)
    if not isinstance(answerable, bool):
        raise ValueError("'answerable' must be true or false")
    split = _text(data, "split", required=False) or "dev"
    if split not in SPLITS:
        raise ValueError(f"'split' must be one of {SPLITS}")

    source = _text(data, "source", required=False).replace("\\", "/") or None
    evidence = _evidence(data)
    expected = _text(data, "expected_answer", required=answerable)
    if answerable and (source is None or not evidence):
        raise ValueError("answerable questions need 'source' and 'evidence'")
    if not answerable and (source or evidence):
        raise ValueError("unanswerable questions must not have 'source' or 'evidence'")
    return EvalCase(
        case_id=_text(data, "id"), question=_text(data, "question"), answerable=answerable,
        expected_answer=expected, source=source, evidence=evidence, split=split,
    )


def parse_cases(lines: Iterable[str]) -> tuple[list[EvalCase], list[str]]:
    """Parse JSONL lines. Blank lines and lines starting with '#' are skipped."""
    cases: list[EvalCase] = []
    errors: list[str] = []
    seen: set[str] = set()
    for number, raw in enumerate(lines, start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        try:
            case = _parse_line(line)
        except ValueError as exc:
            errors.append(f"line {number}: {exc}")
            continue
        if case.case_id in seen:
            errors.append(f"line {number}: duplicate id {case.case_id!r}")
            continue
        seen.add(case.case_id)
        cases.append(case)
    return cases, errors


def load_dataset(path: Path) -> list[EvalCase]:
    """Read a JSONL dataset. Raises DatasetError listing every problem found."""
    cases, errors = parse_cases(path.read_text(encoding="utf-8-sig").splitlines())
    if not errors and not cases:
        errors.append("the dataset contains no questions")
    if errors:
        raise DatasetError("\n".join(errors))
    return cases


def validate_against_corpus(cases: Sequence[EvalCase], documents: Sequence[Document]) -> list[str]:
    """Check each label against the real documents. Catches typos before they skew results."""
    texts: dict[str, list[str]] = {}
    for doc in documents:
        texts.setdefault(doc.source, []).append(normalize(doc.text))

    problems: list[str] = []
    for case in cases:
        if not case.answerable:
            continue
        pages = texts.get(case.source or "")
        if pages is None:
            known = ", ".join(sorted(texts)[:5]) or "none"
            problems.append(f"{case.case_id}: source {case.source!r} not found (known: {known})")
            continue
        for phrase in case.evidence:
            if not any(normalize(phrase) in page for page in pages):
                problems.append(f"{case.case_id}: evidence {phrase!r} not found in {case.source}")
    return problems


def select_split(cases: Sequence[EvalCase], split: str) -> list[EvalCase]:
    """'dev', 'test' or 'all'."""
    if split == "all":
        return list(cases)
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS + ('all',)}")
    return [c for c in cases if c.split == split]


def dataset_fingerprint(path: Path) -> str:
    """Short hash of the file, stored in reports so results can be tied to a dataset version."""
    return hashlib.sha1(path.read_bytes()).hexdigest()[:12]
