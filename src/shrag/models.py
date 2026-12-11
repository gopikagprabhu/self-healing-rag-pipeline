"""Data objects passed between modules (the pipeline's contracts)."""

from dataclasses import dataclass, field
from enum import Enum


@dataclass(frozen=True)
class Document:
    """Text from one source file, or one page of a PDF."""

    doc_id: str
    source: str
    text: str
    page: int | None = None


@dataclass(frozen=True)
class Chunk:
    """A passage cut from a Document."""

    chunk_id: str
    doc_id: str
    source: str
    text: str
    position: int
    page: int | None = None


@dataclass(frozen=True)
class RetrievedChunk:
    """A chunk plus the scores it received for one query."""

    chunk: Chunk
    retrieval_score: float
    rerank_score: float | None = None


class FailureType(str, Enum):
    """Retrieval problems the detector can report."""

    NONE = "none"
    EMPTY_RETRIEVAL = "empty_retrieval"
    LOW_RELEVANCE = "low_relevance"
    POOR_RANKING = "poor_ranking"
    MISSING_CONTEXT = "missing_context"
    IRRELEVANT_RESULTS = "irrelevant_results"


@dataclass(frozen=True)
class Diagnosis:
    """The detector's verdict on one retrieval attempt."""

    failure: FailureType
    reason: str
    signals: dict[str, float] = field(default_factory=dict)
