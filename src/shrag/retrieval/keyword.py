"""Keyword search (BM25). Finds exact terms like error codes that embeddings can blur."""

import logging
import re
from collections.abc import Sequence

from rank_bm25 import BM25Okapi

from shrag.models import Chunk, RetrievedChunk

logger = logging.getLogger(__name__)

_COMPOUND = re.compile(r"[a-z0-9]+(?:[-_./][a-z0-9]+)+")
_WORD = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lower-case words. A code like "E-4012" yields "e-4012" AND its parts "e", "4012"."""
    lowered = text.lower()
    return _WORD.findall(lowered) + _COMPOUND.findall(lowered)


class BM25Retriever:
    """In-memory BM25 over a list of chunks (rebuilt whenever the chunks change)."""

    def __init__(self, chunks: Sequence[Chunk]) -> None:
        self._chunks = list(chunks)
        self._bm25 = BM25Okapi([tokenize(c.text) for c in self._chunks]) if chunks else None

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        """Best-matching chunks first. Chunks sharing no word with the query are left out."""
        if k <= 0:
            raise ValueError("k must be positive")
        tokens = tokenize(query)
        if self._bm25 is None or not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [RetrievedChunk(self._chunks[i], float(scores[i])) for i in order if scores[i] > 0]
