"""Re-score retrieved chunks with a cross-encoder.

Why: the embedding model scores query and chunk SEPARATELY (fast, approximate). A
cross-encoder reads query and chunk TOGETHER (slower, much more precise), so we
use it only on the few dozen candidates the first search returned.
"""

import logging
from collections.abc import Sequence
from typing import Any, Protocol

from shrag.models import RetrievedChunk

logger = logging.getLogger(__name__)


class Reranker(Protocol):
    model_name: str

    def rerank(self, query: str, hits: Sequence[RetrievedChunk]) -> list[RetrievedChunk]: ...


class CrossEncoderReranker:
    """Local cross-encoder from sentence-transformers. Loads on first use.

    Scores are only meaningful relative to each other and to a threshold you
    calibrate on your own data (their scale depends on the model).
    """

    def __init__(self, model_name: str, batch_size: int = 16, model: Any = None) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = model  # injectable for tests

    def _load(self) -> Any:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            logger.info("Loading reranker %s", self.model_name)
            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(self, query: str, hits: Sequence[RetrievedChunk]) -> list[RetrievedChunk]:
        """Return the same chunks ordered best first, with `rerank_score` filled in.

        The first-stage `retrieval_score` is kept, so later steps can compare both rankings.
        """
        if not hits:
            return []
        scores = self._load().predict(
            [(query, h.chunk.text) for h in hits],
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        scored = [
            RetrievedChunk(h.chunk, h.retrieval_score, float(s))
            for h, s in zip(hits, scores, strict=True)
        ]
        return sorted(scored, key=lambda h: h.rerank_score, reverse=True)  # stable on ties
