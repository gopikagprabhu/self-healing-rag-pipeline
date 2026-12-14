"""Semantic (dense) retrieval: find the chunks closest in meaning to a query."""

import logging

from shrag.embeddings.encoder import Embedder
from shrag.models import RetrievedChunk
from shrag.retrieval.vector_store import VectorStore

logger = logging.getLogger(__name__)


class DenseRetriever:
    """Embeds a query and asks the vector store for its nearest chunks."""

    def __init__(self, embedder: Embedder, store: VectorStore) -> None:
        self.embedder = embedder
        self.store = store

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        """Return up to k chunks, best first. An empty index returns []."""
        if not query.strip():
            raise ValueError("query must not be empty")
        results = self.store.query(self.embedder.embed_query(query.strip()), k)
        logger.debug("Query %r -> %d result(s)", query, len(results))
        return results
