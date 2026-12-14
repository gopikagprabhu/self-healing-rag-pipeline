"""Build an index: chunks -> vectors -> vector store."""

import logging
from collections.abc import Sequence

from shrag.embeddings.encoder import Embedder
from shrag.models import Chunk
from shrag.retrieval.vector_store import VectorStore

logger = logging.getLogger(__name__)


def find_overlong_chunks(chunks: Sequence[Chunk], embedder: Embedder) -> list[str]:
    """IDs of chunks longer than the model can read (it would silently cut them).

    Returns an empty list for embedders that cannot count tokens.
    """
    count_tokens = getattr(embedder, "count_tokens", None)
    max_tokens = getattr(embedder, "max_tokens", None)
    if count_tokens is None or max_tokens is None or not chunks:
        return []
    counts = count_tokens([c.text for c in chunks])
    return [c.chunk_id for c, n in zip(chunks, counts, strict=True) if n > max_tokens]


def build_index(
    chunks: Sequence[Chunk], embedder: Embedder, store: VectorStore, batch_size: int = 64
) -> int:
    """Embed chunks in batches and store them. Returns how many were stored."""
    if not chunks:
        logger.warning("No chunks to index")
        return 0
    overlong = find_overlong_chunks(chunks, embedder)
    if overlong:
        logger.warning(
            "%d chunk(s) exceed the model's token limit and will be truncated "
            "(lower CHUNK_SIZE), e.g. %s", len(overlong), overlong[0],
        )
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        store.add(batch, embedder.embed_documents([c.text for c in batch]))
    logger.info("Index %s now holds %d chunks", store.name, store.count())
    return len(chunks)
