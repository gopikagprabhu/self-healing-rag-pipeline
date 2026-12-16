"""ChromaDB wrapper. One named collection = one version of the index."""

import logging
import re
from collections.abc import Sequence
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings

from shrag.models import Chunk, RetrievedChunk

logger = logging.getLogger(__name__)

_VALID_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{1,61}[A-Za-z0-9]$")
_BATCH = 500  # Chroma rejects very large single writes


def _client(path: Path) -> "chromadb.api.ClientAPI":
    path.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(
        path=str(path), settings=ChromaSettings(anonymized_telemetry=False)
    )


def list_indexes(path: Path) -> list[str]:
    """Names of all index versions stored at `path`."""
    return sorted(c.name for c in _client(path).list_collections())


class VectorStore:
    """Stores chunk vectors on disk and finds the nearest ones to a query vector."""

    def __init__(self, path: Path, name: str, embedding_model: str | None = None) -> None:
        if not _VALID_NAME.match(name):
            raise ValueError(
                f"invalid index name {name!r}: use 3-63 letters, digits, '.', '_' or '-'"
            )
        self.path = path
        self.name = name
        self._client = _client(path)
        metadata: dict[str, str] = {"hnsw:space": "cosine"}
        if embedding_model:
            metadata["embedding_model"] = embedding_model
        self._collection = self._client.get_or_create_collection(name, metadata=metadata)

        # Vectors from different models are not comparable: refuse to mix them.
        stored = (self._collection.metadata or {}).get("embedding_model")
        if embedding_model and stored and stored != embedding_model:
            raise ValueError(
                f"index {name!r} was built with {stored!r}, not {embedding_model!r}; "
                "rebuild it or use another index name"
            )

    def count(self) -> int:
        return self._collection.count()

    def add(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        """Insert chunks, or overwrite them if their IDs already exist."""
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        for start in range(0, len(chunks), _BATCH):
            part = chunks[start : start + _BATCH]
            self._collection.upsert(
                ids=[c.chunk_id for c in part],
                embeddings=[list(v) for v in vectors[start : start + _BATCH]],
                documents=[c.text for c in part],
                metadatas=[self._metadata(c) for c in part],
            )

    @staticmethod
    def _metadata(chunk: Chunk) -> dict[str, str | int]:
        meta: dict[str, str | int] = {
            "doc_id": chunk.doc_id,
            "source": chunk.source,
            "position": chunk.position,
        }
        if chunk.page is not None:  # Chroma does not accept None values
            meta["page"] = chunk.page
        return meta

    def query(self, vector: Sequence[float], k: int) -> list[RetrievedChunk]:
        """Return up to k nearest chunks, best first. Score is cosine similarity."""
        if k <= 0:
            raise ValueError("k must be positive")
        total = self.count()
        if total == 0:
            return []
        result = self._collection.query(
            query_embeddings=[list(vector)], n_results=min(k, total)
        )
        found: list[RetrievedChunk] = []
        for chunk_id, text, meta, distance in zip(
            result["ids"][0],
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0],
            strict=True,
        ):
            chunk = self._to_chunk(chunk_id, text, meta)
            found.append(RetrievedChunk(chunk=chunk, retrieval_score=1.0 - float(distance)))
        return found

    @staticmethod
    def _to_chunk(chunk_id: str, text: str, meta: dict) -> Chunk:
        return Chunk(
            chunk_id=chunk_id,
            doc_id=str(meta["doc_id"]),
            source=str(meta["source"]),
            text=text,
            position=int(meta["position"]),
            page=int(meta["page"]) if "page" in meta else None,
        )

    def all_chunks(self) -> list[Chunk]:
        """Every stored chunk in document order (used to build the keyword index)."""
        chunks: list[Chunk] = []
        while True:
            batch = self._collection.get(
                include=["documents", "metadatas"], limit=_BATCH, offset=len(chunks)
            )
            if not batch["ids"]:
                break
            for chunk_id, text, meta in zip(
                batch["ids"], batch["documents"], batch["metadatas"], strict=True
            ):
                chunks.append(self._to_chunk(chunk_id, text, meta))
        return sorted(chunks, key=lambda c: (c.doc_id, c.position))

    def delete(self) -> None:
        """Remove this index version from disk. The object is unusable afterwards."""
        self._client.delete_collection(self.name)
        logger.info("Deleted index %s", self.name)
