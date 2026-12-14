"""Turn text into vectors (embeddings)."""

import logging
from collections.abc import Sequence
from typing import Protocol

logger = logging.getLogger(__name__)

# BGE models were trained so that SEARCH QUERIES start with this sentence,
# while the documents being searched do not.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder(Protocol):
    """What the rest of the pipeline needs from any embedding model."""

    model_name: str

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class SentenceEmbedder:
    """Embeddings from a sentence-transformers model, run locally.

    The model loads on first use, so importing this module stays fast.
    Vectors are normalised to length 1, so cosine similarity is a dot product.
    """

    def __init__(self, model_name: str, batch_size: int = 32) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = None  # loaded lazily
        self._query_prefix = BGE_QUERY_PREFIX if "bge" in model_name.lower() else ""

    def _load(self):  # noqa: ANN202 - third-party type, imported lazily
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading embedding model %s", self.model_name)
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def _encode(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = self._load().encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.tolist()

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed passages to be stored. An empty list gives an empty list."""
        return self._encode(texts) if texts else []

    def embed_query(self, text: str) -> list[float]:
        """Embed one search query (with the model's query prefix, if it has one)."""
        return self._encode([self._query_prefix + text])[0]

    @property
    def max_tokens(self) -> int:
        """Longest input the model reads; anything beyond is silently cut off."""
        return int(self._load().max_seq_length)

    def count_tokens(self, texts: Sequence[str]) -> list[int]:
        """Token count of each text, using the model's own tokenizer."""
        tokenizer = self._load().tokenizer
        return [len(ids) for ids in tokenizer(list(texts), truncation=False)["input_ids"]]
