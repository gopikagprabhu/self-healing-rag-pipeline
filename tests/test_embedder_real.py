"""Checks the REAL embedding model. Needs internet once (model download), so it is opt-in.

PowerShell:  $env:RUN_MODEL_TESTS = "1"; pytest tests/test_embedder_real.py -v
"""

import math
import os

import pytest

from shrag.config import get_settings
from shrag.embeddings.encoder import SentenceEmbedder

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_MODEL_TESTS") != "1", reason="set RUN_MODEL_TESTS=1 to run"
)


@pytest.fixture(scope="module")
def real() -> SentenceEmbedder:
    return SentenceEmbedder(get_settings().embedding_model)


def test_vectors_are_normalised(real: SentenceEmbedder) -> None:
    (vector,) = real.embed_documents(["hello world"])
    assert len(vector) > 100
    assert math.sqrt(sum(v * v for v in vector)) == pytest.approx(1.0, abs=1e-3)


def test_related_passage_scores_higher(real: SentenceEmbedder) -> None:
    docs = ["Cats purr and chase mice.", "Stock markets fell sharply on Monday."]
    doc_vectors = real.embed_documents(docs)
    query = real.embed_query("Which animal chases mice?")
    scores = [sum(a * b for a, b in zip(query, d, strict=True)) for d in doc_vectors]
    assert scores[0] > scores[1]


def test_token_counting(real: SentenceEmbedder) -> None:
    (count,) = real.count_tokens(["a short sentence"])
    assert 3 <= count <= 10 and real.max_tokens >= 256
