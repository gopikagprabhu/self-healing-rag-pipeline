"""Checks the REAL cross-encoder. Needs internet once (model download), so it is opt-in.

PowerShell:  $env:RUN_MODEL_TESTS = "1"; pytest tests/test_reranker_real.py -v
"""

import os

import pytest

from shrag.config import get_settings
from shrag.models import Chunk, RetrievedChunk
from shrag.reranking.reranker import CrossEncoderReranker

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_MODEL_TESTS") != "1", reason="set RUN_MODEL_TESTS=1 to run"
)


def test_real_reranker_puts_the_answering_chunk_first() -> None:
    texts = {
        "stocks": "Stock markets fell sharply on Monday after the announcement.",
        "returns": "Customers may return items within 30 days of delivery for a full refund.",
        "cats": "Cats purr when they are content.",
    }
    hits = [RetrievedChunk(Chunk(k, "d", "a.txt", v, 0), 0.5) for k, v in texts.items()]
    ranked = CrossEncoderReranker(get_settings().reranker_model).rerank(
        "How many days do I have to return an item?", hits
    )
    assert ranked[0].chunk.chunk_id == "returns"
    assert ranked[0].rerank_score > ranked[-1].rerank_score
