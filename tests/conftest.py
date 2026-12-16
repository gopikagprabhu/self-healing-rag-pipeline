import hashlib
import math
from collections.abc import Sequence

import pytest


class FakeEmbedder:
    """Deterministic stand-in for a real model: texts sharing words get similar vectors.

    Lets us test storage and retrieval logic without downloading anything.
    """

    model_name = "fake-embedder"
    DIM = 64

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.DIM
        for word in text.lower().split():
            slot = int(hashlib.md5(word.strip(".,?!").encode()).hexdigest(), 16) % self.DIM
            vector[slot] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


class FakeLLM:
    """A fake language model for testing without calling a real LLM."""

    def __init__(self, reply: str = "Test answer [1].") -> None:
        self.reply = reply
        self.calls: list[tuple[str, str]] = []

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt))
        return self.reply

@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()
