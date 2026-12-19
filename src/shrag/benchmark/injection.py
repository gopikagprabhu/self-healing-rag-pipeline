"""Deliberate failures for the dense (first-stage) retriever.

Real failures are rare in a small corpus, so a fair test of "does healing help?" has to create
them. Each wrapper breaks only the FIRST stage; the keyword search, the reranker and the LLM
stay intact, so the self-healing system has working tools to recover with. The baseline gets the
same broken retriever and has nothing else to fall back on.

All corruption is deterministic (seeded by the query), so a run can be repeated exactly.
"""

import random
from collections.abc import Callable

from shrag.models import RetrievedChunk
from shrag.retrieval.base import Retriever


class RankScrambler:
    """Returns the right candidates in a random order (a ranking failure)."""

    def __init__(self, inner: Retriever, seed: int = 0) -> None:
        self.inner, self.seed = inner, seed

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        hits = self.inner.retrieve(query, k)
        random.Random(f"{self.seed}:{query}").shuffle(hits)
        return hits


class TopDropper:
    """Hides the n best results (a recall failure: the answer is not among the candidates)."""

    def __init__(self, inner: Retriever, n: int = 3) -> None:
        if n <= 0:
            raise ValueError("n must be positive")
        self.inner, self.n = inner, n

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        return self.inner.retrieve(query, k + self.n)[self.n :]


def add_typos(text: str, rate: float, rng: random.Random) -> str:
    """Swap two neighbouring inner letters in some words of 4+ letters."""
    words = []
    for word in text.split():
        if len(word) >= 4 and word.isalpha() and rng.random() < rate:
            i = rng.randrange(1, len(word) - 2)
            word = word[:i] + word[i + 1] + word[i] + word[i + 2 :]
        words.append(word)
    return " ".join(words)


class QueryTypos:
    """Searches with a misspelled query (the user typed badly)."""

    def __init__(self, inner: Retriever, rate: float = 0.5, seed: int = 0) -> None:
        if not 0 < rate <= 1:
            raise ValueError("rate must be in (0, 1]")
        self.inner, self.rate, self.seed = inner, rate, seed

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        rng = random.Random(f"{self.seed}:{query}")
        return self.inner.retrieve(add_typos(query, self.rate, rng) or query, k)


# condition name -> how to wrap the dense retriever
CONDITIONS: dict[str, Callable[[Retriever], Retriever]] = {
    "clean": lambda r: r,
    "scrambled": lambda r: RankScrambler(r),
    "dropped_top3": lambda r: TopDropper(r, 3),
    "typos": lambda r: QueryTypos(r),
}
