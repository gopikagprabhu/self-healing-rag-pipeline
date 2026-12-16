"""The one thing every retriever must do. Lets us swap strategies without changing callers."""

from typing import Protocol

from shrag.models import RetrievedChunk


class Retriever(Protocol):
    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]: ...
