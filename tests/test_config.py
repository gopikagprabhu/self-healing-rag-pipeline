import pytest
from pydantic import ValidationError

from shrag.config import Settings


def test_defaults_are_consistent() -> None:
    settings = Settings(_env_file=None)
    assert settings.chunk_overlap < settings.chunk_size
    assert settings.rerank_top_n <= settings.top_k


def test_overlap_must_be_smaller_than_chunk() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, chunk_size=100, chunk_overlap=100)


def test_rerank_cannot_exceed_top_k() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, top_k=3, rerank_top_n=5)
