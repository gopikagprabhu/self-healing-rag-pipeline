import pytest

from conftest import FakeLLM
from shrag.models import Chunk, RetrievedChunk
from shrag.reranking.reranker import CrossEncoderReranker
from shrag.retrieval.query_expansion import QueryExpander


def hit(chunk_id: str, text: str, score: float = 0.5) -> RetrievedChunk:
    return RetrievedChunk(Chunk(chunk_id, "d", "a.txt", text, 0), score)


class FakeCrossEncoder:
    """Scores a pair by how many query words the passage shares."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def predict(self, pairs, **kwargs):
        self.calls.append(kwargs)
        return [float(len(set(q.lower().split()) & set(t.lower().split()))) for q, t in pairs]


def test_rerank_orders_by_score_and_keeps_both_scores() -> None:
    model = FakeCrossEncoder()
    reranker = CrossEncoderReranker("m", model=model)
    hits = [hit("a", "nothing here", 0.9), hit("b", "return items within 30 days", 0.4)]
    ranked = reranker.rerank("return items days", hits)
    assert [h.chunk.chunk_id for h in ranked] == ["b", "a"]
    assert ranked[0].rerank_score == 3.0 and ranked[0].retrieval_score == 0.4
    assert ranked[1].rerank_score == 0.0 and model.calls[0]["show_progress_bar"] is False


def test_rerank_ties_keep_original_order_and_empty_input() -> None:
    reranker = CrossEncoderReranker("m", model=FakeCrossEncoder())
    ranked = reranker.rerank("zzz", [hit("a", "x"), hit("b", "y"), hit("c", "z")])
    assert [h.chunk.chunk_id for h in ranked] == ["a", "b", "c"]
    assert reranker.rerank("q", []) == []


def test_expander_cleans_dedupes_and_caps() -> None:
    reply = '1. How long can I return items?\n- Return window length\n"How long can I return items?"\n\nhow many days to return items?\n* Days allowed for returns'
    expander = QueryExpander(FakeLLM(reply), n=2)
    assert expander.expand("How many days to return items?") == [
        "How many days to return items?",
        "How long can I return items?",
        "Return window length",
    ]


def test_expander_drops_garbage_and_passes_the_question() -> None:
    llm = FakeLLM("x" * 400 + "\nA short rewrite")
    assert QueryExpander(llm, n=3).expand("Original?") == ["Original?", "A short rewrite"]
    assert "Original?" in llm.calls[0][1]


def test_expander_falls_back_when_llm_is_down() -> None:
    class DownLLM:
        model_name = "down"

        def generate(self, system: str, user: str) -> str:
            raise RuntimeError("Cannot reach Ollama")

    assert QueryExpander(DownLLM()).expand("Original?") == ["Original?"]


def test_expander_rejects_bad_n() -> None:
    with pytest.raises(ValueError):
        QueryExpander(FakeLLM(), n=0)
