from pathlib import Path

import ollama
import pytest

from conftest import FakeLLM
from shrag.generation.answerer import BaselineRAG
from shrag.generation.llm import OllamaLLM
from shrag.generation.prompts import NOT_FOUND, build_user_prompt
from shrag.models import Chunk, RetrievedChunk
from shrag.retrieval.indexer import build_index
from shrag.retrieval.retriever import DenseRetriever
from shrag.retrieval.vector_store import VectorStore

TEXTS = {
    "python": ("Python is a programming language used for data science.", 4),
    "cats": ("Cats are small furry pets that purr and chase mice.", None),
    "rag": ("Retrieval augmented generation finds passages before answering.", None),
}


def make_rag(tmp_path: Path, embedder, llm, context_size: int = 2, populate: bool = True):
    store = VectorStore(tmp_path / "chroma", "gen-test", embedder.model_name)
    if populate:
        chunks = [Chunk(f"{n}-c0", n, f"{n}.txt", t, 0, p) for n, (t, p) in TEXTS.items()]
        build_index(chunks, embedder, store)
    return BaselineRAG(DenseRetriever(embedder, store), llm, top_k=3, context_size=context_size)


def test_prompt_numbers_sources_with_file_and_page() -> None:
    hit = RetrievedChunk(Chunk("c", "d", "a.pdf", "Some text.", 0, 7), 0.9)
    prompt = build_user_prompt("Why?", [hit])
    assert "[1] (file: a.pdf, page 7)\nSome text." in prompt
    assert prompt.rstrip().endswith("(with [n] citations):") and "QUESTION: Why?" in prompt


def test_answer_with_citation_maps_to_chunk(tmp_path: Path, embedder) -> None:
    llm = FakeLLM("Python is used for data science [1].")
    answer = make_rag(tmp_path, embedder, llm).ask("What language is used for data science?")
    assert answer.answerable and answer.invalid_citations == []
    assert [c.chunk.doc_id for c in answer.citations] == ["python"]
    assert len(answer.context) == 2 and len(answer.retrieved) == 3
    assert answer.retrieval_ms >= 0 and answer.generation_ms >= 0


def test_only_context_size_chunks_reach_the_llm(tmp_path: Path, embedder) -> None:
    llm = FakeLLM()
    make_rag(tmp_path, embedder, llm, context_size=1).ask("data science language")
    prompt = llm.calls[0][1]
    assert "[1]" in prompt and "[2]" not in prompt


def test_invented_citation_numbers_are_flagged(tmp_path: Path, embedder) -> None:
    llm = FakeLLM("Yes [1][5].")
    answer = make_rag(tmp_path, embedder, llm).ask("data science language")
    assert [c.number for c in answer.citations] == [1]
    assert answer.invalid_citations == [5]


def test_not_found_reply_is_marked_unanswerable(tmp_path: Path, embedder) -> None:
    answer = make_rag(tmp_path, embedder, FakeLLM(NOT_FOUND)).ask("capital of Mars")
    assert not answer.answerable and answer.citations == []


def test_empty_index_skips_the_llm(tmp_path: Path, embedder) -> None:
    llm = FakeLLM()
    answer = make_rag(tmp_path, embedder, llm, populate=False).ask("anything")
    assert llm.calls == [] and not answer.answerable and answer.text == NOT_FOUND


def test_blank_question_and_bad_settings(tmp_path: Path, embedder) -> None:
    rag = make_rag(tmp_path, embedder, FakeLLM())
    with pytest.raises(ValueError):
        rag.ask("  ")
    with pytest.raises(ValueError):
        BaselineRAG(rag.retriever, FakeLLM(), top_k=3, context_size=4)


class FakeOllamaClient:
    def __init__(self, replies: list) -> None:
        self.replies, self.calls = replies, []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return {"message": {"content": reply}}


def test_ollama_strips_think_blocks_and_sends_messages() -> None:
    client = FakeOllamaClient(["<think>hmm</think>The answer [1]."])
    llm = OllamaLLM("m", "http://x", client=client)
    assert llm.generate("sys", "usr") == "The answer [1]."
    call = client.calls[0]
    assert call["messages"][0] == {"role": "system", "content": "sys"}
    assert call["think"] is False and call["options"] == {"temperature": 0.0, "num_ctx": 8192}


def test_ollama_retries_without_think_for_models_that_lack_it() -> None:
    client = FakeOllamaClient([ollama.ResponseError("model does not support thinking"), "ok"])
    assert OllamaLLM("m", "http://x", client=client).generate("s", "u") == "ok"
    assert "think" not in client.calls[1]


def test_ollama_errors_become_readable() -> None:
    client = FakeOllamaClient([ollama.ResponseError("model 'm' not found")])
    with pytest.raises(RuntimeError, match="ollama pull m"):
        OllamaLLM("m", "http://x", client=client).generate("s", "u")
