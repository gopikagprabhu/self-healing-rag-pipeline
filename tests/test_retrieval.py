from pathlib import Path

import pytest

from shrag.models import Chunk
from shrag.retrieval.indexer import build_index, find_overlong_chunks
from shrag.retrieval.retriever import DenseRetriever
from shrag.retrieval.vector_store import VectorStore, list_indexes

TEXTS = {
    "cats": "Cats are small furry pets that purr and chase mice.",
    "python": "Python is a programming language used for data science.",
    "rag": "Retrieval augmented generation finds passages before answering.",
}


def make_chunks(page: int | None = 2) -> list[Chunk]:
    return [
        Chunk(f"{name}-c0000", name, f"{name}.txt", text, 0, page) for name, text in TEXTS.items()
    ]


@pytest.fixture
def store(tmp_path: Path, embedder) -> VectorStore:
    return VectorStore(tmp_path / "chroma", "test-index", embedder.model_name)


def test_roundtrip_preserves_metadata_and_scores(store, embedder) -> None:
    chunks = make_chunks()
    store.add(chunks, embedder.embed_documents([c.text for c in chunks]))
    (top, *_) = store.query(embedder.embed_query(TEXTS["rag"]), k=3)
    assert top.chunk == chunks[2]
    assert top.retrieval_score == pytest.approx(1.0, abs=1e-4)


def test_page_none_survives_roundtrip(store, embedder) -> None:
    chunks = make_chunks(page=None)
    store.add(chunks, embedder.embed_documents([c.text for c in chunks]))
    assert store.query(embedder.embed_query("cats"), k=1)[0].chunk.page is None


def test_results_are_ordered_best_first(store, embedder) -> None:
    chunks = make_chunks()
    store.add(chunks, embedder.embed_documents([c.text for c in chunks]))
    hits = store.query(embedder.embed_query("furry cats purr"), k=3)
    scores = [h.retrieval_score for h in hits]
    assert hits[0].chunk.doc_id == "cats"
    assert scores == sorted(scores, reverse=True)


def test_empty_index_and_oversized_k(store, embedder) -> None:
    assert store.query(embedder.embed_query("anything"), k=5) == []
    chunks = make_chunks()
    store.add(chunks, embedder.embed_documents([c.text for c in chunks]))
    assert len(store.query(embedder.embed_query("anything"), k=50)) == 3


def test_adding_same_chunks_twice_does_not_duplicate(store, embedder) -> None:
    chunks = make_chunks()
    vectors = embedder.embed_documents([c.text for c in chunks])
    store.add(chunks, vectors)
    store.add(chunks, vectors)
    assert store.count() == 3


def test_index_versions_are_isolated(tmp_path: Path, embedder) -> None:
    path = tmp_path / "chroma"
    a, b = VectorStore(path, "index-a"), VectorStore(path, "index-b")
    chunks = make_chunks()
    a.add(chunks, embedder.embed_documents([c.text for c in chunks]))
    assert (a.count(), b.count()) == (3, 0)
    assert list_indexes(path) == ["index-a", "index-b"]
    a.delete()
    assert list_indexes(path) == ["index-b"]


def test_index_persists_on_disk(tmp_path: Path, embedder) -> None:
    path = tmp_path / "chroma"
    chunks = make_chunks()
    VectorStore(path, "keep").add(chunks, embedder.embed_documents([c.text for c in chunks]))
    assert VectorStore(path, "keep").count() == 3


def test_mixing_embedding_models_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "chroma"
    VectorStore(path, "idx", "model-one")
    with pytest.raises(ValueError, match="model-one"):
        VectorStore(path, "idx", "model-two")


@pytest.mark.parametrize("name", ["", "ab", "bad name", "-start", "x" * 80])
def test_invalid_index_names(tmp_path: Path, name: str) -> None:
    with pytest.raises(ValueError):
        VectorStore(tmp_path / "chroma", name)


def test_length_mismatch_is_rejected(store) -> None:
    with pytest.raises(ValueError):
        store.add(make_chunks(), [[0.1, 0.2]])


def test_retriever_end_to_end(store, embedder) -> None:
    assert build_index(make_chunks(), embedder, store) == 3
    retriever = DenseRetriever(embedder, store)
    hits = retriever.retrieve("What language is used for data science?", k=2)
    assert len(hits) == 2 and hits[0].chunk.doc_id == "python"


def test_retriever_rejects_blank_query(store, embedder) -> None:
    with pytest.raises(ValueError):
        DenseRetriever(embedder, store).retrieve("   ", k=3)


def test_retriever_on_empty_index_returns_nothing(store, embedder) -> None:
    assert DenseRetriever(embedder, store).retrieve("cats", k=3) == []


def test_build_index_with_no_chunks(store, embedder) -> None:
    assert build_index([], embedder, store) == 0


def test_overlong_detection_skipped_without_tokenizer(embedder) -> None:
    assert find_overlong_chunks(make_chunks(), embedder) == []


def test_overlong_detection_with_token_counter() -> None:
    class Counter:
        model_name, max_tokens = "x", 5

        def count_tokens(self, texts):
            return [len(t.split()) for t in texts]

    short = Chunk("s", "d", "d.txt", "one two", 0)
    long = Chunk("l", "d", "d.txt", "a b c d e f g", 1)
    assert find_overlong_chunks([short, long], Counter()) == ["l"]
