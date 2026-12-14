from pathlib import Path

import pytest

from shrag.chunking.splitter import chunk_document, chunk_documents, count_words
from shrag.ingestion.pipeline import load_directory
from shrag.models import Document


def sentence(i: int) -> str:
    """A sentence of exactly 5 words."""
    return f"Word{i} alpha beta gamma delta."


def paragraph(start: int, n: int = 4) -> str:
    """A paragraph of n sentences (5 words each)."""
    return " ".join(sentence(i) for i in range(start, start + n))


def make_doc(text: str, doc_id: str = "doc1", page: int | None = None) -> Document:
    return Document(doc_id=doc_id, source="notes/a.txt", text=text, page=page)


def test_normal_document_respects_size_and_keeps_all_text() -> None:
    text = paragraph(0, 20)  # 100 words, one paragraph
    chunks = chunk_document(make_doc(text), chunk_size=30, chunk_overlap=0)
    assert len(chunks) == 4
    assert all(count_words(c.text) <= 30 for c in chunks)
    assert " ".join(c.text for c in chunks) == text


def test_short_document_is_one_chunk() -> None:
    chunks = chunk_document(make_doc("Just one short note."), 256, 40)
    assert [c.text for c in chunks] == ["Just one short note."]
    assert chunks[0].position == 0


@pytest.mark.parametrize("text", ["", "   \n\n  \t "])
def test_empty_documents_give_no_chunks(text: str) -> None:
    assert chunk_document(make_doc(text), 256, 40) == []


def test_overlap_repeats_whole_trailing_sentences() -> None:
    sentences = [sentence(i) for i in range(20)]
    chunks = chunk_document(make_doc(" ".join(sentences)), chunk_size=30, chunk_overlap=10)
    assert len(chunks) > 2
    for before, after in zip(chunks, chunks[1:], strict=False):
        assert all(count_words(c.text) <= 30 for c in (before, after))
        # The last two sentences (10 words) of one chunk open the next chunk.
        tail = " ".join(before.text.split(" ")[-10:])
        assert after.text.startswith(tail)
    # Nothing lost: every sentence appears in at least one chunk.
    assert all(any(s in c.text for c in chunks) for s in sentences)


def test_paragraph_boundary_is_preferred_over_filling_the_chunk() -> None:
    p1, p2, p3 = paragraph(0), paragraph(10), paragraph(20)  # 20 words each
    chunks = chunk_document(make_doc(f"{p1}\n\n{p2}\n\n{p3}"), chunk_size=50, chunk_overlap=0)
    assert [c.text for c in chunks] == [f"{p1}\n\n{p2}", p3]


def test_overlong_sentence_is_split_by_words() -> None:
    long_sentence = " ".join(f"w{i}" for i in range(100))  # 100 words, no punctuation
    chunks = chunk_document(make_doc(long_sentence), chunk_size=30, chunk_overlap=10)
    assert all(count_words(c.text) <= 30 for c in chunks)
    assert chunks[0].text.split()[-10:] == chunks[1].text.split()[:10]
    assert chunks[-1].text.split()[-1] == "w99"


def test_metadata_is_preserved() -> None:
    doc = make_doc(paragraph(0, 20), doc_id="abc-p3", page=3)
    chunks = chunk_document(doc, 30, 5)
    assert [c.position for c in chunks] == list(range(len(chunks)))
    for chunk in chunks:
        assert (chunk.doc_id, chunk.source, chunk.page) == ("abc-p3", "notes/a.txt", 3)


def test_chunk_ids_are_deterministic_and_unique() -> None:
    docs = [make_doc(paragraph(0, 20), "d1"), make_doc(paragraph(0, 20), "d2")]
    first = chunk_documents(docs, 30, 5)
    second = chunk_documents(docs, 30, 5)
    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]
    assert len({c.chunk_id for c in first}) == len(first)
    assert first[0].chunk_id == "d1-c0000"


@pytest.mark.parametrize("size, overlap", [(0, 0), (-5, 0), (10, 10), (10, 11), (10, -1)])
def test_invalid_settings_are_rejected(size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        chunk_document(make_doc("Some text."), size, overlap)


def test_works_with_the_ingestion_pipeline(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text(paragraph(0, 20), encoding="utf-8")
    (tmp_path / "empty.txt").write_text("", encoding="utf-8")
    report = load_directory(tmp_path)
    chunks = chunk_documents(report.documents, 30, 5)
    assert chunks and {c.source for c in chunks} == {"a.txt"}
