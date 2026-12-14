"""Split Documents into overlapping Chunks, preferring natural boundaries.

Size is measured in WORDS (whitespace-separated), a cheap stand-in for tokens.
Splitting order: paragraphs -> sentences -> (only if unavoidable) raw words.
"""

import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass

from shrag.models import Chunk, Document

logger = logging.getLogger(__name__)

# A paragraph break in cleaned text is a blank line.
_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")
# Split after . ! ? when the next sentence starts with a capital, digit or quote.
# Requiring a capital keeps "e.g. this" and "v1.2 beta" together.
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")

# Close a chunk early at a paragraph boundary once it is at least this full.
_MIN_FILL_AT_PARAGRAPH = 0.5


@dataclass(frozen=True)
class _Unit:
    """One sentence, remembering which paragraph it came from."""

    text: str
    words: int
    paragraph: int


def count_words(text: str) -> int:
    """Our size measure: the number of whitespace-separated words."""
    return len(text.split())


def _to_units(text: str) -> list[_Unit]:
    """Break text into sentence units, tagged with their paragraph number."""
    units: list[_Unit] = []
    paragraphs = (p for p in _PARAGRAPH_BREAK.split(text) if p.strip())
    for number, paragraph in enumerate(paragraphs):
        flat = " ".join(paragraph.split())  # collapse any stray whitespace
        for sentence in _SENTENCE_BREAK.split(flat):
            units.append(_Unit(sentence, count_words(sentence), number))
    return units


def _join(units: list[_Unit]) -> str:
    """Rebuild chunk text, restoring blank lines between paragraphs."""
    parts: list[str] = []
    for index, unit in enumerate(units):
        if index:
            same = unit.paragraph == units[index - 1].paragraph
            parts.append(" " if same else "\n\n")
        parts.append(unit.text)
    return "".join(parts)


def _split_long(text: str, size: int, overlap: int) -> list[str]:
    """Last resort for a single sentence longer than `size`: slide a word window."""
    words = text.split()
    step = size - overlap  # always >= 1 because overlap < size
    pieces: list[str] = []
    start = 0
    while True:
        end = min(start + size, len(words))
        pieces.append(" ".join(words[start:end]))
        if end == len(words):
            return pieces
        start += step


def _overlap_tail(units: list[_Unit], budget: int) -> list[_Unit]:
    """Pick whole trailing sentences (at most `budget` words) to repeat next.

    The first sentence is never repeated, so each chunk starts somewhere new.
    """
    tail: list[_Unit] = []
    total = 0
    for unit in reversed(units[1:]):
        if total + unit.words > budget:
            break
        tail.append(unit)
        total += unit.words
    tail.reverse()
    return tail


def _pack(units: list[_Unit], size: int, overlap: int) -> list[str]:
    """Greedily fill chunks up to `size` words, with sentence-level overlap."""
    texts: list[str] = []
    current: list[_Unit] = []
    words = 0

    for unit in units:
        if unit.words > size:  # a sentence too long to fit any chunk
            if current:
                texts.append(_join(current))
            texts.extend(_split_long(unit.text, size, overlap))
            current, words = [], 0
            continue

        new_paragraph = bool(current) and unit.paragraph != current[-1].paragraph
        overflow = words + unit.words > size
        paragraph_ends_chunk = new_paragraph and words >= size * _MIN_FILL_AT_PARAGRAPH
        if current and (overflow or paragraph_ends_chunk):
            texts.append(_join(current))
            current = _overlap_tail(current, min(overlap, size - unit.words))
            words = sum(u.words for u in current)

        current.append(unit)
        words += unit.words

    if current:
        texts.append(_join(current))
    return texts


def chunk_document(document: Document, chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    """Split one Document into Chunks.

    Raises ValueError for impossible settings. Empty text gives an empty list.
    Chunk IDs look like "<doc_id>-c0000" and depend only on the document ID
    and the chunk's order, so the same input always gives the same IDs.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")

    units = _to_units(document.text)
    texts = _pack(units, chunk_size, chunk_overlap)
    return [
        Chunk(
            chunk_id=f"{document.doc_id}-c{index:04d}",
            doc_id=document.doc_id,
            source=document.source,
            text=text,
            position=index,
            page=document.page,
        )
        for index, text in enumerate(texts)
    ]


def chunk_documents(
    documents: Iterable[Document], chunk_size: int, chunk_overlap: int
) -> list[Chunk]:
    """Chunk many Documents. Settings are explicit so recovery can change them."""
    chunks: list[Chunk] = []
    for document in documents:
        produced = chunk_document(document, chunk_size, chunk_overlap)
        if not produced:
            logger.warning("No chunks from %s (page %s)", document.source, document.page)
        chunks.extend(produced)
    logger.info("Created %d chunks (size=%d, overlap=%d)", len(chunks), chunk_size, chunk_overlap)
    return chunks
