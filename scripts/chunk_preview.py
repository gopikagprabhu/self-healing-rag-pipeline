"""Ingest data/raw, chunk it, and print statistics and sample chunks.

Usage:  python scripts/chunk_preview.py [--size 256] [--overlap 40]
"""

import argparse

from shrag.chunking.splitter import chunk_documents, count_words
from shrag.config import get_settings
from shrag.ingestion.pipeline import load_directory
from shrag.logging_setup import setup_logging


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Preview chunking results.")
    parser.add_argument("--size", type=int, default=settings.chunk_size)
    parser.add_argument("--overlap", type=int, default=settings.chunk_overlap)
    args = parser.parse_args()

    setup_logging()
    report = load_directory(settings.raw_data_dir)
    chunks = chunk_documents(report.documents, args.size, args.overlap)
    if not chunks:
        print("No chunks. Put PDF, TXT or DOCX files in data/raw/ first.")
        return

    sizes = [count_words(c.text) for c in chunks]
    print(f"{len(report.documents)} document(s) -> {len(chunks)} chunk(s)")
    print(f"words per chunk: min {min(sizes)}, average {sum(sizes) // len(sizes)}, max {max(sizes)}")
    for chunk in chunks[:3]:
        page = f" p.{chunk.page}" if chunk.page else ""
        print(f"\n{chunk.chunk_id} ({chunk.source}{page}, {count_words(chunk.text)} words)")
        print(f"  {chunk.text[:200]!r}")


if __name__ == "__main__":
    main()
