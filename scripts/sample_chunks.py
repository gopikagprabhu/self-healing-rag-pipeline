"""Show random chunks from your documents to help you write evaluation questions.

Usage:  python scripts/sample_chunks.py [--n 10] [--seed 1]
For each chunk: write a question it answers, and copy a short phrase from it as 'evidence'.
"""

import argparse
import random

from shrag.chunking.splitter import chunk_documents
from shrag.config import get_settings
from shrag.ingestion.pipeline import load_directory


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Sample chunks for question writing.")
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    report = load_directory(settings.raw_data_dir)
    chunks = chunk_documents(report.documents, settings.chunk_size, settings.chunk_overlap)
    if not chunks:
        print("No chunks. Put documents in data/raw/ first.")
        return
    for chunk in random.Random(args.seed).sample(chunks, min(args.n, len(chunks))):
        page = f", page {chunk.page}" if chunk.page else ""
        print(f"\n--- source: {chunk.source}{page} ---\n{chunk.text[:600]}")


if __name__ == "__main__":
    main()
