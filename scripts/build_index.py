"""Ingest data/raw, chunk, embed and store everything as a named index.

Usage:  python scripts/build_index.py [--name baseline] [--size 256] [--overlap 40] [--rebuild]
"""

import argparse

from shrag.chunking.splitter import chunk_documents
from shrag.config import get_settings
from shrag.embeddings.encoder import SentenceEmbedder
from shrag.ingestion.pipeline import load_directory
from shrag.logging_setup import setup_logging
from shrag.retrieval.indexer import build_index
from shrag.retrieval.registry import IndexRegistry, IndexVersion
from shrag.retrieval.vector_store import VectorStore


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Build a vector index.")
    parser.add_argument("--name", default="baseline")
    parser.add_argument("--size", type=int, default=settings.chunk_size)
    parser.add_argument("--overlap", type=int, default=settings.chunk_overlap)
    parser.add_argument("--rebuild", action="store_true", help="delete the index first")
    args = parser.parse_args()

    setup_logging()
    store_path = settings.index_dir / "chroma"
    store = VectorStore(store_path, args.name, settings.embedding_model)
    if args.rebuild and store.count():
        store.delete()
        store = VectorStore(store_path, args.name, settings.embedding_model)

    report = load_directory(settings.raw_data_dir)
    chunks = chunk_documents(report.documents, args.size, args.overlap)
    embedder = SentenceEmbedder(settings.embedding_model)
    stored = build_index(chunks, embedder, store)
    registry = IndexRegistry(settings.index_dir / "registry.json")
    version = IndexVersion(args.name, args.size, args.overlap, settings.embedding_model, store.count())
    if registry.active_name() == args.name:  # rebuilt the live index: refresh its record only
        registry.update(args.name, n_chunks=version.n_chunks, chunk_size=args.size, chunk_overlap=args.overlap)
    else:
        registry.register(version, overwrite=True)
        registry.ensure_active(version)  # the first index you build becomes the live one
    print(f"Index '{args.name}': {stored} chunk(s) processed, {store.count()} stored in total.")
    print(f"Live index: {registry.active_name()}")


if __name__ == "__main__":
    main()
