"""Search an index.  Usage:  python scripts/search.py "your question" [--name baseline] [--k 5]"""

import argparse

from shrag.config import get_settings
from shrag.embeddings.encoder import SentenceEmbedder
from shrag.logging_setup import setup_logging
from shrag.retrieval.retriever import DenseRetriever
from shrag.retrieval.registry import resolve_index_name
from shrag.retrieval.vector_store import VectorStore


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Semantic search over an index.")
    parser.add_argument("query")
    parser.add_argument("--name", default=None, help="index version (default: the active one)")
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()
    args.name = resolve_index_name(args.name, settings.index_dir / "registry.json")

    setup_logging()
    store = VectorStore(settings.index_dir / "chroma", args.name, settings.embedding_model)
    if store.count() == 0:
        print(f"Index '{args.name}' is empty. Run scripts/build_index.py first.")
        return
    retriever = DenseRetriever(SentenceEmbedder(settings.embedding_model), store)
    for rank, hit in enumerate(retriever.retrieve(args.query, args.k), start=1):
        c = hit.chunk
        page = f" p.{c.page}" if c.page else ""
        print(f"\n#{rank}  score {hit.retrieval_score:.3f}  {c.source}{page}  [{c.chunk_id}]")
        print(f"    {c.text[:220]!r}")


if __name__ == "__main__":
    main()
