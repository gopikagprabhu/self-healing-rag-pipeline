"""Ask a question using the baseline RAG pipeline.

Usage:  python scripts/ask.py "your question" [--name baseline]
"""

import argparse

from shrag.config import get_settings
from shrag.embeddings.encoder import SentenceEmbedder
from shrag.generation.answerer import BaselineRAG
from shrag.generation.llm import OllamaLLM
from shrag.logging_setup import setup_logging
from shrag.retrieval.retriever import DenseRetriever
from shrag.retrieval.registry import resolve_index_name
from shrag.retrieval.vector_store import VectorStore


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Ask the baseline RAG pipeline.")
    parser.add_argument("question")
    parser.add_argument("--name", default=None, help="index version (default: the active one)")
    args = parser.parse_args()
    args.name = resolve_index_name(args.name, settings.index_dir / "registry.json")

    setup_logging()
    store = VectorStore(settings.index_dir / "chroma", args.name, settings.embedding_model)
    if store.count() == 0:
        print(f"Index '{args.name}' is empty. Run scripts/build_index.py first.")
        return
    retriever = DenseRetriever(SentenceEmbedder(settings.embedding_model), store)
    llm = OllamaLLM(settings.llm_model, settings.ollama_host)
    rag = BaselineRAG(retriever, llm, settings.top_k, settings.rerank_top_n)

    try:
        answer = rag.ask(args.question)
    except RuntimeError as exc:
        print(f"LLM problem: {exc}")
        return

    print(f"\nANSWER:\n{answer.text}\n")
    print(f"Answerable: {answer.answerable} | retrieval {answer.retrieval_ms:.0f} ms, "
          f"generation {answer.generation_ms:.0f} ms")
    for c in answer.citations:
        page = f" p.{c.chunk.page}" if c.chunk.page else ""
        print(f"  [{c.number}] {c.chunk.source}{page}  ({c.chunk.chunk_id})")
    if answer.invalid_citations:
        print(f"  WARNING: answer cites non-existent sources {answer.invalid_citations}")


if __name__ == "__main__":
    main()
