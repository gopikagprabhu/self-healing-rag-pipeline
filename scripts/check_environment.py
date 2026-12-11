"""Verify the setup. Add --download-models to fetch the Hugging Face models."""

import importlib
import sys

PACKAGES = [
    "sentence_transformers", "torch", "chromadb", "rank_bm25", "pypdf",
    "docx", "pydantic_settings", "ollama", "fastapi", "uvicorn",
    "streamlit", "pytest", "shrag",
]


def report(ok: bool, message: str) -> bool:
    print(f"[{'OK' if ok else 'FAIL'}] {message}")
    return ok


def check_imports() -> bool:
    results = []
    for name in PACKAGES:
        try:
            importlib.import_module(name)
            results.append(report(True, f"import {name}"))
        except Exception as exc:  # report every broken package, not just the first
            results.append(report(False, f"import {name}: {exc}"))
    return all(results)


def check_ollama() -> bool:
    try:
        import ollama

        from shrag.config import get_settings

        settings = get_settings()
        installed = [m.model for m in ollama.Client(host=settings.ollama_host).list().models]
    except Exception as exc:
        return report(False, f"Ollama not reachable: {exc}")
    return report(
        settings.llm_model in installed,
        f"LLM {settings.llm_model} (installed: {', '.join(installed) or 'none'})",
    )


def download_models() -> bool:
    try:
        from sentence_transformers import CrossEncoder, SentenceTransformer

        from shrag.config import get_settings

        settings = get_settings()
        vector = SentenceTransformer(settings.embedding_model).encode("hello")
        report(True, f"embedding model, vector size {len(vector)}")
        CrossEncoder(settings.reranker_model).predict([("hello", "hello")])
        return report(True, "reranker model")
    except Exception as exc:
        return report(False, f"model download: {exc}")


def main() -> int:
    ok = report(sys.version_info >= (3, 12), f"Python {sys.version.split()[0]}")
    ok = check_imports() and ok
    ok = check_ollama() and ok
    if "--download-models" in sys.argv:
        ok = download_models() and ok
    print("Environment ready." if ok else "Fix the FAIL lines above.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
