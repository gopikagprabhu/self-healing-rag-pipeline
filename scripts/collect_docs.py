
"""Download selected public documentation pages into data/raw."""

import re
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "data" / "raw"


SOURCES = {
    # Advanced RAG
    "langchain_rag": "https://docs.langchain.com/oss/python/deepagents/rag",
    "langchain_vectorstores": "https://docs.langchain.com/oss/python/integrations/vectorstores",

    # Weaviate
    "weaviate_search": "https://docs.weaviate.io/weaviate/concepts/search",
    "weaviate_hybrid": "https://docs.weaviate.io/weaviate/concepts/search/hybrid-search",

    # Milvus
    "milvus_fulltext": "https://milvus.io/docs/full-text-search.md",
    "milvus_rerankers": "https://milvus.io/docs/rerankers-overview.md",
    "milvus_reranking": "https://milvus.io/docs/reranking.md",
    "milvus_vector_search": "https://milvus.io/docs/single-vector-search.md",
    "milvus_embeddings": "https://milvus.io/docs/embedding-function-overview.md",
    "milvus_hybrid": "https://milvus.io/docs/milvus_hybrid_search_retriever.md",
    "milvus_haystack": "https://milvus.io/docs/full_text_search_with_milvus_and_haystack.md",

    # Voyage AI
    "voyage_reranking": "https://docs.voyageai.com/docs/reranker",
    "voyage_embeddings": "https://docs.voyageai.com/docs/introduction",

    # Haystack and Qdrant
    "haystack_retrievers": "https://docs.haystack.deepset.ai/docs/retrievers",
    "haystack_document_stores": "https://docs.haystack.deepset.ai/docs/choosing-a-document-store",
    "qdrant_hybrid_inference": "https://qdrant.tech/documentation/tutorials-basics/cloud-inference-hybrid-search/",

}

HEADERS = {
    "User-Agent": "SelfHealingRAG-ResearchBot/1.0"
}


def clean_text(html: str) -> str:
    """Extract readable text from an HTML documentation page."""

    soup = BeautifulSoup(html, "html.parser")

    for element in soup([
        "script", "style", "nav", "footer",
        "header", "aside", "button", "form"
    ]):
        element.decompose()

    main_content = (
        soup.find("main")
        or soup.find("article")
        or soup.body
        or soup
    )

    title = soup.title.get_text(" ", strip=True) if soup.title else ""

    text = main_content.get_text("\n", strip=True)

    lines = [
        re.sub(r"\s+", " ", line).strip()
        for line in text.splitlines()
    ]

    content = "\n".join(line for line in lines if line)

    return f"{title}\n\n{content}"


def download_document(name: str, url: str) -> bool:
    """Download one documentation page and save it as TXT."""

    print(f"\nDownloading: {name}")

    try:
        response = requests.get(
            url,
            headers=HEADERS,
            timeout=30,
        )
        response.raise_for_status()

        content = clean_text(response.text)

        if len(content) < 300:
            print("Skipped: insufficient readable content.")
            return False

        output_file = OUTPUT_DIR / f"auto_{name}.txt"

        output_file.write_text(
            f"Source: {url}\n\n{content}",
            encoding="utf-8",
        )

        print(f"Saved: {output_file.name}")
        print(f"Characters: {len(content)}")

        return True

    except requests.RequestException as error:
        print(f"Download failed: {error}")
        return False


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    successful = 0

    for name, url in SOURCES.items():
        if download_document(name, url):
            successful += 1

        # Avoid sending requests too quickly.
        time.sleep(2)

    print("\nCollection completed.")
    print(f"Successfully downloaded: {successful}/{len(SOURCES)}")
    print(f"Documents saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
