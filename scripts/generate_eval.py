"""Generate grounded RAG evaluation questions from local documents using Ollama."""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
EVAL_FILE = PROJECT_ROOT / "data" / "eval" / "eval.jsonl"

OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "qwen3.5:4b"
SUPPORTED_EXTENSIONS = {".txt", ".md", ".html", ".htm"}

CHUNK_SIZE = 1800
CHUNK_OVERLAP = 150
DEFAULT_QUESTIONS_PER_DOCUMENT = 1
DEFAULT_READ_TIMEOUT = 180


def read_document(file_path: Path) -> str:
    """Read a supported document as plain text."""
    text = file_path.read_text(encoding="utf-8", errors="replace")
    if file_path.suffix.lower() in {".html", ".htm"}:
        text = re.sub(
            r"<(script|style|nav|footer|header).*?</\1>",
            " ",
            text,
            flags=re.IGNORECASE | re.DOTALL,
        )
        text = re.sub(r"<[^>]+>", " ", text)
        text = (text.replace("&nbsp;", " ").replace("&amp;", "&")
                .replace("&quot;", '"').replace("&#39;", "'"))
    return re.sub(r"\s+", " ", text).strip()


def split_into_chunks(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """Split text into overlapping character-based chunks."""
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()
        if len(chunk) >= 200:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
    return chunks


def select_chunks(chunks: list[str], number: int) -> list[str]:
    """Select representative chunks distributed across a document."""
    if not chunks:
        return []
    number = max(1, min(number, len(chunks)))
    if len(chunks) <= number:
        return chunks
    if number == 1:
        return [chunks[len(chunks) // 2]]
    indexes = [round(i * (len(chunks) - 1) / (number - 1))
               for i in range(number)]
    return [chunks[index] for index in indexes]


def extract_json_object(content: str) -> dict[str, Any] | None:
    """Parse JSON while tolerating accidental Markdown fences."""
    if not isinstance(content, str) or not content.strip():
        return None
    cleaned = content.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start >= 0 and end > start:
            try:
                parsed = json.loads(cleaned[start:end + 1])
                return parsed if isinstance(parsed, dict) else None
            except json.JSONDecodeError:
                pass
    return None


def generate_questions(
    chunks: list[str],
    number: int,
    timeout: int,
) -> list[dict[str, Any]]:
    """Generate several questions in one Ollama request per document."""
    if not chunks:
        return []

    source_sections = "\n\n".join(
        f"[SOURCE SECTION {i}]\n{chunk}"
        for i, chunk in enumerate(chunks, start=1)
    )
    prompt = f"""
Create up to {number} distinct RAG evaluation examples using ONLY the
source sections below.

Return one JSON object:
{{
  "questions": [
    {{
      "question": "A specific user-style question",
      "expected_answer": "A concise answer supported by the source",
      "evidence": ["An exact phrase copied from the source"]
    }}
  ]
}}

Rules:
- Generate no more than {number} questions.
- Use only facts explicitly stated in the source.
- Do not use outside knowledge or invent facts.
- Each answer must be supported by its evidence.
- Evidence must be copied character-for-character from the source.
- Provide 1 to 3 evidence phrases per question.
- Each evidence phrase must contain 2 to 8 words.
- Avoid duplicate and vague questions.
- Return fewer questions if the source does not support enough good questions.
- Return valid JSON only, without Markdown fences or explanations.

SOURCE SECTIONS:
{source_sections}
"""

    payload = {
        "model": OLLAMA_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "think": False,
        "format": "json",
        "keep_alive": "5m",
        "options": {
            "temperature": 0.1,
            "num_predict": 768,
        },
    }

    try:
        response = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=(10, timeout),
        )
        response.raise_for_status()
        result = response.json()
        content = result.get("message", {}).get("content", "")
        parsed = extract_json_object(content)
        if parsed is None:
            print("  Ollama returned empty or invalid JSON.")
            return []
        questions = parsed.get("questions", [])
        if not isinstance(questions, list):
            print("  Ollama response did not contain a questions list.")
            return []
        return [item for item in questions if isinstance(item, dict)]
    except requests.exceptions.Timeout:
        print(f"  Ollama timed out after {timeout} seconds.")
    except requests.RequestException as error:
        print(f"  Ollama request failed: {error}")
    except (ValueError, TypeError) as error:
        print(f"  Could not read Ollama response: {error}")
    return []


def validate_question(item: dict[str, Any], source_text: str) -> bool:
    """Validate fields and exact evidence phrases of 2-8 words."""
    question = item.get("question")
    answer = item.get("expected_answer")
    evidence = item.get("evidence")

    if not isinstance(question, str) or len(question.strip()) < 10:
        return False
    if not isinstance(answer, str) or len(answer.strip()) < 5:
        return False
    if not isinstance(evidence, list) or not 1 <= len(evidence) <= 3:
        return False

    for quote in evidence:
        if not isinstance(quote, str):
            return False
        quote = quote.strip()
        if not 2 <= len(quote.split()) <= 8:
            return False
        if quote not in source_text:
            return False
    return True


def normalize_question(question: str) -> str:
    """Normalize question text to detect duplicates."""
    return re.sub(r"[^a-z0-9]+", " ", question.lower()).strip()


def load_existing_questions() -> tuple[list[dict], set[str], set[str], int]:
    """Load current JSONL records, question fingerprints and source coverage."""
    records = []
    fingerprints = set()
    covered_sources = set()
    max_auto_id = 0

    if not EVAL_FILE.exists():
        return records, fingerprints, covered_sources, max_auto_id

    with EVAL_FILE.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                print(f"Warning: invalid JSON on line {line_number}; skipped.")
                continue
            if not isinstance(record, dict):
                continue

            records.append(record)
            question = record.get("question", "")
            if isinstance(question, str) and question.strip():
                fingerprints.add(normalize_question(question))
            source = record.get("source")
            if isinstance(source, str) and source.strip():
                covered_sources.add(source.replace("\\", "/"))
            match = re.fullmatch(r"auto_(\d+)", str(record.get("id", "")))
            if match:
                max_auto_id = max(max_auto_id, int(match.group(1)))

    return records, fingerprints, covered_sources, max_auto_id


def append_record(record: dict[str, Any]) -> None:
    """Save each accepted question immediately."""
    EVAL_FILE.parent.mkdir(parents=True, exist_ok=True)
    with EVAL_FILE.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")
        file.flush()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate RAG evaluation data using local Ollama."
    )
    parser.add_argument("--max-docs", type=int, default=None)
    parser.add_argument("--per-doc", type=int, default=DEFAULT_QUESTIONS_PER_DOCUMENT)
    parser.add_argument("--timeout", type=int, default=DEFAULT_READ_TIMEOUT)
    parser.add_argument(
        "--include-covered",
        action="store_true",
        help="Process documents that already have an evaluation question.",
    )
    args = parser.parse_args()

    if args.per_doc < 1:
        parser.error("--per-doc must be at least 1")
    if args.timeout < 30:
        parser.error("--timeout must be at least 30 seconds")
    if not RAW_DIR.exists():
        print(f"Raw data folder not found: {RAW_DIR}")
        sys.exit(1)

    files = sorted(
        path for path in RAW_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not files:
        print("No supported documents found in data/raw/.")
        sys.exit(1)

    # Remove byte-for-byte equivalent text documents before applying limits
    # or source-coverage skips. This prevents a covered file's duplicate
    # from being processed as if it were a new source.
    unique_files = []
    discovered_hashes = set()
    for path in files:
        try:
            content = read_document(path)
        except OSError as error:
            print(f"Warning: could not inspect {path.name}: {error}")
            continue
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
        if digest in discovered_hashes:
            print(f"Duplicate document detected and excluded: {path.name}")
            continue
        discovered_hashes.add(digest)
        unique_files.append(path)
    files = unique_files

    if args.max_docs is not None:
        files = files[:args.max_docs]

    EVAL_FILE.parent.mkdir(parents=True, exist_ok=True)
    existing_records, fingerprints, covered_sources, max_auto_id = (
        load_existing_questions()
    )
    next_id = max_auto_id + 1

    if not args.include_covered:
        before = len(files)
        files = [
            path for path in files
            if path.name.replace("\\", "/") not in covered_sources
        ]
        skipped_covered = before - len(files)
    else:
        skipped_covered = 0

    print("=" * 60)
    print("SELF-HEALING RAG - EVALUATION DATA GENERATOR")
    print("=" * 60)
    print(f"Documents to process: {len(files)}")
    print(f"Already covered documents skipped: {skipped_covered}")
    print(f"Existing evaluation records: {len(existing_records)}")
    print(f"Ollama model: {OLLAMA_MODEL}")
    print(f"Questions requested per document: {args.per_doc}")
    print("Ollama thinking: disabled")
    print("=" * 60)

    seen_hashes = set()
    processed = generated = failed = duplicate_documents = 0

    try:
        for doc_number, file_path in enumerate(files, start=1):
            print(f"\n[{doc_number}/{len(files)}] Processing: {file_path.name}")
            try:
                text = read_document(file_path)
            except OSError as error:
                print(f"  Could not read document: {error}")
                failed += 1
                continue

            if len(text) < 200:
                print("  Skipped: document is empty or too short.")
                continue

            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if digest in seen_hashes:
                print("  Skipped: identical content already processed.")
                duplicate_documents += 1
                continue
            seen_hashes.add(digest)

            chunks = split_into_chunks(text)
            selected = select_chunks(chunks, args.per_doc)
            if not selected:
                print("  Skipped: no usable text chunks.")
                continue

            print(f"  Text length: {len(text)} characters")
            print(f"  Chunks available: {len(chunks)}")
            print(f"  Sending {len(selected)} excerpt(s) in ONE request...")

            items = generate_questions(selected, args.per_doc, args.timeout)
            processed += 1
            accepted = 0
            combined_source = "\n\n".join(selected)

            for item in items:
                if not validate_question(item, combined_source):
                    print("  Rejected: invalid question, answer, or evidence.")
                    continue

                question = item["question"].strip()
                fingerprint = normalize_question(question)
                if fingerprint in fingerprints:
                    print("  Skipped: duplicate question.")
                    continue

                record = {
                    "id": f"auto_{next_id:03d}",
                    "question": question,
                    "expected_answer": item["expected_answer"].strip(),
                    "source": file_path.name,
                    "evidence": [quote.strip() for quote in item["evidence"]],
                    "split": "test" if next_id % 5 == 0 else "dev",
                }
                append_record(record)
                fingerprints.add(fingerprint)
                next_id += 1
                generated += 1
                accepted += 1
                print(f"  Saved: {question}")

            if accepted:
                print(f"  Questions saved: {accepted}")
            else:
                print("  No valid questions saved for this document.")
                failed += 1

    except KeyboardInterrupt:
        print("\nInterrupted. All previously accepted questions were saved.")

    print("\n" + "=" * 60)
    print("GENERATION SUMMARY")
    print("=" * 60)
    print(f"Documents processed: {processed}")
    print(f"New questions saved: {generated}")
    print(f"Documents with no accepted questions/errors: {failed}")
    print(f"Identical documents skipped: {duplicate_documents}")
    print(f"Total evaluation records now: {len(existing_records) + generated}")
    print(f"Evaluation file: {EVAL_FILE}")
    print("=" * 60)


if __name__ == "__main__":
    main()
