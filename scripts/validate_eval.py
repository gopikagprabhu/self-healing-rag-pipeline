
import json
import re
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
EVAL_FILE = ROOT / "data" / "eval" / "eval.jsonl"
RAW_DIR = ROOT / "data" / "raw"

required_fields = {"id", "question", "expected_answer", "split"}

errors = []
warnings = []
records = []
ids = []
questions = []

if not EVAL_FILE.exists():
    raise FileNotFoundError(f"Evaluation file not found: {EVAL_FILE}")

with EVAL_FILE.open("r", encoding="utf-8") as file:
    for line_number, line in enumerate(file, start=1):
        if not line.strip():
            continue

        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"Line {line_number}: Invalid JSON - {exc}")
            continue

        records.append(record)

        missing = required_fields - record.keys()
        if missing:
            errors.append(
                f"Line {line_number}: Missing fields: {', '.join(sorted(missing))}"
            )
            continue

        ids.append(record["id"])
        questions.append(record["question"].strip().lower())

        if record["split"] not in {"dev", "test"}:
            errors.append(
                f"Line {line_number}: Invalid split '{record['split']}'"
            )

        evidence = record.get("evidence", [])

        if record.get("answerable", True):
            if not isinstance(evidence, list) or not evidence:
                warnings.append(
                    f"Line {line_number}: Answerable question has no evidence."
                )
            else:
                for phrase in evidence:
                    word_count = len(phrase.split())

                    if not 2 <= word_count <= 8:
                        warnings.append(
                            f"Line {line_number}: Evidence has {word_count} words: {phrase}"
                        )

                    source_name = record.get("source")
                    if source_name:
                        source_path = RAW_DIR / source_name

                        if source_path.exists():
                            source_text = source_path.read_text(
                                encoding="utf-8", errors="ignore"
                            )

                            if phrase.lower() not in source_text.lower():
                                warnings.append(
                                    f"Line {line_number}: Evidence not found in source: {phrase}"
                                )
                        else:
                            warnings.append(
                                f"Line {line_number}: Source file not found: {source_name}"
                            )

duplicate_ids = [
    item for item, count in Counter(ids).items() if count > 1
]

duplicate_questions = [
    item for item, count in Counter(questions).items() if count > 1
]

print("\n========== EVALUATION DATASET REPORT ==========")
print(f"Total records: {len(records)}")
print(f"Dev records: {sum(r.get('split') == 'dev' for r in records)}")
print(f"Test records: {sum(r.get('split') == 'test' for r in records)}")
print(f"Duplicate IDs: {len(duplicate_ids)}")
print(f"Duplicate questions: {len(duplicate_questions)}")
print(f"Errors: {len(errors)}")
print(f"Warnings: {len(warnings)}")

if duplicate_ids:
    print("\nDuplicate IDs:")
    for item in duplicate_ids:
        print(f"  - {item}")

if duplicate_questions:
    print("\nDuplicate questions:")
    for item in duplicate_questions:
        print(f"  - {item}")

if errors:
    print("\nERRORS:")
    for item in errors:
        print(f"  - {item}")

if warnings:
    print("\nWARNINGS:")
    for item in warnings:
        print(f"  - {item}")

print("\n========== VALIDATION COMPLETE ==========")
