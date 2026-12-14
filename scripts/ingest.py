
"""Load everything in data/raw and print a summary."""

from shrag.config import get_settings
from shrag.ingestion.pipeline import load_directory
from shrag.logging_setup import setup_logging


def main() -> None:
    setup_logging()
    report = load_directory(get_settings().raw_data_dir)

    for doc in report.documents:
        page = f" p.{doc.page}" if doc.page else ""
        print(f"{doc.source}{page}: {len(doc.text)} chars | {doc.text[:70]!r}")

    print(
        f"\nLoaded {len(report.documents)} document(s), "
        f"{len(report.failed)} file(s) skipped."
    )


if __name__ == "__main__":
    main()
