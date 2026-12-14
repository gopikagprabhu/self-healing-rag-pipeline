"""Turn files on disk into clean Document objects."""

import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path

from shrag.ingestion.loaders import LOADERS
from shrag.models import Document
from shrag.preprocessing.cleaner import clean_text

logger = logging.getLogger(__name__)


@dataclass
class IngestionReport:
    """What was loaded, and what was not and why."""

    documents: list[Document] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)


def load_file(path: Path, root: Path) -> list[Document]:
    """Load one supported file. Raises ValueError if no text can be used."""
    loader = LOADERS.get(path.suffix.lower())
    if loader is None:
        raise ValueError(f"unsupported file type: {path.suffix}")

    source = path.relative_to(root).as_posix()
    file_id = hashlib.sha1(source.encode("utf-8")).hexdigest()[:12]
    documents = []
    for page, raw in loader(path):
        text = clean_text(raw)
        if not text:
            logger.warning("No text in %s (page %s)", source, page)
            continue
        doc_id = file_id if page is None else f"{file_id}-p{page}"
        documents.append(Document(doc_id=doc_id, source=source, text=text, page=page))

    if not documents:
        raise ValueError("no extractable text (a scanned PDF needs OCR)")
    return documents


def load_directory(directory: Path) -> IngestionReport:
    """Load every supported file under a folder. One bad file never stops the run."""
    if not directory.is_dir():
        raise FileNotFoundError(f"not a folder: {directory}")

    report = IngestionReport()
    for path in sorted(directory.rglob("*")):
        # Skip folders, hidden files and Word's temporary "~$" lock files.
        if not path.is_file() or path.name.startswith((".", "~$")):
            continue
        try:
            report.documents.extend(load_file(path, directory))
        except Exception as exc:  # corrupt files raise many different errors
            logger.error("Skipped %s: %s", path.name, exc)
            report.failed[path.relative_to(directory).as_posix()] = str(exc)
    return report
