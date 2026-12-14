
"""Load text from PDF, TXT, and DOCX files."""

from collections.abc import Callable
from pathlib import Path

from docx import Document as DocxFile
from docx.table import Table
from pypdf import PdfReader

Pages = list[tuple[int | None, str]]


def load_pdf(path: Path) -> Pages:
    """Extract text page by page."""
    reader = PdfReader(path)
    return [
        (number, page.extract_text() or "")
        for number, page in enumerate(reader.pages, 1)
    ]


def load_txt(path: Path) -> Pages:
    """Read text files using UTF-8, with a Windows encoding fallback."""
    try:
        return [(None, path.read_text(encoding="utf-8-sig"))]
    except UnicodeDecodeError:
        return [(None, path.read_text(encoding="cp1252"))]


def load_docx(path: Path) -> Pages:
    """Read paragraphs and tables from Word documents."""
    blocks: list[str] = []

    for item in DocxFile(str(path)).iter_inner_content():
        if isinstance(item, Table):
            for row in item.rows:
                blocks.append(" | ".join(
                    cell.text.strip() for cell in row.cells
                ))
        else:
            blocks.append(item.text)

    return [(None, "\n\n".join(blocks))]


LOADERS: dict[str, Callable[[Path], Pages]] = {
    ".pdf": load_pdf,
    ".txt": load_txt,
    ".docx": load_docx,
}
