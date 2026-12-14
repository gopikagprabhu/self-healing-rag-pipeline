
"""Normalise raw extracted text without changing its meaning."""

import re
import unicodedata

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f­​﻿]")
_HYPHEN_BREAK = re.compile(r"(?<=[a-z])-\n(?=[a-z])")
_SPACES = re.compile(r"[ \t]+")


def clean_text(text: str) -> str:
    """Clean text and keep paragraph breaks."""

    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_CHARS.sub("", text)
    text = _HYPHEN_BREAK.sub("", text)

    paragraphs = []

    for block in re.split(r"\n\s*\n", text):
        joined = _SPACES.sub(" ", block.replace("\n", " ")).strip()

        if joined:
            paragraphs.append(joined)

    return "\n\n".join(paragraphs)
