"""Lightweight, meaning-preserving text preprocessing for extracted documents."""

import re

_HORIZONTAL_WHITESPACE_RE = re.compile(r"[ \t\f\v\u00a0]+")
_EXCESSIVE_NEWLINES_RE = re.compile(r"\n{3,}")


def preprocess_text(text: str) -> str:
    """Clean extracted text while preserving meaning, numbers, dates, and structure.

    Operations performed:
    - Remove null characters (`\\x00`).
    - Normalise CRLF/CR line endings to LF (`\\n`).
    - Collapse repeated horizontal whitespace on each line.
    - Collapse 3+ consecutive newlines into double newlines (`\\n\\n`) to
      preserve paragraph boundaries.
    """
    if not text:
        return ""

    cleaned = text.replace("\x00", "")
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")

    lines = [
        _HORIZONTAL_WHITESPACE_RE.sub(" ", line).strip()
        for line in cleaned.split("\n")
    ]
    cleaned = "\n".join(lines)
    cleaned = _EXCESSIVE_NEWLINES_RE.sub("\n\n", cleaned)
    return cleaned.strip()
