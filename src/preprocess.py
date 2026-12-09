"""Step 2 - Text cleaning."""
from __future__ import annotations

import re
import unicodedata

# Characters that are common in resumes and worth keeping.
_JUNK = re.compile(r"[^\w\s@.,;:()+#/&%'\"\-–•|]", re.UNICODE)
_BULLETS = re.compile(r"[•●▪■◦►▶·]")


def clean_text(text: str) -> str:
    """Remove junk characters and fix spacing, keeping line breaks.

    Case is *not* changed here (names need capitals); use ``normalize_case``
    when lowercase text is needed.
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\x00", " ").replace("\r", "\n")
    text = _BULLETS.sub("-", text)
    text = _JUNK.sub(" ", text)
    text = re.sub(r"[ \t]+", " ", text)          # collapse spaces
    text = re.sub(r" *\n *", "\n", text)         # trim around newlines
    text = re.sub(r"\n{3,}", "\n\n", text)       # collapse blank lines
    return text.strip()


def normalize_case(text: str) -> str:
    """Lowercase text and flatten it to a single line (for matching)."""
    return re.sub(r"\s+", " ", text.lower()).strip()
