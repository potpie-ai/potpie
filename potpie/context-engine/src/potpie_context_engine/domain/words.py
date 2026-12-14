"""Split text into words in any script.

Python's ``\\w`` leaves out combining marks, so Devanagari ``कि`` and ``की``
both reduce to ``क`` and match each other. Here a combining mark stays in the
word it belongs to.
"""

from __future__ import annotations

import re
import unicodedata

_ASCII_WORD = re.compile(r"\w+")
_ASCII_WORD_NO_UNDERSCORE = re.compile(r"[^\W_]+")


def words(text: str, *, underscore: bool = True) -> list[str]:
    """Casefolded words of ``text``: letters, digits and combining marks.

    ``underscore`` keeps ``_`` inside words, as ``\\w`` does; without it an
    underscore separates words.
    """
    text = text.casefold()
    if text.isascii():
        pattern = _ASCII_WORD if underscore else _ASCII_WORD_NO_UNDERSCORE
        return pattern.findall(text)
    out: list[str] = []
    current: list[str] = []
    for ch in text:
        if (
            ch.isalnum()
            or (underscore and ch == "_")
            # A mark belongs to the word before it; alone (an emoji's
            # variation selector) it is not a word.
            or (current and unicodedata.category(ch).startswith("M"))
        ):
            current.append(ch)
        elif current:
            out.append("".join(current))
            current = []
    if current:
        out.append("".join(current))
    return out


__all__ = ["words"]
