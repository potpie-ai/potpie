"""Split text into words in any script.

Python's ``\\w`` leaves out combining marks, so Devanagari ``कि`` and ``की``
both reduce to ``क`` and match each other. Here a combining mark stays in the
word it belongs to.
"""

from __future__ import annotations

import re
import unicodedata

# A name such as ``C++`` or ``C#`` keeps its suffix, so it is not the word
# ``c``; ``#`` followed by more of a word (``pr#12``) still splits.
_NAME_SUFFIX = r"(?:\+\+|#)(?![\w+#])"
_ASCII_WORD = re.compile(rf"\w+(?:{_NAME_SUFFIX})?")
_ASCII_WORD_NO_UNDERSCORE = re.compile(rf"[^\W_]+(?:{_NAME_SUFFIX})?")
_SUFFIX_AT = re.compile(_NAME_SUFFIX)


def words(text: str, *, underscore: bool = True) -> list[str]:
    """Casefolded words of ``text``: letters, digits and combining marks.

    A word directly followed by ``++`` or ``#`` keeps it, as in ``c++``.

    ``underscore`` keeps ``_`` inside words, as ``\\w`` does; without it an
    underscore separates words.
    """
    text = text.casefold()
    if text.isascii():
        pattern = _ASCII_WORD if underscore else _ASCII_WORD_NO_UNDERSCORE
        return pattern.findall(text)
    out: list[str] = []
    current: list[str] = []
    index = 0
    while index < len(text):
        ch = text[index]
        index += 1
        if (
            ch.isalnum()
            or (underscore and ch == "_")
            # A mark belongs to the word before it; alone (an emoji's
            # variation selector) it is not a word.
            or (current and unicodedata.category(ch).startswith("M"))
        ):
            current.append(ch)
        elif current:
            if suffix := _SUFFIX_AT.match(text, index - 1):
                current.append(suffix.group())
                index = suffix.end()
            out.append("".join(current))
            current = []
    if current:
        out.append("".join(current))
    return out


__all__ = ["words"]
