"""The record needles a claim's search text holds, as index tokens.

A named-record read asks for claims whose text contains a needle such as
``pr #42`` or ``/issues/7`` (``exact_text_needles``). Finding them by reading
every claim's text costs time in proportion to the pot. A backend that stores
:func:`text_tokens` with each claim and indexes them answers the same question
with one index lookup per needle.

The tokens are every substring of the text that has an indexed shape, so for a
needle of an indexed shape::

    needle in text_tokens(text)  <=>  needle in text

A needle is a substring match, so ``pr 42`` also finds ``pr 420`` and ``expr
42``: a mention therefore yields one token per leading run of its digits, and
nothing is asked of the text before it.

Only pull request and issue needles are indexed. A ticket needle such as
``eng-123`` matches inside any hyphenated id, and a claim's properties hold
many: one random UUID has nine such substrings on average.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from potpie_context_engine.core.claim_codec import row_from_record

from .canonical_claim_query import claim_search_text

#: The claim property that holds the tokens. Reserved, so a reader hydrates
#: no property from it and it is not part of the text it describes.
TEXT_TOKENS = "exact_text_tokens"

#: The longest digit run a token keeps. A needle with more digits is not
#: indexed, and a longer run in the text yields its first digits only.
_MAX_DIGITS = 12

_PREFIX = r"(?:(?:pr|issue)(?: #|[ :/-])|/pull/|/issues/)"
_DIGITS = rf"[0-9]{{1,{_MAX_DIGITS}}}"

_INDEXED_NEEDLE = re.compile(_PREFIX + _DIGITS)
# The digits are looked ahead at, so they stay in the text for a mention that
# starts inside them, and no prefix holds a digit for one to start inside.
_MENTION = re.compile(rf"({_PREFIX})(?=({_DIGITS}))")


def indexed_needles(needles: tuple[str, ...]) -> tuple[str, ...] | None:
    """``needles`` lowercased, when a token index answers each of them.

    None when one of them has a shape :func:`text_tokens` does not produce;
    the read then has to look at the text itself.
    """
    wanted = tuple(dict.fromkeys(needle.lower() for needle in needles))
    if not wanted or any(
        _INDEXED_NEEDLE.fullmatch(needle) is None for needle in wanted
    ):
        return None
    return wanted


def text_tokens(text: str) -> list[str]:
    """Every substring of lowercase ``text`` that has an indexed shape, sorted."""
    tokens: set[str] = set()
    for match in _MENTION.finditer(text):
        prefix, digits = match.groups()
        tokens.update(prefix + digits[:length] for length in range(1, len(digits) + 1))
    return sorted(tokens)


def claim_text_tokens(props: Mapping[str, Any]) -> list[str]:
    """The tokens of a claim with stored properties ``props``.

    Read from the text an exact-text filter searches in the claim a reader
    hydrates from these properties, so a write and a read agree on it.
    """
    return text_tokens(claim_search_text(row_from_record({"props": props})))


__all__ = ["TEXT_TOKENS", "claim_text_tokens", "indexed_needles", "text_tokens"]
