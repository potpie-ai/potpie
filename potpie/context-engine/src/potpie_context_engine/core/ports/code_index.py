"""``CodeIndexPort``: code retrieval over local checkouts for the ``code`` family.

The ``code`` include family answers from source files, not the claim store.
Its retrieval sits behind this port so a backend (a scan of the checkout, a
persisted full-text index, symbol embeddings) changes without touching the
reader or the read trunk.

The caller names the roots. An index never chooses which directories to read:
the host decides which checkouts a pot may search and passes only those.

A hit is one place in the code, collapsed to its enclosing definition when
there is one, so a function that mentions the query on eight lines takes one
result slot rather than eight.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence, runtime_checkable

from potpie_context_engine.core.ports.resource_index import (
    MATCH_MODE_DISABLED,
    MATCH_MODE_LEXICAL,
)

#: The arms a code index may answer with, in the order a hit reports them.
CODE_ARMS: tuple[str, ...] = ("symbol", "path", "content")


@dataclass(frozen=True, slots=True)
class CodeHit:
    """One place in a checkout that matches the query."""

    root: str
    """The checkout root the hit came from, as the caller passed it."""
    repo: str
    """A display identity for the checkout: its normalized remote, else its name."""
    path: str
    """Path relative to ``root``, with ``/`` separators."""
    rank: int
    """One-based position after the arms were fused."""
    line: int | None = None
    end_line: int | None = None
    symbol: str | None = None
    """The enclosing or matching definition's name, when there is one."""
    symbol_kind: str | None = None
    language: str | None = None
    snippet: str | None = None
    matched_by: tuple[str, ...] = ()
    """Which arms found it: ``symbol``, ``path``, ``content``."""
    line_matches: int = 0
    """How many matching lines were collapsed into this hit."""
    exact_symbol: bool = False
    """The query names this definition exactly."""


@dataclass(frozen=True, slots=True)
class CodeSearchResult:
    hits: tuple[CodeHit, ...]
    profile: str
    match_mode: str = MATCH_MODE_LEXICAL
    roots_searched: int = 0
    candidates: int = 0
    detail: str | None = None


@runtime_checkable
class CodeIndexPort(Protocol):
    profile: str

    def search(
        self, *, query: str, roots: Sequence[str], limit: int
    ) -> CodeSearchResult: ...


class NullCodeIndex:
    """Answers nothing, and says why."""

    profile = "none"

    def __init__(self, detail: str = "code search is not configured") -> None:
        self.detail = detail

    def search(
        self, *, query: str, roots: Sequence[str], limit: int
    ) -> CodeSearchResult:
        return CodeSearchResult(
            hits=(),
            profile=self.profile,
            match_mode=MATCH_MODE_DISABLED,
            detail=self.detail,
        )


__all__ = [
    "CODE_ARMS",
    "CodeHit",
    "CodeIndexPort",
    "CodeSearchResult",
    "NullCodeIndex",
]
