"""Code retrieval by scanning a checkout with the Rust workspace index.

Three arms answer a query, each over the checkouts the caller names:

- ``content``: lines containing the query (or every query term);
- ``path``: files whose path matches the query;
- ``symbol``: definitions whose name contains the query, only when the query
  looks like one identifier, since finding symbols parses every file.

Content hits collapse into their enclosing definition, so one function that
mentions the query on eight lines is one hit. The arms are fused by
reciprocal rank, the same fusion the document index uses, because their
native scores share no scale.

The workspace index and the checkout's symbol table are cached per checkout
and rebuilt when ``HEAD`` or the working-tree status changes. A directory that is not a git checkout is
indexed on every search.
"""

from __future__ import annotations

import hashlib
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from potpie_context_engine.core.ports.code_index import CodeHit, CodeSearchResult
from potpie_context_engine.core.ports.resource_index import RRF_K
from potpie_context_engine.domain.git_probe import current_git_remote, run_git_probe

_IDENTIFIER = re.compile(r"^[A-Za-z_][\w.:-]*$")
_Key = tuple[str, str, str | None, int | None]
_ALL_SYMBOLS = 10_000_000


@dataclass(slots=True)
class _Entry:
    root: str
    repo: str
    path: str
    line: int | None = None
    end_line: int | None = None
    symbol: str | None = None
    symbol_kind: str | None = None
    language: str | None = None
    snippet: str | None = None
    matched_by: set[str] = field(default_factory=set)
    line_matches: int = 0
    exact_symbol: bool = False


class WorkspaceScanCodeIndex:
    profile = "workspace_scan"

    def __init__(self) -> None:
        self._indexes: dict[str, tuple[str, Any]] = {}
        self._repos: dict[str, str] = {}
        self._lock = threading.Lock()

    def search(
        self, *, query: str, roots: Sequence[str], limit: int
    ) -> CodeSearchResult:
        query = query.strip()
        limit = max(limit, 1)
        entries: dict[_Key, _Entry] = {}
        arms: dict[str, list[tuple[int, _Key]]] = {
            "symbol": [],
            "path": [],
            "content": [],
        }
        token = query if _IDENTIFIER.match(query) else None
        searched = 0
        for root in dict.fromkeys(roots):
            root_path = Path(root)
            if not query or not root_path.is_dir():
                continue
            searched += 1
            repo = self._repo(root)
            index, symbols = self._index(root_path)

            def entry(key: _Key, **fields: Any) -> _Entry:
                found = entries.get(key)
                if found is None:
                    found = entries[key] = _Entry(
                        root=root, repo=repo, path=key[1], **fields
                    )
                return found

            for hit in index.search_content(query, limit * 4):
                symbol = _enclosing(symbols.get(hit.path, ()), hit.line)
                key: _Key = (
                    (root, hit.path, symbol.name, symbol.line)
                    if symbol is not None
                    else (root, hit.path, None, hit.line)
                )
                item = entry(
                    key,
                    line=hit.line,
                    end_line=symbol.end_line if symbol else None,
                    symbol=symbol.name if symbol else None,
                    symbol_kind=symbol.kind if symbol else None,
                    language=symbol.language if symbol else None,
                    snippet=hit.snippet,
                )
                if item.snippet is None:
                    item.line, item.snippet = hit.line, hit.snippet
                item.line_matches += 1
                if "content" not in item.matched_by:
                    # Hits arrive best first, so a definition ranks by its
                    # best line.
                    item.matched_by.add("content")
                    arms["content"].append((hit.score, key))

            for hit in index.search_files(query, limit):
                key = (root, hit.path, None, None)
                entry(key).matched_by.add("path")
                arms["path"].append((hit.score, key))

            if token is not None:
                needle = token.lower()
                matches = [
                    symbol
                    for defined in symbols.values()
                    for symbol in defined
                    if needle in symbol.name.lower()
                ]
                matches.sort(key=lambda symbol: symbol.name.lower() != needle)
                for symbol in matches[: limit * 2]:
                    exact = symbol.name.lower() == needle
                    key = (root, symbol.path, symbol.name, symbol.line)
                    item = entry(
                        key,
                        line=symbol.line,
                        end_line=symbol.end_line,
                        symbol=symbol.name,
                        symbol_kind=symbol.kind,
                        language=symbol.language,
                    )
                    item.symbol_kind = item.symbol_kind or symbol.kind
                    item.language = item.language or symbol.language
                    item.exact_symbol = item.exact_symbol or exact
                    item.matched_by.add("symbol")
                    arms["symbol"].append((2 if exact else 1, key))

        fused: dict[_Key, float] = {}
        for ranked in arms.values():
            ranked.sort(key=lambda pair: pair[0], reverse=True)
            for rank, (_, key) in enumerate(ranked, start=1):
                fused[key] = fused.get(key, 0.0) + 1.0 / (RRF_K + rank)
        ordered = sorted(
            fused,
            key=lambda key: (entries[key].exact_symbol, fused[key]),
            reverse=True,
        )[:limit]
        hits = tuple(
            _hit(entries[key], rank) for rank, key in enumerate(ordered, start=1)
        )
        return CodeSearchResult(
            hits=hits,
            profile=self.profile,
            roots_searched=searched,
            candidates=len(entries),
        )

    def _index(self, root: Path) -> tuple[Any, dict[str, list[Any]]]:
        """The content index and every definition by path, cached per tree state."""
        from potpie_parsing.workspace import build_index, find_symbols

        key = str(root)
        signature = _signature(root)
        with self._lock:
            cached = self._indexes.get(key)
        if signature is not None and cached is not None and cached[0] == signature:
            return cached[1]
        symbols: dict[str, list[Any]] = {}
        # An empty needle matches every name: one parse yields the whole table.
        for symbol in find_symbols(root, "", _ALL_SYMBOLS):
            symbols.setdefault(symbol.path, []).append(symbol)
        built = (build_index(key), symbols)
        if signature is not None:
            with self._lock:
                self._indexes[key] = (signature, built)
        return built

    def _repo(self, root: str) -> str:
        with self._lock:
            known = self._repos.get(root)
        if known is None:
            known = current_git_remote(root) or Path(root).name
            with self._lock:
                self._repos[root] = known
        return known


def _signature(root: Path) -> str | None:
    """``HEAD`` plus the working-tree status, or ``None`` outside git."""
    head = run_git_probe(["rev-parse", "HEAD"], cwd=root)
    if head is None:
        return None
    status = run_git_probe(["status", "--porcelain=v1", "-uall"], cwd=root) or ""
    return hashlib.sha256(f"{head}\0{status}".encode()).hexdigest()


def _enclosing(symbols: Sequence[Any], line: int) -> Any:
    """The innermost definition spanning ``line``."""
    return min(
        (s for s in symbols if s.line <= line <= s.end_line),
        key=lambda s: s.end_line - s.line,
        default=None,
    )


def _hit(entry: _Entry, rank: int) -> CodeHit:
    snippet = entry.snippet
    if snippet is None and entry.symbol:
        snippet = f"{entry.symbol_kind or 'definition'} {entry.symbol}"
    return CodeHit(
        root=entry.root,
        repo=entry.repo,
        path=entry.path,
        rank=rank,
        line=entry.line,
        end_line=entry.end_line,
        symbol=entry.symbol,
        symbol_kind=entry.symbol_kind,
        language=entry.language,
        snippet=snippet,
        matched_by=tuple(
            arm for arm in ("symbol", "path", "content") if arm in entry.matched_by
        ),
        line_matches=entry.line_matches,
        exact_symbol=entry.exact_symbol,
    )


__all__ = ["WorkspaceScanCodeIndex"]
