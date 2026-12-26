"""Read-only code evidence from a local workspace."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import typer

from potpie.cli.commands._common import contract, emit, require_text

code_app = typer.Typer(help="Find code symbols, paths, and text in a local workspace.")


def _symbol(item: Any) -> dict[str, Any]:
    return {
        "path": item.path,
        "name": item.name,
        "kind": item.kind,
        "language": item.language,
        "line": item.line,
        "end_line": item.end_line,
    }


def _show(items: list[dict[str, Any]]) -> None:
    lines = []
    for item in items:
        location = item["path"]
        if "line" in item:
            location += f":{item['line']}"
            if "end_line" in item:
                location += f"-{item['end_line']}"
        detail = item.get("snippet") or item.get("name")
        lines.append(f"{location}  {detail}" if detail else location)
    emit({"items": items}, human="\n".join(lines) or "No matches.")


@code_app.command("outline")
def code_outline(file: Path = typer.Argument(..., exists=True, dir_okay=False)) -> None:
    """List definitions and their source line ranges in a file."""
    from potpie_parsing.workspace import outline

    with contract():
        _show([_symbol(item) for item in outline(file.expanduser())])


@code_app.command("symbols")
def code_symbols(
    query: str = typer.Argument(...),
    root: Path = typer.Option(Path("."), "--root", exists=True, file_okay=False),
    limit: int = typer.Option(20, "--limit", min=1, max=200),
) -> None:
    """Find definitions by name in a workspace."""
    from potpie_parsing.workspace import find_symbols

    with contract():
        query = require_text(
            query, argument="query", example="potpie code symbols auth"
        )
        _show([_symbol(item) for item in find_symbols(root.expanduser(), query, limit)])


@code_app.command("search")
def code_search(
    query: str = typer.Argument(...),
    root: Path = typer.Option(Path("."), "--root", exists=True, file_okay=False),
    limit: int = typer.Option(20, "--limit", min=1, max=200),
    paths: bool = typer.Option(
        False, "--paths", help="Search paths instead of contents."
    ),
) -> None:
    """Search workspace paths or text with the local lexical index."""
    from potpie_parsing.workspace import build_index, outline

    with contract():
        query = require_text(
            query, argument="query", example="potpie code search retry"
        )
        root = root.expanduser()
        index = build_index(str(root))
        if paths:
            _show(
                [
                    {"path": hit.path, "score": hit.score}
                    for hit in index.search_files(query, limit)
                ]
            )
            return
        items = []
        definitions: dict[str, list[Any]] = {}
        for hit in index.search_content(query, limit):
            item = {
                "path": hit.path,
                "line": hit.line,
                "snippet": hit.snippet,
                "score": hit.score,
            }
            if hit.path not in definitions:
                try:
                    definitions[hit.path] = outline(root / hit.path)
                except ValueError:
                    definitions[hit.path] = []
            enclosing = min(
                (
                    symbol
                    for symbol in definitions[hit.path]
                    if symbol.line <= hit.line <= symbol.end_line
                ),
                key=lambda symbol: symbol.end_line - symbol.line,
                default=None,
            )
            if enclosing is not None:
                item["symbol"] = enclosing.name
            items.append(item)
        _show(items)
