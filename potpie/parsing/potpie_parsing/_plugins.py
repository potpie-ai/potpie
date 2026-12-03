"""Explicit process-local third-party document parsers."""

from __future__ import annotations

import json
import hashlib
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any, Protocol

from parsing import parsing_rs as _native

ReferenceResolver = Callable[[str], str | None]


@dataclass(frozen=True, slots=True)
class ParseOptions:
    allow_degraded: bool = False


class Parser(Protocol):
    name: str
    extensions: tuple[str, ...]

    def parse(
        self, data: bytes, ref: str, options: ParseOptions
    ) -> _native.ParsedDocument | dict[str, Any]: ...


@dataclass(frozen=True, slots=True)
class _Registration:
    parser: Parser
    override: bool


_lock = threading.Lock()
_parsers: dict[str, _Registration] = {}


def register_parser(parser: Parser, *, override: bool = False) -> None:
    """Register a parser for this process. Native parsing takes priority by default."""
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", parser.name):
        raise ValueError(
            "Use a lowercase parser name made of letters, digits, and hyphens."
        )
    extensions = tuple(extension.lower().lstrip(".") for extension in parser.extensions)
    if not extensions or any(
        not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,31}", extension)
        for extension in extensions
    ):
        raise ValueError("Declare one or more file extensions.")
    with _lock:
        if not override and any(extension in _parsers for extension in extensions):
            raise ValueError("A parser already claims one of these extensions.")
        registration = _Registration(parser, override)
        _parsers.update(dict.fromkeys(extensions, registration))


def enable_parser(name: str, *, override: bool = False) -> None:
    """Load one explicitly selected potpie_parsing.parsers entry point."""
    matches = tuple(entry_points(group="potpie_parsing.parsers", name=name))
    if len(matches) != 1:
        raise ValueError(f"Expected one installed parser entry point named {name!r}.")
    factory = matches[0].load()
    register_parser(factory(), override=override)


def formats() -> list[dict[str, Any]]:
    result = [{"name": name, "origin": "rust"} for name in _native.document_formats()]
    with _lock:
        parsers: dict[str, list[str]] = {}
        for extension, registration in _parsers.items():
            parsers.setdefault(registration.parser.name, []).append(extension)
    return result + [
        {"name": name, "origin": "python", "extensions": sorted(extensions)}
        for name, extensions in sorted(parsers.items())
    ]


def _registration(filename: str | Path) -> _Registration | None:
    extension = Path(filename).suffix.lower().lstrip(".")
    with _lock:
        return _parsers.get(extension)


def _plugin_payload(
    registration: _Registration, data: bytes, filename: str | Path, allow_degraded: bool
) -> bytes:
    parsed = registration.parser.parse(
        data, str(filename), ParseOptions(allow_degraded)
    )
    if isinstance(parsed, _native.ParsedDocument):
        parsed = {
            "skipped_pages": parsed.skipped_pages,
            "sections": [
                {
                    "title": section["title"],
                    "text": "\n\n".join(chunk["text"] for chunk in section["chunks"]),
                }
                for section in parsed.to_dict()["sections"]
            ],
        }
    try:
        return json.dumps(parsed, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        error = _native.ParsingError(
            "The registered parser returned invalid section data."
        )
        error.code = "resource_document_invalid"
        error.skipped_pages = []
        raise error from exc


def _run_with_parser(filename, data, allow_degraded, native, plugin):
    registration = _registration(filename)
    if not registration or not registration.override:
        try:
            return native()
        except _native.ParsingError as exc:
            if registration is None or exc.code != "resource_format_unsupported":
                raise
    return plugin(
        registration.parser.name,
        _plugin_payload(registration, data, filename, allow_degraded),
    )


def parse_bytes(
    filename: str | Path | bytes,
    data: bytes | None = None,
    *,
    allow_degraded: bool = False,
    media_type: str | None = None,
    ref: str | None = None,
) -> _native.ParsedDocument:
    """Parse named file bytes or a fetched payload with its media type and source ref."""
    if isinstance(filename, bytes):
        if data is not None or media_type is None or not ref:
            raise TypeError("Pass fetched bytes with media_type and ref.")
        return _native.parse_payload(filename, media_type, ref)
    if data is None or media_type is not None or ref is not None:
        raise TypeError("Pass a filename followed by its bytes.")
    return _run_with_parser(
        filename,
        data,
        allow_degraded,
        lambda: _native.parse_bytes(filename, data, allow_degraded=allow_degraded),
        _native.parse_plugin_document,
    )


def parse_path(
    source: str | Path, *, allow_degraded: bool = False
) -> _native.ParsedDocument:
    if _registration(source) is None:
        return _native.parse_path(source, allow_degraded=allow_degraded)
    return parse_bytes(
        source, _native.read_source_bytes(source), allow_degraded=allow_degraded
    )


def parse_bytes_to_directory(
    filename: str | Path,
    data: bytes,
    output: str | Path,
    *,
    allow_degraded: bool = False,
    reference_resolver: ReferenceResolver | None = None,
) -> _native.ParseReceipt:
    return _run_with_parser(
        filename,
        data,
        allow_degraded,
        lambda: _native.parse_bytes_to_directory(
            filename,
            data,
            output,
            allow_degraded=allow_degraded,
            reference_resolver=reference_resolver,
        ),
        lambda name, payload: _native.stage_plugin_document(
            name,
            payload,
            output,
            reference_resolver(hashlib.sha256(data).hexdigest())
            if reference_resolver is not None
            else None,
        ),
    )


def parse_to_directory(
    source: str | Path,
    output: str | Path,
    *,
    allow_degraded: bool = False,
    reference_resolver: ReferenceResolver | None = None,
) -> _native.ParseReceipt:
    if _registration(source) is None:
        return _native.parse_to_directory(
            source,
            output,
            allow_degraded=allow_degraded,
            reference_resolver=reference_resolver,
        )
    return parse_bytes_to_directory(
        source,
        _native.read_source_bytes(source),
        output,
        allow_degraded=allow_degraded,
        reference_resolver=reference_resolver,
    )
