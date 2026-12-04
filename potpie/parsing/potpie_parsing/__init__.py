"""Native parsers for Potpie."""

from parsing.parsing_rs import (
    ParsedDocument as ParsedDocument,
    ParseReceipt as ParseReceipt,
    ParsingError as ParsingError,
    document_formats as document_formats,
    parse_path_with_spans as parse_path_with_spans,
    payload_sections as payload_sections,
    read_dir as read_dir,
)

from ._plugins import (
    ParseOptions as ParseOptions,
    Parser as Parser,
    enable_parser as enable_parser,
    formats as formats,
    parse_bytes as parse_bytes,
    parse_bytes_to_directory as parse_bytes_to_directory,
    parse_path as parse_path,
    parse_to_directory as parse_to_directory,
    register_parser as register_parser,
)


def parse_tree(root, *, allow_degraded=False):
    """Yield parsed documents from an ignore-aware workspace."""
    from pathlib import Path
    from sys import maxsize

    from .workspace import discover_documents

    root = Path(root)
    for relative in discover_documents(root, maxsize):
        yield parse_path(root / relative, allow_degraded=allow_degraded)


def to_import_files(document):
    """Return the legacy import payload for a parsed document."""
    return document.to_import_files()


def write_dir(document, output):
    """Publish a parsed document as a new resource directory."""
    document.write_dir(output)
