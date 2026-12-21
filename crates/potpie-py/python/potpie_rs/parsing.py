"""Unified native ``potpie-parsing`` shim exported from the single ``potpie_rs._native`` binary (C3)."""

from __future__ import annotations

from potpie_rs._native import parsing as _parsing

ParsedDocument = _parsing.ParsedDocument
ParseReceipt = _parsing.ParseReceipt
ParsingError = _parsing.ParsingError
Symbol = _parsing.Symbol
WorkspaceSearchIndex = _parsing.WorkspaceSearchIndex
build_workspace_index = _parsing.build_workspace_index
discover_documents = _parsing.discover_documents
document_formats = _parsing.document_formats
extract_graph = _parsing.extract_graph
find_symbols = _parsing.find_symbols
outline = _parsing.outline
parse_bytes = _parsing.parse_bytes
parse_path = _parsing.parse_path
parse_path_with_spans = _parsing.parse_path_with_spans
payload_sections = _parsing.payload_sections
read_dir = _parsing.read_dir

__all__ = [
    "ParseReceipt",
    "ParsedDocument",
    "ParsingError",
    "Symbol",
    "WorkspaceSearchIndex",
    "build_workspace_index",
    "discover_documents",
    "document_formats",
    "extract_graph",
    "find_symbols",
    "outline",
    "parse_bytes",
    "parse_path",
    "parse_path_with_spans",
    "payload_sections",
    "read_dir",
]
