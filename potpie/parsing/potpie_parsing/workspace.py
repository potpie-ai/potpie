"""Read-only evidence from a checkout and Git reference helpers."""

from parsing.parsing_rs import (
    ContentSearchResultPy as ContentHit,
    FileEntry as FileEntry,
    FileSearchResultPy as FileHit,
    Symbol as Symbol,
    WorkspaceSearchIndex as WorkspaceIndex,
    bare_clone as bare_clone,
    build_workspace_index as build_index,
    discover_documents as discover_documents,
    find_symbols as find_symbols,
    list_files as list_files,
    outline as outline,
)

__all__ = [
    "ContentHit",
    "FileEntry",
    "FileHit",
    "Symbol",
    "WorkspaceIndex",
    "bare_clone",
    "build_index",
    "discover_documents",
    "find_symbols",
    "list_files",
    "outline",
]
