"""Runtime configuration for context-engine (port)."""

from typing import Protocol


class ContextEngineSettingsPort(Protocol):
    def is_enabled(self) -> bool:
        """CONTEXT_GRAPH_ENABLED or equivalent."""

    # -- Graph backend selection -------------------------------------------
    # Concrete defaults (not ``...``) so existing implementers keep working
    # without change: anything that doesn't override these reports the
    # default ``falkordb`` backend.
    def graph_db_backend(self) -> str:
        """Which graph backend to use: ``falkordb`` (default), ``ladybug``, etc."""
        return "falkordb"

    def falkordb_url(self) -> str | None:
        """Redis-protocol URL for FalkorDB server/container mode."""
        return None

    def falkordb_graph_name(self) -> str:
        """FalkorDB graph (keyspace) name for the context graph."""
        return "context_graph"

    def falkordb_mode(self) -> str:
        """FalkorDB runtime mode: ``lite`` (default, embedded) or ``server``."""
        return "lite"

    def falkordb_lite_path(self) -> str:
        """Filesystem path for the embedded FalkorDBLite database (lite mode)."""
        return ".potpie/context_graph/falkordb.db"

    def ladybug_path(self) -> str:
        """Filesystem path for the local Ladybug database."""
        return ".potpie/context_graph/ladybug.db"

    def backfill_max_prs_per_run(self) -> int:
        """Max merged PRs to ingest per backfill run (deterministic cap)."""
