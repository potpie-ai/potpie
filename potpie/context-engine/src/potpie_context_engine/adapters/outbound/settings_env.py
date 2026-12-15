"""Environment-backed ContextEngineSettingsPort."""

import os
import platform
import sys
from pathlib import Path

from potpie_context_engine.domain.ports.settings import ContextEngineSettingsPort


_NEO4J_URL_VARS = (
    "CONTEXT_ENGINE_NEO4J_URI",
    "CONTEXT_ENGINE_NEO4J_URL",
    "NEO4J_URI",
    "NEO4J_URL",
)


def context_engine_graph_db_backend() -> str:
    v = (os.getenv("GRAPH_DB_BACKEND") or "").strip().lower()
    if v:
        return v
    # A deployment that ran on the old Neo4j default would otherwise start on
    # an empty local graph without noticing.
    leftover = [name for name in _NEO4J_URL_VARS if (os.getenv(name) or "").strip()]
    if leftover:
        raise ValueError(
            f"{leftover[0]} is set but GRAPH_DB_BACKEND is not. Potpie no longer "
            "supports Neo4j. Rebuild the graph as "
            "spec/decisions/ADR-0013-remove-neo4j-graph-backend.md describes, "
            "then set GRAPH_DB_BACKEND and remove the Neo4j settings."
        )
    # FalkorDB publishes no Windows or Intel macOS graph module.
    intel_mac = sys.platform == "darwin" and platform.machine() == "x86_64"
    return "ladybug" if sys.platform == "win32" or intel_mac else "falkordb"


def context_engine_falkordb_url() -> str | None:
    v = (
        os.getenv("CONTEXT_ENGINE_FALKORDB_URL") or os.getenv("FALKORDB_URL") or ""
    ).strip()
    return v or None


def context_engine_falkordb_graph_name() -> str:
    v = (
        os.getenv("CONTEXT_ENGINE_FALKORDB_GRAPH_NAME")
        or os.getenv("FALKORDB_GRAPH_NAME")
        or ""
    ).strip()
    return v or "context_graph"


def context_engine_falkordb_mode() -> str:
    v = (
        (os.getenv("CONTEXT_ENGINE_FALKORDB_MODE") or os.getenv("FALKORDB_MODE") or "")
        .strip()
        .lower()
    )
    return v or "lite"


def context_engine_falkordb_lite_path() -> str:
    v = (
        os.getenv("CONTEXT_ENGINE_FALKORDB_LITE_PATH")
        or os.getenv("FALKORDB_LITE_PATH")
        or ""
    ).strip()
    if v:
        return v
    # Home-rooted absolute default (same resolution as the pot store): a
    # relative default lands wherever the daemon's cwd happens to be — e.g.
    # inside site-packages for an installed CLI, wiped on reinstall.
    home = (os.getenv("CONTEXT_ENGINE_HOME") or "").strip()
    base = Path(home).expanduser() if home else Path.home() / ".potpie"
    return str(base / "context_graph" / "falkordb.db")


def context_engine_ladybug_path() -> str:
    value = (os.getenv("CONTEXT_ENGINE_LADYBUG_PATH") or "").strip() or (
        os.getenv("LADYBUG_PATH") or ""
    ).strip()
    if value:
        return value
    home = (os.getenv("CONTEXT_ENGINE_HOME") or "").strip()
    base = Path(home).expanduser() if home else Path.home() / ".potpie"
    return str(base / "context_graph" / "ladybug.db")


class EnvContextEngineSettings(ContextEngineSettingsPort):
    def is_enabled(self) -> bool:
        raw = os.getenv("CONTEXT_GRAPH_ENABLED")
        if raw is None:
            return True
        s = raw.strip().lower()
        if s in ("0", "false", "no", "off", ""):
            return False
        return s in ("1", "true", "yes", "on")

    def graph_db_backend(self) -> str:
        return context_engine_graph_db_backend()

    def falkordb_url(self) -> str | None:
        return context_engine_falkordb_url()

    def falkordb_graph_name(self) -> str:
        return context_engine_falkordb_graph_name()

    def falkordb_mode(self) -> str:
        return context_engine_falkordb_mode()

    def falkordb_lite_path(self) -> str:
        return context_engine_falkordb_lite_path()

    def ladybug_path(self) -> str:
        return context_engine_ladybug_path()

    def backfill_max_prs_per_run(self) -> int:
        raw = os.getenv("CONTEXT_GRAPH_BACKFILL_MAX_PRS_PER_RUN", "100").strip()
        try:
            n = int(raw)
        except ValueError:
            n = 100
        return max(1, min(n, 500))
