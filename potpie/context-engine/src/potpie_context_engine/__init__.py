"""Potpie Context Engine — the context-bound project-memory library.

Supported imports live in two places:

- ``potpie_context_engine`` (this module) — the context-bound engine factory,
  lifecycle, outcomes, and non-extensible default graph definition.
- ``potpie_context_engine.api`` — stable contract DTOs and ports for
  consumers composing their own runtime (``GraphBackend``,
  ``GraphPlanStorePort``, ``GraphInboxStorePort``, ``GraphService``), and the
  embedding-host builder ``build_graph_runtime`` with the ``GraphRuntime`` it
  returns. ``GraphExtension`` (extension registration) is not public.

Everything under ``potpie_context_engine.domain`` / ``.application`` /
``.adapters`` / ``.bootstrap`` / ``.host`` / ``.benchmarks`` is internal and
may change without notice.

Importing this package must stay dependency-light: no delivery-surface or
backend third-party imports (FastAPI, Typer, MCP, FalkorDB, Neo4j,
SQLAlchemy, Hatchet, OpenTelemetry, Sentry) at module import time.

The names exported here load from their modules on first use, so importing
any submodule, such as ``potpie_context_engine.core.errors``, does not load
the engine facade and the request and result types behind it.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from potpie_context_engine.core.definition import (
        DEFAULT_GRAPH_DEFINITION,
        GraphDefinition,
    )
    from potpie_context_engine.context_engine import (
        ContextEngine,
        ContextIdentity,
        EngineConfig,
        EngineDependencies,
        EngineResource,
        create_engine,
    )
    from potpie_context_engine.outcomes import (
        DependencyError,
        DomainError,
        EngineError,
        EngineLifecycleError,
        Failure,
        Outcome,
        Success,
    )

#: Public name -> the module that defines it.
_EXPORTS: dict[str, str] = {
    "DEFAULT_GRAPH_DEFINITION": "potpie_context_engine.core.definition",
    "GraphDefinition": "potpie_context_engine.core.definition",
    "ContextEngine": "potpie_context_engine.context_engine",
    "ContextIdentity": "potpie_context_engine.context_engine",
    "EngineConfig": "potpie_context_engine.context_engine",
    "EngineDependencies": "potpie_context_engine.context_engine",
    "EngineResource": "potpie_context_engine.context_engine",
    "create_engine": "potpie_context_engine.context_engine",
    "DependencyError": "potpie_context_engine.outcomes",
    "DomainError": "potpie_context_engine.outcomes",
    "EngineError": "potpie_context_engine.outcomes",
    "EngineLifecycleError": "potpie_context_engine.outcomes",
    "Failure": "potpie_context_engine.outcomes",
    "Outcome": "potpie_context_engine.outcomes",
    "Success": "potpie_context_engine.outcomes",
}


def __getattr__(name: str) -> object:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_EXPORTS})


__all__ = [
    "DEFAULT_GRAPH_DEFINITION",
    "ContextEngine",
    "ContextIdentity",
    "DependencyError",
    "DomainError",
    "EngineConfig",
    "EngineDependencies",
    "EngineError",
    "EngineLifecycleError",
    "EngineResource",
    "Failure",
    "GraphDefinition",
    "Outcome",
    "Success",
    "create_engine",
]
