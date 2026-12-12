"""Typed-client and Potpie-service CLI command surface.

One Typer sub-app (or top-level command set) per ``cli-flow.md`` command group,
routing context operations through ``EngineClient`` and root-owned operations
through finite Potpie services. Assembled into the root app by ``build_app``
(see ``potpie/cli/main.py``).

Each command module loads on first use: one invocation runs one command, and
importing every group to reach it costs more than the command itself.
"""

from __future__ import annotations

from importlib import import_module
from types import ModuleType

__all__ = [
    "auth",
    "bootstrap",
    "cloud",
    "daemon",
    "graph",
    "host",
    "ledger",
    "pots",
    "query",
    "resource",
    "skills",
]


def __getattr__(name: str) -> ModuleType:
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return import_module(f"{__name__}.{name}")
