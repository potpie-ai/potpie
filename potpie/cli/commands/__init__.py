"""Typed-client and Potpie-service CLI command surface.

One Typer sub-app (or top-level command set) per command group,
routing context operations through ``EngineClient`` and root-owned operations
through finite Potpie services. Assembled into the root app by ``build_app``
(see ``potpie/cli/main.py``).

The command modules are not imported here: one invocation runs one command,
and importing every group to reach it costs more than the command itself.
"""

from __future__ import annotations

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
