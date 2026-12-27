"""Root Potpie daemon process and lifecycle package."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from potpie.daemon.lifecycle import Daemon

__all__ = ["Daemon"]


def __getattr__(name: str) -> object:
    # Loaded on first use: a CLI process that only reads the discovery record
    # must not import the daemon's lifecycle and everything it serves.
    if name == "Daemon":
        from potpie.daemon.lifecycle import Daemon

        return Daemon
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
