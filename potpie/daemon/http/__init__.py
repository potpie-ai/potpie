"""Browser-facing HTTP adapters for the canonical local daemon.

The graph explorer under ``ui`` needs the ``potpie[ui]`` extra. This package
itself imports none of it, so the daemon and ``potpie ui`` can ask here
whether the explorer is installed before importing it.
"""

from __future__ import annotations

import importlib.util

#: What the ``ui`` extra adds for the explorer's server.
UI_PACKAGES = ("fastapi", "starlette", "uvicorn")

#: How to get the explorer, for installs made without the ``ui`` extra.
UI_INSTALL_HINT = (
    "install it with 'uv tool install \"potpie[ui]\"' (or 'pip install \"potpie[ui]\"'; "
    "keep any other extras you use), then run 'potpie daemon restart' and 'potpie ui'"
)


def ui_installed() -> bool:
    """Whether this environment can serve the graph explorer."""
    return all(importlib.util.find_spec(name) is not None for name in UI_PACKAGES)


__all__ = ["UI_INSTALL_HINT", "UI_PACKAGES", "ui_installed"]
