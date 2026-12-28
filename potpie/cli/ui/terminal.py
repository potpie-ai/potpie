"""How this invocation writes to its streams, importable without Rich."""

from __future__ import annotations

import io
import os
import sys


def configure_output_streams() -> None:
    """Emit UTF-8 even when Windows pipes default to a legacy code page.

    Reconfigure in place so existing consoles keep the same streams. In-memory
    streams supplied by callers already accept Unicode and need no encoder.
    Escape malformed Unicode rather than failing after a command has completed.
    """
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")


def env_flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in ("1", "true", "yes")


def rich_ui_enabled(*, as_json: bool) -> bool:
    """Rich styling when stderr/stdout is a TTY (Cursor often has non-TTY stdin)."""
    if as_json:
        return False
    if env_flag("POTPIE_PLAIN"):
        return False
    if env_flag("POTPIE_FORCE_UI"):
        return True
    if os.getenv("TERM", "").strip().lower() == "dumb":
        return False
    return sys.stderr.isatty() or sys.stdout.isatty()


__all__ = ["configure_output_streams", "env_flag", "rich_ui_enabled"]
