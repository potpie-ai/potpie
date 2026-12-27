"""The daemon protocol version range, importable without the operation catalog."""

from __future__ import annotations

PROTOCOL_VERSION = 3
PROTOCOL_MIN_VERSION = PROTOCOL_VERSION
PROTOCOL_MAX_VERSION = PROTOCOL_VERSION

__all__ = ["PROTOCOL_MAX_VERSION", "PROTOCOL_MIN_VERSION", "PROTOCOL_VERSION"]
