"""``build_code_index``: the profile registry for code retrieval.

    workspace_scan  the Rust workspace index and symbol finder, per checkout
    none            nothing; the code family answers match_mode="disabled"

Adding a retrieval strategy means adding a profile here; it never means
changing the reader or the read trunk.
"""

from __future__ import annotations

from potpie_context_engine.adapters.outbound.code.workspace_scan import (
    WorkspaceScanCodeIndex,
)
from potpie_context_engine.core.ports.code_index import CodeIndexPort, NullCodeIndex

KNOWN_CODE_INDEX_PROFILES: tuple[str, ...] = ("workspace_scan", "none")
DEFAULT_CODE_INDEX_PROFILE = "workspace_scan"


def build_code_index(profile: str | None = None) -> CodeIndexPort:
    name = (profile or DEFAULT_CODE_INDEX_PROFILE).strip().lower().replace("-", "_")
    if name == "workspace_scan":
        return WorkspaceScanCodeIndex()
    if name == "none":
        return NullCodeIndex(detail="code index profile is 'none'")
    raise ValueError(
        f"unknown code index profile {name!r}; known profiles: "
        f"{', '.join(KNOWN_CODE_INDEX_PROFILES)}"
    )


__all__ = [
    "DEFAULT_CODE_INDEX_PROFILE",
    "KNOWN_CODE_INDEX_PROFILES",
    "WorkspaceScanCodeIndex",
    "build_code_index",
]
