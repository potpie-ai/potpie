"""``PotManagementService`` — the control-plane service.

The control plane for pots and sources: the active-pot pointer, pot lifecycle
(create/use/rename/reset/archive), the source registry, and graph readiness
rollup. It is the half of ``context_status`` that is *not* graph data.

A **pot** is the workspace/tenant boundary — every query, source, record,
claim, and graph operation is scoped to exactly one pot.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Mapping, Protocol

from potpie_context_engine.core.lifecycle import StepResult


@dataclass(frozen=True, slots=True)
class PotInfo:
    """One pot in the control plane."""

    pot_id: str
    name: str
    active: bool = False
    #: Terminal lifecycle state, enforced rather than decorative: an archived
    #: pot cannot be selected, renamed, written to, or routed to, and archiving
    #: cleared its graph state and stored documents.
    archived: bool = False
    created_at: datetime | None = None
    #: Only meaningful on a ``create_pot`` answer. ``create`` reuses a live pot
    #: of the same name (so ``setup`` can re-run), and ``False`` says that is
    #: what happened. ``None`` means the service did not say, which is a
    #: different claim from ``False``.
    created: bool | None = None


@dataclass(frozen=True, slots=True)
class SourceInfo:
    """A source registered to a pot (repo, integration binding, …)."""

    source_id: str
    kind: str  # repo | github | linear | ...
    name: str
    location: str | None = None
    """Registered path / remote / owner-repo ref, so harnesses can verify a
    path-or-remote mismatch against the current working tree."""
    last_sync_at: datetime | None = None
    sync_mode: str | None = None
    status: str = "unknown"  # ok | stale | error | unknown


@dataclass(frozen=True, slots=True)
class PotRepoSource:
    """A repo source joined to the pot that owns it: one row of the repo→pot index.

    Resolving "which pot owns this working tree" needs the registered refs of
    every live pot together with the pot's identity. Asking pot by pot costs one
    ``list_sources`` call per pot; the index answers it in one.
    """

    pot_id: str
    pot_name: str
    name: str
    location: str | None = None


@dataclass(frozen=True, slots=True)
class PotAggregateStatus:
    """Control-plane half of ``context_status``."""

    active_pot: PotInfo | None
    pot_count: int = 0
    sources: tuple[SourceInfo, ...] = ()
    backend_ready: bool = False
    detail: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


class PotManagementService(Protocol):
    """Control plane for pots, the active pot, and the source registry."""

    # --- lifecycle ----------------------------------------------------------
    def init(self, *, mode: str, backend: str) -> StepResult:
        """Provision the control-plane state store for this mode/backend and run
        migrations to head (the setup seam). The flat-file POC self-creates; the
        real local state DB (SQLite + migrations) runs schema setup here. Pot
        creation itself is a separate step (``create_pot``)."""
        ...

    # --- pots ---------------------------------------------------------------
    def list_pots(self) -> list[PotInfo]: ...

    def active_pot(self) -> PotInfo | None: ...

    def create_pot(
        self, *, name: str, repo: str | None = None, use: bool = False
    ) -> PotInfo: ...

    def use_pot(self, *, ref: str) -> PotInfo:
        """Set the active pot by id-or-name. Refuses an archived pot."""
        ...

    def rename_pot(self, *, ref: str, new_name: str) -> PotInfo:
        """Rename a live pot. Refuses a name another live pot uses or one that
        equals any pot's id."""
        ...

    def archive_pot(self, *, ref: str) -> PotInfo:
        """Retire a live pot. Archived pots drop out of ref resolution and the
        repo→pot index; callers clear the pot's graph state and stored
        documents first."""
        ...

    # --- sources ------------------------------------------------------------
    def add_source(
        self, *, pot_id: str, kind: str, location: str, name: str | None = None
    ) -> SourceInfo: ...

    def list_sources(self, *, pot_id: str) -> list[SourceInfo]: ...

    def list_repo_sources(self) -> list[PotRepoSource]:
        """Every live pot's repo sources, joined to their pot, in one call.

        This is the repo→pot index. Matching a working tree against it stays
        with the caller: whether a registered parent directory contains the
        current directory, or which git remote the tree has, is a client-side
        fact.
        """
        ...

    def source_status(self, *, pot_id: str, source_id: str) -> SourceInfo: ...

    def remove_source(self, *, pot_id: str, source_id: str) -> bool:
        """Remove a source from the pot and report whether it was there."""
        ...

    # --- per-pot settings ---------------------------------------------------
    def pot_settings(self, *, pot_id: str) -> dict[str, str]:
        """The pot's own setting values, keyed by setting name."""
        ...

    def set_pot_setting(self, *, pot_id: str, key: str, value: str) -> None: ...

    def unset_pot_setting(self, *, pot_id: str, key: str) -> bool:
        """Remove one pot setting; report whether it was there."""
        ...

    # --- repo-local routing defaults ----------------------------------------
    def repo_default(self, *, repo: str) -> str | None:
        """Return the locally preferred pot id for a repo identity, if set."""
        ...

    def set_repo_default(self, *, repo: str, pot_id: str) -> None:
        """Persist the locally preferred pot id for a repo identity."""
        ...

    def clear_repo_default(self, *, repo: str) -> bool:
        """Clear the locally preferred pot id for a repo identity."""
        ...

    def list_repo_defaults(self) -> dict[str, str]:
        """Return all locally persisted repo identity -> pot id defaults."""
        ...

    # --- rollup -------------------------------------------------------------
    def aggregate_status(self, *, pot_id: str | None = None) -> PotAggregateStatus:
        """Control-plane status for ``context_status`` (active pot, sources,
        readiness). ``None`` uses the active pot."""
        ...


__all__ = [
    "PotAggregateStatus",
    "PotInfo",
    "PotManagementService",
    "PotRepoSource",
    "SourceInfo",
]
