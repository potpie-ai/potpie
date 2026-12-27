"""Claim-query port for the graph read-surface readers.

Each reader needs a small, well-defined query surface against the canonical
:RELATES_TO claim store. Rather than coupling every reader to one graph store
directly, we expose a port:

    ClaimQueryPort.find_claims(...) -> list[ClaimRow]

The port deliberately speaks in canonical claim properties (the same
ones the canonical writer emits). Contract metadata is exposed as typed
``ClaimRow`` fields; ``properties`` is only for non-contract extras and
computed read annotations.
"""

from __future__ import annotations

import inspect
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol, runtime_checkable

from potpie_context_engine.core.claim_storage import StoredClaimSource


@dataclass(frozen=True, slots=True)
class ClaimRow:
    """One canonical :RELATES_TO edge as the readers see it.

    V1.5 claim metadata is first-class. Backends should hydrate these fields
    directly rather than requiring callers to spelunk in ``properties``.
    """

    pot_id: str
    predicate: str
    subject_key: str
    object_key: str
    valid_at: datetime | None = None
    invalid_at: datetime | None = None
    evidence_strength: str = "stated"
    source_system: str | None = None
    source_ref: str | None = None
    fact: str | None = None
    properties: Mapping[str, Any] = field(default_factory=dict)
    fact_embedding: tuple[float, ...] | None = None
    # --- V1.5 first-class claim metadata -------------------------------------
    claim_key: str | None = None
    subgraph: str | None = None
    truth: str | None = None
    confidence: float | None = None
    description: str | None = None
    environment: str | None = None
    observed_at: datetime | None = None
    valid_until: datetime | None = None
    mutation_id: str | None = None
    source_refs: tuple[str, ...] = ()
    evidence: tuple[Mapping[str, Any], ...] = ()
    graph_contract_version: str | None = None
    ontology_version: str | None = None
    record_id: str = ""
    retired: bool = False
    temporal_diagnostics: Mapping[str, str] = field(default_factory=dict)
    """Read evidence about malformed legacy values; never authored claim data."""
    stored_source: StoredClaimSource | None = field(
        default=None, compare=False, repr=False
    )
    """Lossless embedded source fields; excluded from graph/journal/snapshot schemas."""


@dataclass(frozen=True, slots=True)
class AllowedSources:
    """The sources a host allows for one read: integer ids and repository names.

    An element is shown only when every source it records is allowed; see
    ``repository_visibility.is_hidden``. Empty allows nothing: a read that
    filters nothing passes ``None`` instead.
    """

    ids: frozenset[int] = frozenset()
    repositories: frozenset[str] = frozenset()
    #: Every source is allowed but the hidden ones: the host names no allow
    #: list, only repositories removed from the pot.
    any_source: bool = False
    #: Repositories never allowed, whatever the lists say: removed from the pot.
    hidden_repositories: frozenset[str] = frozenset()
    #: The host names sources by id: what records a repository but no source
    #: id is an untagged import, hidden until it is written again with one.
    require_source_ids: bool = False
    #: Who is reading, when notes are their authors' own: a note, or a plan
    #: tied to no source, is shown only to an author it records, and one
    #: with no verified author to no one.
    viewer: str | None = None
    #: The reader may read every source the pot's imports can have come
    #: from. Documents record no source, so a filtered read shows them only
    #: then.
    whole_pot: bool = False
    #: The read feeds new work (an agent's turn), not the author's archive:
    #: a note shows only when its run recorded every source it used.
    complete_notes_only: bool = False
    #: Sources the reader may not open whose admin opened some kinds of
    #: claim to them, as ``(source id, predicate)`` and ``(repository,
    #: predicate)`` pairs. Only a claim asked about with its predicate passes
    #: through one, and it is shown as its structure alone; see
    #: ``repository_visibility.opened_only``.
    opened_ids: frozenset[tuple[int, str]] = frozenset()
    opened_repositories: frozenset[tuple[str, str]] = frozenset()
    #: A claim query finds only what shows through an opened source, so the
    #: reader's own claims do not fill its page.
    only_opened: bool = False

    def allows_id(self, source_id: int, predicate: str | None = None) -> bool:
        return (
            self.any_source
            or source_id in self.ids
            or (predicate is not None and (source_id, predicate) in self.opened_ids)
        )

    def allows_repository(self, name: str, predicate: str | None = None) -> bool:
        return name not in self.hidden_repositories and (
            self.any_source
            or name in self.repositories
            or (predicate is not None and (name, predicate) in self.opened_repositories)
        )


@dataclass(frozen=True, slots=True)
class ClaimQueryFilter:
    """Filter spec the reader hands to the port.

    All fields are optional; the implementation interprets an empty
    field as "no filter on this axis". The port is responsible for
    short-circuiting hopeless filters (e.g. empty ``predicate_in`` plus
    ``include_invalidated=False`` always returns an empty list).
    """

    pot_id: str
    predicate_in: tuple[str, ...] = ()
    subject_key_in: tuple[str, ...] = ()
    object_key_in: tuple[str, ...] = ()
    claim_key_in: tuple[str, ...] = ()
    record_id_in: tuple[str, ...] = ()
    subgraph_in: tuple[str, ...] = ()
    subgraph_not_in: tuple[str, ...] = ()
    mutation_id_in: tuple[str, ...] = ()
    source_ref_in: tuple[str, ...] = ()
    subject_label: str | None = None  # filter by Entity label
    object_label: str | None = None
    valid_at_after: datetime | None = None
    valid_at_before: datetime | None = None
    include_invalidated: bool = False
    include_retired: bool = False
    as_of: datetime | None = None
    source_system_in: tuple[str, ...] = ()
    limit: int | None = None
    # When set, the port runs a native vector query and returns
    # candidates ordered by similarity. Cosine distance scores are
    # stamped onto ``ClaimRow.properties["semantic_similarity"]``.
    fact_query: str | None = None
    # Deterministic identity substrings applied before ``limit``. These are
    # canonical variants such as ``pr-1074`` and ``/pull/1074``; callers still
    # verify boundary-aware identity matching after hydration.
    exact_text_in: tuple[str, ...] = ()
    exact_text_pattern: str | None = None
    environment_in: tuple[str, ...] = ()
    truth_in: tuple[str, ...] = ()
    endpoint_label: str | None = None
    # Set only for a port that declares ``hides_in_query``: it leaves out,
    # inside its own query, claims these sources do not show.
    allowed: AllowedSources | None = None

    def __post_init__(self) -> None:
        # A bound without an offset means UTC. Entity search builds this filter
        # from the caller's dates, and the time filter refuses naive ones.
        for field_name in ("as_of", "valid_at_after", "valid_at_before"):
            value = getattr(self, field_name)
            if value is not None and value.tzinfo is None:
                object.__setattr__(self, field_name, value.replace(tzinfo=timezone.utc))


@runtime_checkable
class ClaimQueryPort(Protocol):
    """Read-only query surface against canonical claim edges."""

    def find_claims(self, filter_: ClaimQueryFilter) -> list[ClaimRow]: ...

    def entity_labels(
        self, *, pot_id: str, entity_keys: Iterable[str]
    ) -> Mapping[str, tuple[str, ...]]:
        """Bulk-lookup labels for the given entity keys.

        Readers use this to filter results by canonical label
        (``Service`` / ``Person`` / ``Decision`` / …) without making
        per-row round-trips.
        """
        ...

    def entity_properties(self, *, pot_id: str, entity_key: str) -> Mapping[str, Any]:
        """Lookup stored entity metadata such as name, summary, and description."""
        ...


@runtime_checkable
class AsyncClaimQueryPort(Protocol):
    """Async-native counterpart for hosted database drivers."""

    async def find_claims_async(self, filter_: ClaimQueryFilter) -> list[ClaimRow]: ...

    async def entity_labels_async(
        self, *, pot_id: str, entity_keys: Iterable[str]
    ) -> Mapping[str, tuple[str, ...]]: ...

    async def entity_properties_async(
        self, *, pot_id: str, entity_key: str
    ) -> Mapping[str, Any]: ...


__all__ = [
    "AllowedSources",
    "AsyncClaimQueryPort",
    "ClaimQueryFilter",
    "ClaimQueryPort",
    "ClaimRow",
]


def entity_properties_many(
    query: ClaimQueryPort,
    *,
    pot_id: str,
    entity_keys: Iterable[str],
    include_retired: bool = False,
) -> Mapping[str, Mapping[str, Any]]:
    """Bulk optional capability; legacy/custom ports retain their read contract.

    ``include_retired`` reaches only a port whose bulk read names it; others
    leave retired entities out, as before.
    """
    keys = tuple(dict.fromkeys(entity_keys))
    bulk = getattr(query, "entity_properties_many", None)
    if callable(bulk):
        extra = (
            {"include_retired": True}
            if include_retired and takes_keyword(bulk, "include_retired")
            else {}
        )
        return bulk(pot_id=pot_id, entity_keys=keys, **extra)
    return {key: query.entity_properties(pot_id=pot_id, entity_key=key) for key in keys}


def takes_keyword(fn: Any, name: str) -> bool:
    """Whether ``fn`` names ``name`` as a parameter that takes a keyword.

    ``**kwargs`` does not count: a wrapper may forward it to a method that
    does not take ``name``.
    """
    try:
        param = inspect.signature(fn).parameters.get(name)
    except (TypeError, ValueError):
        return False
    return param is not None and param.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )
