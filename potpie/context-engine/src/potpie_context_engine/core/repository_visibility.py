"""Which repositories an element came from, and hiding the ones a host names.

A host that fills a pot from repositories can lose the right to read one of
them. It then names that repository as hidden for a request, and the read
surface leaves out what is known only from hidden repositories. The engine
stores no hiding decision: it records, on every node and claim, the list of
repositories that contributed to it, and applies the host's answer on read.

An element is hidden only when it names at least one repository and every
repository it names is hidden. Something also known from a visible repository
stays visible; something with no repository is never hidden.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from .ports.claim_query import (
    ClaimQueryFilter,
    ClaimQueryPort,
    entity_properties_many,
)
from .reconciliation import MutationBatch
from .repository_identity import normalize_repo_ref

#: The stored list of contributing repositories, each ``host/owner/repo``.
REPOSITORIES_PROPERTY = "prov_repositories"

_WRITING: ContextVar[bool] = ContextVar("potpie_repository_write", default=False)


def repositories_of(properties: Mapping[str, Any] | None) -> tuple[str, ...]:
    """The repositories stored on one element's properties."""
    value = (properties or {}).get(REPOSITORIES_PROPERTY)
    if isinstance(value, str):
        # Some backends keep a list property as its JSON text.
        try:
            value = json.loads(value)
        except ValueError:
            return ()
    if not isinstance(value, (list, tuple)):
        return ()
    return tuple(item for item in value if isinstance(item, str) and item)


def merge_repositories(*groups: Iterable[str | None]) -> list[str]:
    """Every repository of the groups, normalized, once each, in a stable order."""
    merged = {
        normalized
        for group in groups
        for item in group
        if item and (normalized := normalize_repo_ref(item))
    }
    return sorted(merged)


def record_repositories(
    batch: MutationBatch,
    *,
    pot_id: str,
    repository: str | None,
    query: ClaimQueryPort,
) -> None:
    """Set each written element's repositories: those it has plus this write's.

    Runs inside the preparation's revision-checked read, after claim
    assertions are resolved, so a concurrent write cannot drop a repository.
    The stored list always replaces whatever the payload carried under the
    same property: only the host's ``repository`` can add to it.
    """
    incoming = (repository,)
    entities = entity_properties_many(
        query,
        pot_id=pot_id,
        entity_keys=[item.entity_key for item in batch.entity_upserts],
    )
    for item in batch.entity_upserts:
        _set(
            item.properties,
            merge_repositories(
                repositories_of(entities.get(item.entity_key)), incoming
            ),
        )
    kept = [
        edge.resolution.record_id
        for edge in batch.edge_upserts
        if edge.resolution is not None and edge.resolution.existing
    ]
    stored = (
        {
            row.record_id: row
            for row in query.find_claims(
                ClaimQueryFilter(
                    pot_id=pot_id,
                    record_id_in=tuple(kept),
                    include_invalidated=True,
                    include_retired=True,
                )
            )
        }
        if kept
        else {}
    )
    for edge in batch.edge_upserts:
        row = stored.get(edge.resolution.record_id) if edge.resolution else None
        _set(
            edge.properties,
            merge_repositories(
                repositories_of(row.properties if row else None), incoming
            ),
        )


def _set(properties: dict[str, Any], repositories: list[str]) -> None:
    if repositories:
        properties[REPOSITORIES_PROPERTY] = repositories
    else:
        properties.pop(REPOSITORIES_PROPERTY, None)


def is_hidden(properties: Mapping[str, Any] | None, hidden: Collection[str]) -> bool:
    """Whether an element is known only from hidden repositories."""
    if not hidden:
        return False
    repositories = repositories_of(properties)
    return bool(repositories) and all(repo in hidden for repo in repositories)


@contextmanager
def writing() -> Iterator[None]:
    """Run a write: it reads every element, hidden or not.

    A write must see what is stored to extend it rather than duplicate it, so
    ingestion of a hidden repository can resume. Its answer carries only the
    caller's own content.
    """
    token = _WRITING.set(True)
    try:
        yield
    finally:
        _WRITING.reset(token)


def hidden_for_read(lookup: Any, pot_id: str) -> frozenset[str]:
    """The repositories hidden for this read of ``pot_id``; none inside a write."""
    if lookup is None or _WRITING.get():
        return frozenset()
    return frozenset(merge_repositories(lookup(pot_id) or ()))


__all__ = [
    "REPOSITORIES_PROPERTY",
    "hidden_for_read",
    "is_hidden",
    "merge_repositories",
    "record_repositories",
    "repositories_of",
    "writing",
]
