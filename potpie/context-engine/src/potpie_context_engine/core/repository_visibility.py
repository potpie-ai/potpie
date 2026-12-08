"""Which repositories an element came from, and hiding the ones a host names.

A host that fills a pot from repositories can lose the right to read one of
them. It then names that repository as hidden for a request, and the read
surface leaves out what is known only from hidden repositories. The engine
stores no hiding decision: it records, on every node and claim, the list of
repositories that contributed to it, and applies the host's answer on read.

An element is hidden only when every source it names is a hidden repository.
Something also known from a visible repository stays visible, and so does
something a write tied to no repository touched, or that was stored before
repositories were recorded.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from typing import Any

from .graph_journal import CommitReceipt, FieldValue, RecordChange
from .ports.claim_query import (
    ClaimQueryFilter,
    ClaimQueryPort,
    entity_properties_many,
)
from .reconciliation import MutationBatch
from .repository_identity import normalize_repo_ref

#: The stored list of contributing repositories, each ``host/owner/repo``.
REPOSITORIES_PROPERTY = "prov_repositories"

#: Recorded for a write the host ties to no repository (a person's own note,
#: say). It is never a hidden repository, so what carries it is never hidden.
#: Upper case, so no normalized repository can equal it.
NO_REPOSITORY = "NONE"

#: Stands in for a previous value a reader may not see.
WITHHELD = FieldValue(True, "[redacted]")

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
        if item
        and (normalized := item if item == NO_REPOSITORY else normalize_repo_ref(item))
    }
    return sorted(merged)


def record_repositories(
    batch: MutationBatch,
    *,
    pot_id: str,
    source: Callable[[str], str | None] | None,
    query: ClaimQueryPort,
) -> None:
    """Set each written element's repositories: those it has plus this write's.

    Runs inside the preparation's revision-checked read, after claim
    assertions are resolved, so a concurrent write cannot drop a repository.
    The stored list always replaces whatever the payload carried under the
    same property: only the host's ``source`` can add to it. A host that names
    no ``source`` records nothing.
    """
    if source is None:
        for item in (*batch.entity_upserts, *batch.edge_upserts):
            item.properties.pop(REPOSITORIES_PROPERTY, None)
        return
    incoming = normalize_repo_ref(source(pot_id) or "") or NO_REPOSITORY
    entities = entity_properties_many(
        query,
        pot_id=pot_id,
        entity_keys=[item.entity_key for item in batch.entity_upserts],
    )
    for item in batch.entity_upserts:
        item.properties[REPOSITORIES_PROPERTY] = _extended(
            entities.get(item.entity_key), incoming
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
        edge.properties[REPOSITORIES_PROPERTY] = _extended(
            row.properties if row else None, incoming
        )


def _extended(stored: Mapping[str, Any] | None, incoming: str) -> list[str]:
    """What a stored element already names, plus this write.

    An element stored without a list predates recording, so it counts as
    known outside any repository rather than as known only from this write.
    """
    if not stored:
        return [incoming]
    return merge_repositories(repositories_of(stored) or (NO_REPOSITORY,), (incoming,))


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
    return frozenset(
        repository
        for item in lookup(pot_id) or ()
        if item and (repository := normalize_repo_ref(item))
    )


def visible_receipt(
    receipt: CommitReceipt,
    *,
    hidden: Collection[str],
    query: ClaimQueryPort,
    planned: bool = False,
) -> CommitReceipt | None:
    """A commit without its changes to hidden elements; ``None`` if none is left.

    An element is judged as it is stored now, like every other read, so a
    commit shows again once its repository does. One that no longer exists is
    judged by the last state the commit recorded for it, and is left out when
    the commit recorded none.

    The values a commit recorded are judged too, by the repositories the
    element had then: a state known only from hidden repositories is left
    out even when a visible repository touched the element later. The
    journal keeps those repositories only where the commit changed them, so
    where it did not, the element is shown only if none of its repositories
    is hidden now.
    """
    changes = (*receipt.semantic_changes, *receipt.audit_changes)
    if not hidden:
        return receipt
    if not changes:
        # Nothing in it shows, like any commit whose changes are all hidden.
        return None
    records = [(c.record_id, c.kind, c.logical_key) for c in changes] + [
        (c["record_id"], c["kind"], c["logical_key"]) for c in receipt.display_context
    ]
    claim_ids = tuple(id_ for id_, kind, _ in records if kind != "entity")
    # An empty id filter would read every claim of the pot.
    rows = (
        query.find_claims(
            ClaimQueryFilter(
                pot_id=receipt.pot_id,
                record_id_in=claim_ids,
                include_invalidated=True,
                include_retired=True,
            )
        )
        if claim_ids
        else []
    )
    claims = {row.record_id: row.properties for row in rows}
    # Commit context shortens keys, so endpoints are found by their claims'
    # full keys and matched by record id.
    endpoint_keys = [key for row in rows for key in (row.subject_key, row.object_key)]
    endpoint_keys += [
        record.fields[name]
        for change in changes
        for record in (change.before_record, change.after_record)
        if record is not None
        for name in ("subject_key", "object_key")
        if isinstance(record.fields.get(name), str)
    ]
    entities = entity_properties_many(
        query,
        pot_id=receipt.pot_id,
        entity_keys=[key for _, kind, key in records if kind == "entity"]
        + endpoint_keys,
    )
    entity_keys = {
        props["record_id"]: key
        for key, props in entities.items()
        if props and isinstance(props.get("record_id"), str)
    }
    # Each element's repositories in the states this commit recorded.
    recorded: dict[str, list[tuple[str, ...]]] = {}
    for change in changes:
        states = recorded.setdefault(change.record_id, [])
        for record in (change.before_record, change.after_record):
            if record is not None:
                states.append(repositories_of(record.fields.get("properties")))
        for field in change.fields:
            if field.path == ("properties", REPOSITORIES_PROPERTY):
                states.extend(
                    repositories_of({REPOSITORIES_PROPERTY: side.value})
                    for side in (field.before, field.after)
                    if side.present
                )

    def stored_of(record_id: str, kind: str, logical_key: str, last: Any) -> Any:
        # A missing entity reads as empty on some backends.
        stored = (
            entities.get(logical_key) or None
            if kind == "entity"
            else claims.get(record_id)
        )
        if stored is None and last is not None:
            stored = last.fields.get("properties")
        return stored

    def shown(record_id: str, kind: str, logical_key: str, last: Any) -> bool:
        stored = stored_of(record_id, kind, logical_key, last)
        if stored is None:
            return False
        states = recorded.get(record_id)
        if not states:
            return not any(repo in hidden for repo in repositories_of(stored))
        return not is_hidden(stored, hidden) and not any(
            all(repo in hidden for repo in state) for state in states if state
        )

    def change_shown(change: RecordChange) -> bool:
        last = change.after_record or change.before_record
        return shown(change.record_id, change.kind, change.logical_key, last)

    semantic = tuple(c for c in receipt.semantic_changes if change_shown(c))
    audit = tuple(c for c in receipt.audit_changes if change_shown(c))
    if not semantic and not audit:
        return None
    kept = {c.record_id for c in (*semantic, *audit)}
    contexts = {c["record_id"]: c for c in receipt.display_context}
    # An endpoint's name and labels are shown only if the endpoint is.
    kept.update(
        endpoint
        for context in receipt.display_context
        if context["record_id"] in kept
        for endpoint in context.get("endpoint_record_ids", ())
        if endpoint in contexts
        and shown(
            endpoint,
            contexts[endpoint]["kind"],
            entity_keys.get(endpoint, contexts[endpoint]["logical_key"]),
            None,
        )
    )
    # A previous value came from whoever last wrote it, which the journal
    # does not record. It is withheld if a hidden repository knew the
    # element before or after the commit, or knows it now.
    withheld = {
        c.record_id
        for c in (*semantic, *audit)
        if hidden_knew(
            (
                *recorded.get(c.record_id, ()),
                repositories_of(
                    stored_of(
                        c.record_id,
                        c.kind,
                        c.logical_key,
                        c.after_record or c.before_record,
                    )
                ),
            ),
            hidden,
        )
    }
    renamed = {
        c.record_id
        for c in semantic
        for field in c.fields
        if field.path == ("properties", "name")
    } | {c.record_id for c in semantic if c.action == "create"}

    # A commit that applied no plan (a revert, rollback or repair) writes
    # values whose source is unknown, often earlier ones it restores; its new
    # values are withheld the same way. A plan's own values came from it.
    def withhold(change: RecordChange) -> RecordChange:
        if change.record_id not in withheld:
            return change
        return withhold_values(change, keep_after=planned)

    def context(item: Mapping[str, Any]) -> Mapping[str, Any]:
        # A name this commit did not write may be an earlier one.
        if item["record_id"] in withheld and (
            not planned or item["record_id"] not in renamed
        ):
            return {**item, "name": WITHHELD.value}
        return item

    return replace(
        receipt,
        semantic_changes=tuple(withhold(c) for c in semantic),
        audit_changes=tuple(withhold(c) for c in audit),
        display_context=tuple(
            context(c) for c in receipt.display_context if c["record_id"] in kept
        ),
    )


def hidden_knew(states: Iterable[Iterable[str]], hidden: Collection[str]) -> bool:
    """Whether any of an element's repository lists names a hidden one.

    The one test for withholding values in commits and restore previews.
    """
    return any(repo in hidden for state in states for repo in state)


def withhold_values(change: RecordChange, *, keep_after: bool) -> RecordChange:
    """``change`` with its previous values, and new ones unless kept, withheld."""
    return replace(
        change,
        fields=tuple(
            replace(
                field,
                before=WITHHELD if field.before.present else field.before,
                after=field.after
                if keep_after or not field.after.present
                else WITHHELD,
            )
            for field in change.fields
        ),
        before_record=None,
        after_record=change.after_record if keep_after else None,
    )


def visible_restore(
    changes: Iterable[RecordChange],
    records: Iterable[Any],
    *,
    hidden: Collection[str],
) -> tuple[RecordChange, ...]:
    """A restore's changes as a reader may see them before it is applied.

    A restore writes values whose source is unknown, so for an element a
    hidden repository knows, now or in the state restored, both its current
    and its restored values are withheld. ``records`` are the restore's
    ``before``/``after`` record pairs.
    """
    if not hidden:
        return tuple(changes)
    knew = {
        (pair.after or pair.before).record_id
        for pair in records
        if hidden_knew(
            (
                repositories_of(record.fields.get("properties"))
                for record in (pair.before, pair.after)
                if record is not None
            ),
            hidden,
        )
    }
    return tuple(
        withhold_values(c, keep_after=False) if c.record_id in knew else c
        for c in changes
    )


__all__ = [
    "NO_REPOSITORY",
    "REPOSITORIES_PROPERTY",
    "hidden_for_read",
    "hidden_knew",
    "is_hidden",
    "merge_repositories",
    "record_repositories",
    "visible_receipt",
    "visible_restore",
    "withhold_values",
    "repositories_of",
    "writing",
]
