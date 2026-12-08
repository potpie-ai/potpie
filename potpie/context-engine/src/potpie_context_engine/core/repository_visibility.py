"""Which sources an element came from, and hiding the ones a host names.

A host that fills a pot from repositories, or other sources, can lose the
right to read one of them. It then names that source as hidden for a request,
and the read surface leaves out what is known only from hidden sources. The
engine stores no hiding decision: it records, on every node and claim, the
sources that contributed to it, and applies the host's answer on read.

A source is recorded two ways: as an opaque integer id the host assigns
(``prov_sources``) and as a normalized repository name (``prov_repositories``).
An element is hidden only when every source it records, of each kind the
reader hides, is hidden. Something also known from a visible source stays
visible, and so does something a write tied to no source touched, or that was
stored before sources were recorded.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from typing import Any

from .graph_journal import CommitReceipt, FieldValue, JournalRecord, RecordChange
from .ports.claim_query import (
    ClaimQueryFilter,
    ClaimQueryPort,
    HiddenSources,
    entity_properties_many,
)
from .reconciliation import MutationBatch
from .repository_identity import normalize_repo_ref

#: The stored list of contributing repositories, each ``host/owner/repo``.
REPOSITORIES_PROPERTY = "prov_repositories"

#: The stored list of contributing source ids, as the host assigned them.
SOURCES_PROPERTY = "prov_sources"

#: Recorded for a write the host ties to no source (a person's own note,
#: say). It is never a hidden repository, so what carries it is never hidden.
#: Upper case, so no normalized repository can equal it.
NO_REPOSITORY = "NONE"

#: The largest source id: graph stores keep ids as signed 64-bit integers.
MAX_SOURCE_ID = 2**63 - 1

#: The most source ids a host may hide for one read.
MAX_HIDDEN_SOURCES = 10_000

#: Stands in for a previous value a reader may not see.
WITHHELD = FieldValue(True, "[redacted]")

_PROVENANCE_PATHS = (
    ("properties", REPOSITORIES_PROPERTY),
    ("properties", SOURCES_PROPERTY),
)

#: What a name kept as JSON text may not hold for graph queries to read it.
_SPLIT = frozenset(',[]"')

_WRITING: ContextVar[bool] = ContextVar("potpie_repository_write", default=False)


def _stored_list(properties: Mapping[str, Any] | None, name: str) -> list:
    value = (properties or {}).get(name)
    if isinstance(value, str):
        # Some backends keep a list property as its JSON text.
        try:
            value = json.loads(value)
        except ValueError:
            return []
    return list(value) if isinstance(value, (list, tuple)) else []


def _unreadable(properties: Mapping[str, Any] | None) -> bool:
    """Whether an element keeps its sources as text graph queries misread.

    Graph queries read a list kept as JSON text by splitting it, so they read
    alike only a list of integer ids, or of names with no escape and none of
    ``,[]"``. Other text leaves the sources unknown, and the element is
    hidden whenever anything is.
    """
    for name, plain in (
        (SOURCES_PROPERTY, lambda i: isinstance(i, int) and not isinstance(i, bool)),
        (REPOSITORIES_PROPERTY, lambda i: isinstance(i, str) and not set(i) & _SPLIT),
    ):
        value = (properties or {}).get(name)
        if not isinstance(value, str):
            continue
        try:
            items = json.loads(value)
        except ValueError:
            return True
        if "\\" in value or not isinstance(items, list) or not all(map(plain, items)):
            return True
    return False


def repositories_of(properties: Mapping[str, Any] | None) -> tuple[str, ...]:
    """The repositories stored on one element's properties."""
    return tuple(
        item
        for item in _stored_list(properties, REPOSITORIES_PROPERTY)
        if isinstance(item, str) and item
    )


def sources_of(properties: Mapping[str, Any] | None) -> tuple[int, ...]:
    """The source ids stored on one element's properties."""
    return tuple(
        item
        for item in _stored_list(properties, SOURCES_PROPERTY)
        if isinstance(item, int) and not isinstance(item, bool)
    )


def checked_source_id(value: Any) -> int | None:
    """A host's source id: ``None`` or a positive integer the stores can hold,
    else an error."""
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not 0 < value <= MAX_SOURCE_ID
    ):
        raise ValueError(
            f"a source id must be a positive integer up to {MAX_SOURCE_ID}, "
            f"not {value!r}"
        )
    return value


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


def record_sources(
    batch: MutationBatch,
    *,
    pot_id: str,
    repository: Callable[[str], str | None] | None,
    source_id: Callable[[str], int | None] | None,
    query: ClaimQueryPort,
) -> None:
    """Set each written element's sources: those it has plus this write's.

    Runs inside the preparation's revision-checked read, after claim
    assertions are resolved, so a concurrent write cannot drop a source.
    The stored lists always replace whatever the payload carried under the
    same properties: only the host's callbacks can add to them. A host that
    names neither callback records nothing.
    """
    for item in (*batch.entity_upserts, *batch.edge_upserts):
        item.properties.pop(REPOSITORIES_PROPERTY, None)
        item.properties.pop(SOURCES_PROPERTY, None)
    if repository is None and source_id is None:
        return
    name = normalize_repo_ref(repository(pot_id) or "") if repository else None
    ident = checked_source_id(source_id(pot_id)) if source_id else None
    entities = entity_properties_many(
        query,
        pot_id=pot_id,
        entity_keys=[item.entity_key for item in batch.entity_upserts],
    )
    for item in batch.entity_upserts:
        item.properties.update(_extended(entities.get(item.entity_key), name, ident))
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
        edge.properties.update(_extended(row.properties if row else None, name, ident))


def _extended(
    stored: Mapping[str, Any] | None, name: str | None, ident: int | None
) -> dict[str, list]:
    """What a stored element already records, plus this write.

    An element stored without either list predates recording, so it counts
    as known outside any source rather than as known only from this write.
    A write with neither an id nor a name is tied to no source.
    """
    ids = set(sources_of(stored))
    names = set(repositories_of(stored))
    if stored and not ids and not names:
        names.add(NO_REPOSITORY)
    if ident is not None:
        ids.add(ident)
    if name:
        names.add(name)
    if ident is None and not name:
        names.add(NO_REPOSITORY)
    out: dict[str, list] = {}
    if ids:
        out[SOURCES_PROPERTY] = sorted(ids)
    if names:
        out[REPOSITORIES_PROPERTY] = merge_repositories(names)
    return out


def is_hidden(properties: Mapping[str, Any] | None, hidden: HiddenSources) -> bool:
    """Whether an element is known only from hidden sources.

    The one rule for every read: the element records at least one source,
    none of them marks it as known outside sources, and every source it
    records of a kind the reader hides is hidden. A reader that hides only
    names, or only ids, judges only that kind, so an element recorded only
    by the other kind is hidden: nothing shows it came from a visible source,
    as is one whose sources are kept as text graph queries misread.
    Backends that filter in their own query apply the same rule.
    """
    if not hidden:
        return False
    if _unreadable(properties):
        return True
    ids = sources_of(properties)
    names = repositories_of(properties)
    return (
        bool(ids or names)
        and NO_REPOSITORY not in names
        and (not hidden.ids or all(item in hidden.ids for item in ids))
        and (
            not hidden.repositories
            or all(name in hidden.repositories for name in names)
        )
    )


def knows_hidden(properties: Mapping[str, Any] | None, hidden: HiddenSources) -> bool:
    """Whether a hidden source may have known an element.

    True when it records a hidden source, by id or by name, or, as
    ``is_hidden`` judges, records sources only of kinds the reader does not
    judge: nothing shows those are visible.
    """
    ids = sources_of(properties)
    names = [name for name in repositories_of(properties) if name != NO_REPOSITORY]
    return (
        (bool(hidden) and _unreadable(properties))
        or any(item in hidden.ids for item in ids)
        or any(name in hidden.repositories for name in names)
        or (
            bool(hidden)
            and bool(ids or names)
            and not (hidden.ids and ids)
            and not (hidden.repositories and names)
        )
    )


def plan_hidden(
    hidden: HiddenSources, source_id: int | None, repository: str | None
) -> bool:
    """Whether a plan, and the commit applying it, came from a hidden source.

    Judged by its source id when the reader hides ids, else by its repository
    when the reader hides names. A plan that recorded a source of neither
    kind the reader judges is hidden, as ``is_hidden`` hides such an element.
    """
    if not hidden:
        return False
    if hidden.ids and source_id is not None:
        return source_id in hidden.ids
    if hidden.repositories and repository is not None:
        return repository in hidden.repositories
    return source_id is not None or repository is not None


def hidden_lookup(
    repositories: Callable[[str], Collection[str]] | None,
    source_ids: Callable[[str], Collection[int]] | None,
) -> Callable[[str], HiddenSources] | None:
    """One lookup over a host's hidden repositories and hidden source ids.

    A host answer that is not a positive integer id, or names more than
    ``MAX_HIDDEN_SOURCES`` ids, fails the read rather than show anything.
    """
    if repositories is None and source_ids is None:
        return None

    def answer(callback: Callable[[str], Collection] | None, pot_id: str) -> list:
        found = callback(pot_id) if callback else None
        if isinstance(found, (str, bytes)):
            raise ValueError("hidden sources must be a collection, not one value")
        return list(found or ())

    def lookup(pot_id: str) -> HiddenSources:
        # Checked before the set is built, which would merge True into 1.
        found = answer(source_ids, pot_id)
        if len(found) > MAX_HIDDEN_SOURCES:
            raise ValueError(f"a read may hide at most {MAX_HIDDEN_SOURCES} sources")
        for item in found:
            if checked_source_id(item) is None:
                raise ValueError("a hidden source id must be a positive integer")
        names = frozenset(
            repository
            for item in answer(repositories, pot_id)
            if item and (repository := normalize_repo_ref(item))
        )
        ids = frozenset(found)
        return HiddenSources(ids=ids, repositories=names)

    return lookup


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


def hidden_for_read(
    lookup: Callable[[str], HiddenSources] | None, pot_id: str
) -> HiddenSources:
    """The sources hidden for this read of ``pot_id``; none inside a write."""
    if lookup is None or _WRITING.get():
        return HiddenSources()
    return lookup(pot_id)


def visible_receipt(
    receipt: CommitReceipt,
    *,
    hidden: HiddenSources,
    query: ClaimQueryPort,
    planned: bool = False,
) -> CommitReceipt | None:
    """A commit without its changes to hidden elements; ``None`` if none is left.

    An element is judged as it is stored now, like every other read, so a
    commit shows again once its repository does. One that no longer exists is
    judged by the last state the commit recorded for it, and is left out when
    the commit recorded none.

    The values a commit recorded are judged too, by the sources the element
    had then: a state known only from hidden sources is left out even when a
    visible source touched the element later. The journal keeps those sources
    only where the commit changed them, so where it did not, the element is
    shown only if none of its sources is hidden now.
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
    # Each element's sources in the states this commit recorded, and those it
    # left: what a commit wrote is judged by the state it produced, while an
    # earlier state only decides whether previous values are withheld.
    recorded: dict[str, list[Mapping[str, Any]]] = {}
    produced: dict[str, list[Mapping[str, Any]]] = {}
    for change in changes:
        states = recorded.setdefault(change.record_id, [])
        results = produced.setdefault(change.record_id, [])
        # A deletion leaves no state, so it is judged by the one it removed.
        # A patch records only its changed fields, on both sides.
        deleted = change.after_record is None and change.before_record is not None
        result_side = "before" if deleted else "after"
        for side, record in (
            ("before", change.before_record),
            ("after", change.after_record),
        ):
            if record is not None:
                state = record.fields.get("properties") or {}
                states.append(state)
                if side == result_side:
                    results.append(state)
        for side in ("before", "after"):
            # The source lists this side of a change set, as one state.
            state = {
                field.path[1]: getattr(field, side).value
                for field in change.fields
                if field.path in _PROVENANCE_PATHS and getattr(field, side).present
            }
            if state:
                states.append(state)
                if side == result_side:
                    results.append(state)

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
        if not recorded.get(record_id):
            return not knows_hidden(stored, hidden)
        # A visible commit on an element a hidden source knew earlier stays
        # listed; its previous values are withheld below.
        return not is_hidden(stored, hidden) and not any(
            is_hidden(state, hidden) for state in produced.get(record_id, ())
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
    # does not record. It is withheld if a hidden source knew the element
    # before or after the commit, or knows it now.
    withheld = {
        c.record_id
        for c in (*semantic, *audit)
        if hidden_knew(
            (
                *recorded.get(c.record_id, ()),
                stored_of(
                    c.record_id,
                    c.kind,
                    c.logical_key,
                    c.after_record or c.before_record,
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
        semantic_changes=tuple(
            without_hidden_sources(withhold(c), hidden) for c in semantic
        ),
        audit_changes=tuple(without_hidden_sources(withhold(c), hidden) for c in audit),
        display_context=tuple(
            context(c) for c in receipt.display_context if c["record_id"] in kept
        ),
    )


def hidden_knew(
    states: Iterable[Mapping[str, Any] | None], hidden: HiddenSources
) -> bool:
    """Whether any of an element's recorded states names a hidden source.

    The one test for withholding values in commits and restore previews.
    """
    return any(knows_hidden(state, hidden) for state in states)


def without_hidden_sources(change: RecordChange, hidden: HiddenSources) -> RecordChange:
    """``change`` with hidden sources left out of the source lists it shows.

    A shown change may record an element known from a hidden source too; its
    lists name only the visible ones.
    """

    def kept(path: tuple[str, ...], value: Any) -> Any:
        if not isinstance(value, (list, tuple)):
            return value
        if path[-1] == SOURCES_PROPERTY:
            return [item for item in value if item not in hidden.ids]
        return [item for item in value if item not in hidden.repositories]

    def record(item: JournalRecord | None) -> JournalRecord | None:
        properties = item.fields.get("properties") if item else None
        if not isinstance(properties, Mapping):
            return item
        cleaned = {
            name: kept(("properties", name), value)
            if ("properties", name) in _PROVENANCE_PATHS
            else value
            for name, value in properties.items()
        }
        return replace(item, fields={**item.fields, "properties": cleaned})

    return replace(
        change,
        fields=tuple(
            replace(
                field,
                before=FieldValue(True, kept(field.path, field.before.value))
                if field.before.present
                else field.before,
                after=FieldValue(True, kept(field.path, field.after.value))
                if field.after.present
                else field.after,
            )
            if field.path in _PROVENANCE_PATHS
            else field
            for field in change.fields
        ),
        before_record=record(change.before_record),
        after_record=record(change.after_record),
    )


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
    hidden: HiddenSources,
) -> tuple[RecordChange, ...]:
    """A restore's changes as a reader may see them before it is applied.

    A restore writes values whose source is unknown, so for an element a
    hidden source knows, now or in the state restored, both its current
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
                record.fields.get("properties")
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
    "MAX_HIDDEN_SOURCES",
    "MAX_SOURCE_ID",
    "NO_REPOSITORY",
    "REPOSITORIES_PROPERTY",
    "SOURCES_PROPERTY",
    "HiddenSources",
    "checked_source_id",
    "hidden_for_read",
    "hidden_knew",
    "hidden_lookup",
    "is_hidden",
    "knows_hidden",
    "merge_repositories",
    "plan_hidden",
    "record_sources",
    "visible_receipt",
    "visible_restore",
    "withhold_values",
    "repositories_of",
    "sources_of",
    "writing",
]
