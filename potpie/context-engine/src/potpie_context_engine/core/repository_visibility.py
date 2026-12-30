"""Which sources an element came from, and showing only the ones a host allows.

A host that fills a pot from repositories, or other sources, may let a reader
see only some of them. It names the sources allowed for a request, and the
read surface leaves out everything else. The engine stores no visibility
decision: it records, on every node and claim, the sources that contributed
to it, and applies the host's answer on read.

A source is recorded two ways: as an opaque integer id the host assigns
(``prov_sources``) and as a normalized repository name (``prov_repositories``).
When a read filters, an element is shown only when every source it records,
of both kinds, is allowed: a source nobody allowed, such as one added after
the host built its answer, hides what it knows. A host that names sources by
id hides what records a repository but no id (an untagged import) until it is
written again with one.

A write tied to no source is a note. The host may name its verified author
and whether the run that wrote it recorded every source it used; both are
kept (``prov_authors``, ``prov_partial``) for the host's own rules on notes.
A note, and what was stored before sources were recorded, stays visible. A
read for which the host allows nothing of either kind (``None`` from both
callbacks) is not filtered at all.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import Any, Literal

from .graph_entity_summary import (
    compact_entity_summary,
    merge_entity_display_properties,
)
from .graph_journal import CommitReceipt, FieldValue, JournalRecord, RecordChange
from .ports.claim_query import (
    ClaimQueryFilter,
    ClaimQueryPort,
    AllowedSources,
    entity_properties_many,
)
from .reconciliation import EntityUpsert, MutationBatch
from .repository_identity import normalize_repo_ref, repo_ref_spellings

#: The stored list of contributing repositories, each ``host/owner/repo``.
REPOSITORIES_PROPERTY = "prov_repositories"

#: The stored list of contributing source ids, as the host assigned them.
SOURCES_PROPERTY = "prov_sources"

#: The verified authors of the notes that touched an element, as the host
#: named them.
AUTHORS_PROPERTY = "prov_authors"

#: Set when a note that touched an element came from a run whose record of
#: the sources it used is incomplete, or unknown.
PARTIAL_PROPERTY = "prov_partial"

#: Who wrote the values an entity keeps from notes, as JSON text: the authors
#: of each by name. An entity is shown to everyone who may see any note on it,
#: so a value a note gave it is judged by its own author. One listed for no
#: one came with it from a source, or from before notes were recorded.
NOTE_VALUES_PROPERTY = "prov_note_values"

#: What notes wrote about an entity where it already had a value someone else
#: gave it, as JSON text: each author's own values by name. Kept only while
#: notes are their authors' own; each is shown to its author alone, in place
#: of the entity's.
NOTE_VERSIONS_PROPERTY = "prov_note_versions"

#: The authors of an entity's notes any of whose runs missed a source: a read
#: that feeds new work leaves out what their notes wrote, and no one else's.
NOTE_PARTIAL_PROPERTY = "prov_note_partial"

#: Recorded for a write tied to no source whose author the host does not
#: name. It hides nothing: what records only it is shown.
#: Upper case, so no normalized repository can equal it.
NO_REPOSITORY = "NONE"

#: What an element records about where it came from.
RECORDED_PROPERTIES = (
    REPOSITORIES_PROPERTY,
    SOURCES_PROPERTY,
    AUTHORS_PROPERTY,
    PARTIAL_PROPERTY,
    NOTE_VALUES_PROPERTY,
    NOTE_VERSIONS_PROPERTY,
    NOTE_PARTIAL_PROPERTY,
)

#: What an element records about its notes that no filtered read shows.
_UNSHOWN = frozenset(
    {NOTE_VALUES_PROPERTY, NOTE_VERSIONS_PROPERTY, NOTE_PARTIAL_PROPERTY}
)

#: What an entity keeps that nobody wrote about it.
_ENTITY_IDENTITY = frozenset(
    {
        "record_id",
        "uuid",
        "entity_key",
        "group_id",
        "created_at",
        "retired",
        "provenance_source_event",
    }
)

#: Values a store fills in itself when a write leaves them out.
_DISPLAY = ("name", "summary", "description")


@dataclass(frozen=True, slots=True)
class NoteAuthor:
    """Who wrote a note, as the host verified it, and whether the run that
    wrote it recorded every source it used."""

    actor: str
    complete: bool = False


ProvenanceKind = Literal["import", "untagged_import", "note", "legacy_note"]


@dataclass(frozen=True, slots=True)
class Provenance:
    """What an element records about where its knowledge came from.

    * ``import``: written from sources, each by its host-assigned id.
    * ``untagged_import``: written from a repository but with no source id.
    * ``note``: written by people the host verified (``authors``), from runs
      that recorded every source they used only when ``complete``.
    * ``legacy_note``: written before authors were recorded, or by a write
      whose author the host did not name.
    """

    kind: ProvenanceKind
    source_ids: tuple[int, ...] = ()
    authors: tuple[str, ...] = ()
    complete: bool = False


#: The largest source id: graph stores keep ids as signed 64-bit integers.
MAX_SOURCE_ID = 2**63 - 1

#: The most source ids, and the most repositories, a host may allow for one read.
MAX_ALLOWED_SOURCES = 10_000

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
    hidden whenever a read filters.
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


def authors_of(properties: Mapping[str, Any] | None) -> tuple[str, ...]:
    """The verified note authors stored on one element's properties."""
    return tuple(
        item
        for item in _stored_list(properties, AUTHORS_PROPERTY)
        if isinstance(item, str) and item
    )


def _is_authored(name: str) -> bool:
    return name not in _ENTITY_IDENTITY and not name.startswith("prov_")


def _note_values(properties: Mapping[str, Any] | None) -> dict[str, set[str]] | None:
    """The authors of each value an entity keeps from notes; an author the
    host did not name is ``""``. ``None`` when notes touched the entity
    before this was recorded."""
    if NOTE_VALUES_PROPERTY not in (properties or {}):
        noted = authors_of(properties) or NO_REPOSITORY in repositories_of(properties)
        return None if noted else {}
    stored = json.loads((properties or {}).get(NOTE_VALUES_PROPERTY) or "{}")
    return {name: set(authors) for name, authors in stored.items()}


def _missed_a_source(properties: Mapping[str, Any] | None, author: str | None) -> bool:
    """Whether a run that wrote one of ``author``'s notes on an element missed
    a source. Where it is not known whose did, as on a claim, any one's does."""
    if NOTE_VALUES_PROPERTY in (properties or {}):
        return author in _stored_list(properties, NOTE_PARTIAL_PROPERTY)
    return (properties or {}).get(PARTIAL_PROPERTY) is True


def _note_versions(properties: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    """Each author's own values for an entity, where they are not its own."""
    return json.loads((properties or {}).get(NOTE_VERSIONS_PROPERTY) or "{}")


def _as_author_sees(
    properties: Mapping[str, Any],
    written: Mapping[str, set[str]],
    author: str | None,
) -> dict[str, Any]:
    """An entity with what sources and ``author``'s notes wrote about it."""
    mine = _note_versions(properties).get(author, {}) if author else {}
    return {
        name: value
        for name, value in {**properties, **mine}.items()
        if name not in _UNSHOWN
        and (
            value is not None
            if name in mine
            else name not in written or author in written[name]
        )
    }


def own_values(
    properties: Mapping[str, Any], allowed: AllowedSources | None
) -> Mapping[str, Any]:
    """A shown entity with the reader's own values, and none that other
    people's notes gave it.

    Only when notes are their authors' own. Where it is not known who wrote
    a value, it shows only on an entity no one else's note touched.
    """
    if allowed is None or allowed.viewer is None or not properties:
        return properties
    reads_notes = not (
        allowed.complete_notes_only and _missed_a_source(properties, allowed.viewer)
    )
    written = _note_values(properties)
    if written is None:
        theirs = NO_REPOSITORY not in repositories_of(properties) and set(
            authors_of(properties)
        ) == {allowed.viewer}
        if theirs and reads_notes:
            return properties
        return {k: v for k, v in properties.items() if not _is_authored(k)}
    return _as_author_sees(properties, written, allowed.viewer if reads_notes else None)


class WriterView:
    """Stored entities as a write's own author may read them, for the values
    a write builds from stored ones: it sees every element, but may not copy
    another author's words into its own."""

    def __init__(
        self,
        query: ClaimQueryPort,
        allowed: Callable[[str], AllowedSources | None] | None,
    ) -> None:
        self._query = query
        self._allowed = allowed

    def entity_properties(self, *, pot_id: str, entity_key: str) -> Mapping[str, Any]:
        allowed = self._allowed(pot_id) if self._allowed else None
        if allowed is not None:
            # An author's own words stay theirs, whatever their run recorded.
            allowed = replace(allowed, complete_notes_only=False)
        return own_values(
            self._query.entity_properties(pot_id=pot_id, entity_key=entity_key),
            allowed,
        )


def provenance_of(properties: Mapping[str, Any] | None) -> Provenance:
    """Where one element's knowledge came from, as its properties record it."""
    ids = sources_of(properties)
    names = [name for name in repositories_of(properties) if name != NO_REPOSITORY]
    authors = authors_of(properties)
    if ids:
        kind: ProvenanceKind = "import"
    elif names:
        kind = "untagged_import"
    elif authors and NO_REPOSITORY not in repositories_of(properties):
        kind = "note"
    else:
        kind = "legacy_note"
    return Provenance(
        kind=kind,
        source_ids=ids,
        authors=authors,
        complete=kind == "note"
        and (properties or {}).get(PARTIAL_PROPERTY) is not True,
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


def checked_author(value: Any) -> NoteAuthor | None:
    """A host's note author: ``None`` or a ``NoteAuthor`` naming an actor
    graph queries can read in a list, else an error."""
    if value is None:
        return None
    if (
        not isinstance(value, NoteAuthor)
        or not isinstance(value.actor, str)
        or not value.actor.strip()
        or set(value.actor) & (_SPLIT | {"\\"})
        or not isinstance(value.complete, bool)
    ):
        raise ValueError(f"a note author must name an actor, not {value!r}")
    return value


def record_sources(
    batch: MutationBatch,
    *,
    pot_id: str,
    repository: Callable[[str], str | None] | None,
    source_id: Callable[[str], int | None] | None,
    query: ClaimQueryPort,
    author: Callable[[str], NoteAuthor | None] | None = None,
    own_notes: bool = False,
) -> None:
    """Set each written element's provenance: what it has plus this write's.

    A write from a source adds the source; one tied to no source is a note
    and adds its author, when the host names one. Runs inside the
    preparation's revision-checked read, after claim assertions are
    resolved, so a concurrent write cannot drop a source. The stored
    properties always replace whatever the payload carried under the same
    names: only the host's callbacks can add to them. A host that names no
    callback records nothing.

    With ``own_notes`` (notes are their authors' own) a note leaves the
    values an entity has from anyone else as they are, and its own are kept
    apart as its author's version: replacing one would take it from everyone
    who may not read the note.
    """
    for item in (*batch.entity_upserts, *batch.edge_upserts):
        for recorded in RECORDED_PROPERTIES:
            item.properties.pop(recorded, None)
    if repository is None and source_id is None and author is None:
        return
    name = normalize_repo_ref(repository(pot_id) or "") if repository else None
    ident = checked_source_id(source_id(pot_id)) if source_id else None
    note = (
        checked_author(author(pot_id))
        if author and ident is None and not name
        else None
    )
    # A retired entity keeps its sources: the upsert replaces the stored lists.
    entities = entity_properties_many(
        query,
        pot_id=pot_id,
        entity_keys=[item.entity_key for item in batch.entity_upserts],
        include_retired=True,
    )
    from_note = ident is None and not name
    for item in batch.entity_upserts:
        stored = entities.get(item.entity_key)
        values = _written_values(
            item,
            stored,
            author=(note.actor if note else "") if from_note else None,
            complete=note is None or note.complete,
            own_notes=own_notes,
        )
        item.properties.update(_extended(stored, name, ident, note))
        item.properties.update(values)
        entities[item.entity_key] = {**(stored or {}), **item.properties}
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
        edge.properties.update(
            _extended(row.properties if row else None, name, ident, note)
        )


def _written_values(
    item: EntityUpsert,
    stored: Mapping[str, Any] | None,
    *,
    author: str | None,
    complete: bool,
    own_notes: bool,
) -> dict[str, Any]:
    """What to record of who wrote each value an entity keeps from notes once
    ``item`` is stored: nothing when no note ever touched it. ``author`` is
    ``None`` for a source. With ``own_notes`` it takes from ``item`` what a
    note may not replace, and records it as the author's version."""
    stored = stored or {}
    written = _note_values(stored)
    partial = set(_stored_list(stored, NOTE_PARTIAL_PROPERTY))
    if written is None:
        # Not recorded then: every value may be from any of its notes.
        known = authors_of(stored)
        if NO_REPOSITORY in repositories_of(stored) or len(known) != 1:
            known = ("",)
        written = {key: set(known) for key in stored if _is_authored(key)}
        if stored.get(PARTIAL_PROPERTY) is True:
            partial.update(authors_of(stored))
    versions = _note_versions(stored)
    if author is None and not written and not versions:
        return {NOTE_VALUES_PROPERTY: "{}"} if NOTE_VALUES_PROPERTY in stored else {}
    # One the host did not name is no one to show a version to.
    mine = versions.setdefault(author, {}) if author else {}
    seen = _as_author_sees(stored, written, author)
    values = _values_as_stored(item)
    refused = set()
    for key, value in values.items():
        had = stored.get(key)
        if key in _DISPLAY and had == item.entity_key and key not in written:
            had = None  # What a store fills in when nobody wrote one.
        if (
            own_notes
            and author is not None
            and had not in (None, value)
            and written.get(key) != {author}
        ):
            refused.add(key)
            if not _only_named(key, item, seen):
                mine[key] = value
            continue
        mine.pop(key, None)
        if value != had and author is None:
            # A source's new value is everyone's, as it is where no one noted.
            for version in versions.values():
                version.pop(key, None)
        if author is None:
            written.pop(key, None)
        elif had is None:
            if value is not None:
                written[key] = {author}
        elif value == had:
            if key in written:
                written[key].add(author)
        elif value is None:
            written.pop(key, None)
        else:
            written[key] = {author}
    if refused:
        # Stored as it is, so that a store does not fill in what was refused
        # from what was not.
        for key, value in values.items():
            if key in refused:
                item.properties.pop(key, None)
            else:
                item.properties[key] = value
        item.preserve_labels, item.labels = True, ()
    out: dict[str, Any] = {
        NOTE_VALUES_PROPERTY: json.dumps(
            {key: sorted(whose) for key, whose in written.items()}, sort_keys=True
        )
    }
    if author and not complete:
        partial.add(author)
    if partial:
        out[NOTE_PARTIAL_PROPERTY] = sorted(partial)
    versions = {who: theirs for who, theirs in versions.items() if theirs}
    if versions or NOTE_VERSIONS_PROPERTY in stored:
        out[NOTE_VERSIONS_PROPERTY] = json.dumps(versions, default=str, sort_keys=True)
    return out


def _only_named(key: str, item: EntityUpsert, seen: Mapping[str, Any]) -> bool:
    """Whether a note's summary or description is only the name it gave, made
    up for want of one of its own, where its author sees a better one."""
    given = item.properties
    return (
        key in ("summary", "description")
        and not compact_entity_summary(
            given.get("summary"), given.get("description"), given.get("title")
        )
        and seen.get(key)
        not in (None, item.entity_key, compact_entity_summary(seen.get("name")))
    )


def _values_as_stored(item: EntityUpsert) -> dict[str, Any]:
    """What ``item`` writes to its entity, with the summary and description a
    store fills in from its other values."""
    values = {k: v for k, v in item.properties.items() if _is_authored(k)}
    if item.preserve_labels:
        return values
    shown = merge_entity_display_properties(values, existing={}, entity_key="")
    for key in _DISPLAY:
        values.pop(key, None)
        if shown[key]:
            values[key] = shown[key]
    return values


class HiddenFromWriter(ValueError):
    """A write would end what its writer may not see."""


def guard_writes(
    batch: MutationBatch,
    *,
    pot_id: str,
    allowed: AllowedSources | None,
    query: ClaimQueryPort,
) -> None:
    """Keep a write to what its writer may see, judged by the writer's own
    allow list: it may not delete, invalidate or (by naming a new current
    value) replace a fact, nor invalidate an entity, that the writer cannot
    see (:class:`HiddenFromWriter`). ``None`` allows everything.

    Keeping both current, so a write never ends what other sources hold,
    needs each reader's current value computed when they read; until then a
    write that would replace a hidden fact is refused.
    """
    if allowed is None:
        return
    ended = {
        closure.target.record_id
        for op in (*batch.edge_deletes, *batch.invalidations)
        for closure in (op.closures or ())
    }
    for op in batch.invalidations:
        ended.update(op.target_claim_record_ids or ())
    for edge in batch.edge_upserts:
        if edge.resolution is not None:
            ended.update(edge.resolution.superseded_record_ids)
    wanted = tuple(sorted(ended))
    rows = (
        query.find_claims(
            ClaimQueryFilter(
                pot_id=pot_id,
                record_id_in=wanted,
                include_invalidated=True,
                include_retired=True,
            )
        )
        if wanted
        else []
    )
    if any(is_hidden(row.properties, allowed) for row in rows):
        raise HiddenFromWriter(
            "a write can end or replace only facts its writer can see"
        )
    entities = entity_properties_many(
        query,
        pot_id=pot_id,
        entity_keys=[
            op.target_entity_key for op in batch.invalidations if op.target_entity_key
        ],
    )
    if any(is_hidden(props, allowed) for props in entities.values() if props):
        raise HiddenFromWriter("a write can end only entities its writer can see")


def _extended(
    stored: Mapping[str, Any] | None,
    name: str | None,
    ident: int | None,
    note: NoteAuthor | None,
) -> dict[str, Any]:
    """What a stored element already records, plus this write.

    An element stored without any record predates recording, so it counts
    as known outside any source rather than as known only from this write.
    A write with neither an id nor a name is tied to no source: a note,
    recorded by its author, or marked known outside sources when the host
    names none.
    """
    ids = set(sources_of(stored))
    names = set(repositories_of(stored))
    authors = set(authors_of(stored))
    partial = (stored or {}).get(PARTIAL_PROPERTY) is True
    if stored and not ids and not names and not authors:
        names.add(NO_REPOSITORY)
    if ident is not None:
        ids.add(ident)
    if name:
        names.add(name)
    if note is not None:
        authors.add(note.actor)
        partial = partial or not note.complete
    elif ident is None and not name:
        names.add(NO_REPOSITORY)
    out: dict[str, Any] = {}
    if ids:
        out[SOURCES_PROPERTY] = sorted(ids)
    if names:
        out[REPOSITORIES_PROPERTY] = merge_repositories(names)
    if authors:
        out[AUTHORS_PROPERTY] = sorted(authors)
    if partial:
        out[PARTIAL_PROPERTY] = True
    return out


def is_hidden(
    properties: Mapping[str, Any] | None,
    allowed: AllowedSources | None,
    predicate: str | None = None,
) -> bool:
    """Whether a read that allows only ``allowed`` must leave an element out.

    The one rule for every read: with ``allowed`` set, an element that
    records a source is shown only when every source id and every repository
    it records is allowed, and, when the host names sources by id, only when
    it records an id. One that records no source (a note, a write marked
    known outside sources, or one stored before sources were recorded) is
    shown; one whose sources are kept as text graph queries misread is not.
    ``None`` filters nothing. Backends that filter in their own query apply
    the same rule. A claim asked about with its ``predicate`` also passes a
    source that opened that predicate to the reader; such a claim must then
    be shown by its structure alone (``opened_only``).
    """
    if allowed is None:
        return False
    if _unreadable(properties):
        return True
    ids = sources_of(properties)
    names = [name for name in repositories_of(properties) if name != NO_REPOSITORY]
    if not ids and not names:
        # A note, or what predates recording: with notes their authors' own,
        # shown only to a verified author it records.
        return allowed.viewer is not None and not (
            allowed.viewer in authors_of(properties)
            and NO_REPOSITORY not in repositories_of(properties)
            and not (
                allowed.complete_notes_only
                and _missed_a_source(properties, allowed.viewer)
            )
        )
    if allowed.require_source_ids and not ids:
        return True
    if (properties or {}).get("invalid_at") or (properties or {}).get("retired"):
        # Only what holds now is opened: when it ended is not structure.
        predicate = None
    return not (
        all(allowed.allows_id(item, predicate) for item in ids)
        and all(allowed.allows_repository(name, predicate) for name in names)
    )


def opened_only(
    properties: Mapping[str, Any] | None,
    allowed: AllowedSources | None,
    predicate: str,
) -> bool:
    """Whether a claim shows only because a source opened its predicate.

    Such a claim is shown by its structure alone: its subject, predicate and
    object, and the sources behind it, each of them allowed or opened to the
    reader; never the words or details its source wrote.
    """
    return is_hidden(properties, allowed) and not is_hidden(
        properties, allowed, predicate
    )


def knows_disallowed(
    properties: Mapping[str, Any] | None, allowed: AllowedSources | None
) -> bool:
    """Whether a source the read does not allow may have known an element.

    True when it records such a source, by id or by name, even if it is also
    marked known outside sources, or keeps its sources as text graph queries
    misread.
    """
    if allowed is None:
        return False
    return (
        _unreadable(properties)
        or any(not allowed.allows_id(item) for item in sources_of(properties))
        or any(
            name != NO_REPOSITORY and not allowed.allows_repository(name)
            for name in repositories_of(properties)
        )
    )


def plan_hidden(
    allowed: AllowedSources | None,
    source_id: int | None,
    repository: str | None,
    author: str | None = None,
    complete: bool = False,
) -> bool:
    """Whether a plan, and the commit applying it, came from a source not allowed.

    Its source id, when it has one, must be allowed, and so must its
    repository, when it has one. A plan from a repository with no source id
    is an untagged import when the host names sources by id. A plan tied to
    no source stays visible, unless notes are their authors' own: then only
    its verified author sees it, and a read that feeds new work only when the
    run that made it was ``complete``: recorded every source it used.
    """
    if allowed is None:
        return False
    if source_id is None and repository is None:
        return allowed.viewer is not None and (
            author != allowed.viewer or (allowed.complete_notes_only and not complete)
        )
    if allowed.require_source_ids and source_id is None and repository is not None:
        return True
    return (source_id is not None and not allowed.allows_id(source_id)) or (
        repository is not None and not allowed.allows_repository(repository)
    )


def allowed_lookup(
    repositories: Callable[[str], Collection[str] | None] | None,
    source_ids: Callable[[str], Collection[int] | None] | None,
    hidden_repositories: Callable[[str], Collection[str] | None] | None = None,
    viewer: Callable[[str], str | None] | None = None,
    whole_pot: Callable[[str], bool] | None = None,
    reuse: Callable[[str], bool] | None = None,
    opened: Callable[[str], Collection[Any] | None] | None = None,
) -> Callable[[str], AllowedSources | None] | None:
    """One lookup over a host's allowed repositories and allowed source ids.

    A read filters when either callback answers something other than
    ``None``; the kind answered ``None`` then allows nothing. An answer that
    is not a collection, holds an id that is not a positive integer or a
    name that is not a repository, or names more than
    ``MAX_ALLOWED_SOURCES`` of a kind, fails the read rather than show
    anything. ``opened`` answers ``(source id, repository, predicates)``
    for sources the reader may not open whose admin opened those
    predicates to them; it only adds to a filtered read.
    """
    if (
        repositories is None
        and source_ids is None
        and hidden_repositories is None
        and viewer is None
    ):
        return None

    def answer(
        callback: Callable[[str], Collection | None] | None, pot_id: str
    ) -> list | None:
        found = callback(pot_id) if callback else None
        if found is None:
            return None
        if isinstance(found, (str, bytes)) or not isinstance(found, Collection):
            raise ValueError("allowed sources must be a collection, not one value")
        found = list(found)
        if len(found) > MAX_ALLOWED_SOURCES:
            raise ValueError(
                f"a read may allow at most {MAX_ALLOWED_SOURCES} sources of a kind"
            )
        return found

    def repository(item: Any) -> tuple[str, ...]:
        # Stored provenance is compared as written, so a URL that spells its
        # default port out also matches the ``host:443/o/r`` older writes kept.
        names = repo_ref_spellings(item) if isinstance(item, str) else ()
        if not names:
            raise ValueError(f"an allowed repository must be a name, not {item!r}")
        return names

    def lookup(pot_id: str) -> AllowedSources | None:
        ids = answer(source_ids, pot_id)
        names = answer(repositories, pot_id)
        hidden = frozenset(
            name
            for item in answer(hidden_repositories, pot_id) or ()
            for name in repository(item)
        )
        reader = viewer(pot_id) if viewer else None
        if reader is not None and (not isinstance(reader, str) or not reader):
            raise ValueError("a viewer must be an actor id")
        if ids is None and names is None:
            # No allow list: everything is shown but what was removed, and
            # notes their authors do not hold.
            return (
                AllowedSources(
                    any_source=True,
                    hidden_repositories=hidden,
                    viewer=reader,
                    whole_pot=not hidden,
                    complete_notes_only=bool(reuse and reuse(pot_id) is True),
                )
                if hidden or reader is not None
                else None
            )
        # Checked before the set is built, which would merge True into 1.
        for item in ids or ():
            if checked_source_id(item) is None:
                raise ValueError("an allowed source id must be a positive integer")
        opened_ids: set[tuple[int, str]] = set()
        opened_repositories: set[tuple[str, str]] = set()
        for entry in answer(opened, pot_id) or ():
            if not isinstance(entry, (tuple, list)) or len(entry) != 3:
                raise ValueError(
                    "an opened source is (source id, repository, predicates)"
                )
            source_id, name, predicates = entry
            if checked_source_id(source_id) is None:
                raise ValueError("an opened source id must be a positive integer")
            if isinstance(predicates, (str, bytes)) or not isinstance(
                predicates, Collection
            ):
                raise ValueError("an opened source's predicates must be a collection")
            for predicate in predicates:
                if not isinstance(predicate, str) or not predicate:
                    raise ValueError("an opened predicate must be a name")
                opened_ids.add((source_id, predicate))
                opened_repositories.update(
                    (spelling, predicate) for spelling in repository(name)
                )
        return AllowedSources(
            opened_ids=frozenset(opened_ids),
            opened_repositories=frozenset(opened_repositories),
            whole_pot=bool(whole_pot and whole_pot(pot_id) is True),
            complete_notes_only=bool(reuse and reuse(pot_id) is True),
            ids=frozenset(ids or ()),
            repositories=frozenset(
                name for item in names or () for name in repository(item)
            ),
            hidden_repositories=hidden,
            require_source_ids=ids is not None,
            viewer=reader,
        )

    return lookup


@contextmanager
def writing() -> Iterator[None]:
    """Run a write: it reads every element, allowed or not.

    A write must see what is stored to extend it rather than duplicate it, so
    ingestion of a source the reader is not allowed can resume. Its answer
    carries only the caller's own content.
    """
    token = _WRITING.set(True)
    try:
        yield
    finally:
        _WRITING.reset(token)


#: What the running operation's filtered reads returned, when a host asked:
#: for each element, the sets of strings any one of which in the answer means
#: the answer shows it, and its source ids.
_SHOWN: ContextVar[list[tuple[tuple[frozenset[str], ...], frozenset[int]]] | None] = (
    ContextVar("potpie_shown_sources", default=None)
)


@contextmanager
def noting_sources() -> Iterator[Callable[[str | bytes], list[int]]]:
    """Note the sources of what the filtered reads inside return.

    Yields a function from an operation's answer, as JSON text, to the
    source ids behind the elements it shows. Reads fetch more than they
    answer with, so an element counts only when the answer names it. An
    answer that cannot be read counts everything.
    """
    noted: list[tuple[tuple[frozenset[str], ...], frozenset[int]]] = []

    def shown(answer: str | bytes) -> list[int]:
        if not noted:
            return []
        try:
            stack = [json.loads(answer)]
        except ValueError:
            return sorted(set().union(*(sources for _, sources in noted)))
        said: set[str] = set()
        while stack:
            value = stack.pop()
            if isinstance(value, str):
                said.add(value)
            elif isinstance(value, Mapping):
                stack.extend(value.keys())
                stack.extend(value.values())
            elif isinstance(value, (list, tuple)):
                stack.extend(value)
        ids: set[int] = set()
        for names, sources in noted:
            if not sources <= ids and any(name <= said for name in names):
                ids |= sources
        return sorted(ids)

    token = _SHOWN.set(noted)
    try:
        yield shown
    finally:
        _SHOWN.reset(token)


def note_shown(sources: Collection[int], *names: Collection[str | None]) -> None:
    """Note an element a filtered read returned. Each of ``names`` is a set of
    strings that together name it in an answer; one with a missing part names
    nothing, and an empty one counts it as shown whatever the answer says."""
    noted = _SHOWN.get()
    if noted is None or not sources:
        return
    known = tuple(frozenset(name) for name in names if all(name))
    noted.append((known or (frozenset(),), frozenset(sources)))


def documents_hidden(allowed: AllowedSources | None) -> bool:
    """Whether a read must leave out what records no source and speaks for
    the whole pot: documents, and pot-wide numbers (counts, freshness,
    versions) that move when any source writes. A read that filters shows
    them only to a reader of the whole pot."""
    return allowed is not None and not allowed.whole_pot


def allowed_for_read(
    lookup: Callable[[str], AllowedSources | None] | None, pot_id: str
) -> AllowedSources | None:
    """The sources allowed for this read of ``pot_id``, or ``None`` when it
    filters nothing, as inside a write."""
    if lookup is None or _WRITING.get():
        return None
    return lookup(pot_id)


def visible_receipt(
    receipt: CommitReceipt,
    *,
    allowed: AllowedSources | None,
    query: ClaimQueryPort,
    planned: bool = False,
) -> CommitReceipt | None:
    """A commit without its changes to hidden elements; ``None`` if none is left.

    An element is judged as it is stored now, like every other read, so a
    commit shows again once its sources are allowed. One that no longer
    exists is judged by the last state the commit recorded for it, and is
    left out when the commit recorded none.

    The state a commit produced is judged too, by the sources the element
    had then: a state hidden by the rule is left out even when an allowed
    source touched the element later. The journal keeps those sources only
    where the commit changed them, so where it did not, the element is shown
    only if every source it records now is allowed.
    """
    changes = (*receipt.semantic_changes, *receipt.audit_changes)
    if allowed is None:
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
            return not knows_disallowed(stored, allowed)
        # A visible commit on an element a source not allowed knew earlier
        # stays listed; its previous values are withheld below.
        return not is_hidden(stored, allowed) and not any(
            is_hidden(state, allowed) for state in produced.get(record_id, ())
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
    # does not record. It is withheld if a source not allowed knew the
    # element before or after the commit, or knows it now.
    withheld = {
        c.record_id
        for c in (*semantic, *audit)
        if disallowed_knew(
            (
                *recorded.get(c.record_id, ()),
                stored_of(
                    c.record_id,
                    c.kind,
                    c.logical_key,
                    c.after_record or c.before_record,
                ),
            ),
            allowed,
        )
    }
    # An end this commit left alone may carry a name someone else gave it.
    withheld.update(
        endpoint
        for endpoint in kept - {c.record_id for c in (*semantic, *audit)}
        if disallowed_knew(
            (
                entities.get(
                    entity_keys.get(endpoint, contexts[endpoint]["logical_key"])
                ),
            ),
            allowed,
        )
    )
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
            only_allowed_sources(withhold(c), allowed) for c in semantic
        ),
        audit_changes=tuple(only_allowed_sources(withhold(c), allowed) for c in audit),
        display_context=tuple(
            context(c) for c in receipt.display_context if c["record_id"] in kept
        ),
    )


def disallowed_knew(
    states: Iterable[Mapping[str, Any] | None], allowed: AllowedSources | None
) -> bool:
    """Whether any of an element's recorded states names a source not allowed,
    or, when notes are their authors' own, an author other than the reader.

    The one test for withholding values in commits, restore previews and
    verification.
    """
    if allowed is None:
        return False
    return any(
        knows_disallowed(state, allowed)
        or (
            allowed.viewer is not None
            and (
                NO_REPOSITORY in repositories_of(state)
                or any(author != allowed.viewer for author in authors_of(state))
            )
        )
        for state in states
    )


def only_allowed_sources(change: RecordChange, allowed: AllowedSources) -> RecordChange:
    """``change`` with only allowed sources left in the source lists it shows.

    A shown change may record an element known from a source not allowed
    too; its lists name only the allowed ones.
    """

    def kept(path: tuple[str, ...], value: Any) -> Any:
        if not isinstance(value, (list, tuple)):
            return value
        if path[-1] == SOURCES_PROPERTY:
            return [item for item in value if allowed.allows_id(item)]
        return [
            item
            for item in value
            if item == NO_REPOSITORY or allowed.allows_repository(item)
        ]

    def record(item: JournalRecord | None) -> JournalRecord | None:
        properties = item.fields.get("properties") if item else None
        if not isinstance(properties, Mapping):
            return item
        cleaned = {
            name: kept(("properties", name), value)
            if ("properties", name) in _PROVENANCE_PATHS
            else value
            for name, value in properties.items()
            if name not in _UNSHOWN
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
            if field.path[-1] not in _UNSHOWN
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
    allowed: AllowedSources | None,
) -> tuple[RecordChange, ...]:
    """A restore's changes as a reader may see them before it is applied.

    A restore writes values whose source is unknown, so for an element a
    source not allowed knows, now or in the state restored, both its current
    and its restored values are withheld. ``records`` are the restore's
    ``before``/``after`` record pairs.
    """
    if allowed is None:
        return tuple(changes)
    knew = {
        (pair.after or pair.before).record_id
        for pair in records
        if disallowed_knew(
            (
                record.fields.get("properties")
                for record in (pair.before, pair.after)
                if record is not None
            ),
            allowed,
        )
    }
    return tuple(
        only_allowed_sources(
            withhold_values(c, keep_after=False) if c.record_id in knew else c, allowed
        )
        for c in changes
    )


__all__ = [
    "MAX_ALLOWED_SOURCES",
    "MAX_SOURCE_ID",
    "NO_REPOSITORY",
    "REPOSITORIES_PROPERTY",
    "SOURCES_PROPERTY",
    "AllowedSources",
    "WriterView",
    "allowed_for_read",
    "allowed_lookup",
    "checked_source_id",
    "disallowed_knew",
    "is_hidden",
    "knows_disallowed",
    "merge_repositories",
    "own_values",
    "plan_hidden",
    "record_sources",
    "visible_receipt",
    "visible_restore",
    "withhold_values",
    "repositories_of",
    "sources_of",
    "writing",
]
