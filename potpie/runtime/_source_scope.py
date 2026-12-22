"""Source scoping for an embedding host: internal, not part of Potpie's API.

A host that limits reads to sources passes these callbacks to
``build_graph_runtime_with_sources``. They read the running operation's
authorization scope. Like that builder they may change between revisions;
a host that uses them pins an exact Potpie revision. The stable way to hide
a source's knowledge is to remove the source from its pot.
"""

from __future__ import annotations

from collections.abc import Collection

from potpie.runtime.commit_access import _SCOPE
from potpie_context_engine.core.repository_identity import normalize_repo_ref
from potpie_context_engine.core.repository_visibility import (
    MAX_ALLOWED_SOURCES,
    NoteAuthor,
    checked_author,
    checked_source_id,
)


def scoped_source_repository(pot_id: str) -> str | None:
    """The repository the running operation writes from in ``pot_id``, if any.

    The ``source_repository`` callback for an embedding host's graph runtime,
    read from the scope's ``source_repository`` attribute.
    """

    scope = _SCOPE.get()
    if scope is None or scope.context.value != pot_id:
        return None
    repository = scope.attributes.get("source_repository")
    return repository if isinstance(repository, str) and repository else None


def scoped_allowed_repositories(pot_id: str) -> frozenset[str] | None:
    """The repositories the running operation's scope may read in ``pot_id``.

    The ``allowed_repositories`` callback for an embedding host's graph
    runtime, read from the scope's ``allowed_repositories`` attribute. A scope
    without it, a scope for another pot, or no scope answers ``None``. A
    malformed attribute fails the read rather than allow nothing.
    """

    names = _scoped_collection(pot_id, "allowed_repositories")
    if names is None:
        return None
    # Validated but passed through as given: the visibility lookup normalizes
    # them, and needs a URL's scheme to know which older spelling it had.
    for name in names:
        if not (isinstance(name, str) and normalize_repo_ref(name)):
            raise ValueError(f"an allowed repository must be a name, not {name!r}")
    return frozenset(names)


def scoped_source_id(pot_id: str) -> int | None:
    """The source id the running operation writes from in ``pot_id``, if any.

    The ``source_id`` callback for an embedding host's graph runtime, read
    from the scope's ``source_id`` attribute.
    """

    scope = _SCOPE.get()
    if scope is None or scope.context.value != pot_id:
        return None
    return checked_source_id(scope.attributes.get("source_id"))


def scoped_note_author(pot_id: str) -> NoteAuthor | None:
    """Who the running operation's note in ``pot_id`` is by, if the host says.

    The ``note_author`` callback for an embedding host's graph runtime, read
    from the scope's ``note_author`` attribute (the actor the host verified)
    and ``note_complete`` (``True`` only when the run that wrote it recorded
    every source it used). A malformed author refuses the write.
    """

    scope = _SCOPE.get()
    if scope is None or scope.context.value != pot_id:
        return None
    actor = scope.attributes.get("note_author")
    if actor is None:
        return None
    if not isinstance(actor, str):
        raise ValueError("the scope's note_author must be an actor id")
    return checked_author(
        NoteAuthor(actor, complete=scope.attributes.get("note_complete") is True)
    )


def scoped_viewer(pot_id: str) -> str | None:
    """Who is reading ``pot_id``, when notes are their authors' own.

    The ``viewer`` callback for an embedding host's graph runtime, read from
    the scope's ``viewer`` attribute; absent, notes are shown as before.
    """

    scope = _SCOPE.get()
    if scope is None or scope.context.value != pot_id:
        return None
    viewer = scope.attributes.get("viewer")
    if viewer is None:
        return None
    if not isinstance(viewer, str) or not viewer:
        raise ValueError("the scope's viewer must be an actor id")
    return viewer


def scoped_whole_pot(pot_id: str) -> bool:
    """Whether the running operation may read every source of ``pot_id``.

    The ``whole_pot`` callback for an embedding host's graph runtime, read
    from the scope's ``whole_pot`` attribute; only ``True`` counts.
    """

    scope = _SCOPE.get()
    return (
        scope is not None
        and scope.context.value == pot_id
        and scope.attributes.get("whole_pot") is True
    )


def scoped_reuse(pot_id: str) -> bool:
    """Whether the running operation's read of ``pot_id`` feeds new work.

    The ``reuse`` callback for an embedding host's graph runtime, read from
    the scope's ``reuse`` attribute; only ``True`` counts.
    """

    scope = _SCOPE.get()
    return (
        scope is not None
        and scope.context.value == pot_id
        and scope.attributes.get("reuse") is True
    )


def scoped_allowed_source_ids(pot_id: str) -> frozenset[int] | None:
    """The source ids the running operation's scope may read in ``pot_id``.

    The ``allowed_source_ids`` callback for an embedding host's graph runtime,
    read from the scope's ``allowed_source_ids`` attribute. A scope without
    it, a scope for another pot, or no scope answers ``None``. A malformed
    attribute fails the read rather than allow nothing.
    """

    ids = _scoped_collection(pot_id, "allowed_source_ids")
    if ids is None:
        return None
    # Checked before the set is built, which would merge True into 1.
    for source_id in ids:
        if checked_source_id(source_id) is None:
            raise ValueError("an allowed source id must be a positive integer")
    return frozenset(ids)


def scoped_opened(pot_id: str) -> Collection | None:
    """The sources the running operation's reader may not open in ``pot_id``
    whose admin opened some predicates to them, as
    ``(source id, repository, predicates)``.

    The ``opened`` callback for an embedding host's graph runtime, read from
    the scope's ``opened_sources`` attribute; the runtime checks each entry.
    """

    return _scoped_collection(pot_id, "opened_sources")


def _scoped_collection(pot_id: str, name: str) -> Collection | None:
    """The scope's ``name`` attribute for ``pot_id``: a bounded collection,
    or ``None`` when absent or the scope is for another pot."""
    scope = _SCOPE.get()
    if scope is None or scope.context.value != pot_id:
        return None
    value = scope.attributes.get(name)
    if value is None:
        return None
    if not isinstance(value, (set, frozenset, list, tuple)):
        raise ValueError(f"the scope's {name} must be a collection")
    if len(value) > MAX_ALLOWED_SOURCES:
        raise ValueError(f"the scope's {name} may name at most {MAX_ALLOWED_SOURCES}")
    return value


def scoped_hidden_repositories(pot_id: str) -> frozenset[str] | None:
    """The repositories removed from ``pot_id``.

    The ``hidden_repositories`` callback for an embedding host's graph
    runtime, read from the scope's ``hidden_repositories`` attribute.
    """

    names = _scoped_collection(pot_id, "hidden_repositories")
    if names is None:
        return None
    # Validated but passed through as given: the visibility lookup normalizes
    # them, and needs a URL's scheme to know which older spelling it had.
    for name in names:
        if not (isinstance(name, str) and normalize_repo_ref(name)):
            raise ValueError(f"a hidden repository must be a name, not {name!r}")
    return frozenset(names)
