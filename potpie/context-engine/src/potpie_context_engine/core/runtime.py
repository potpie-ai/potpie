"""Graph runtime composition and async-safe service facade.

``build_graph_runtime`` and ``GraphRuntime`` are the supported composition
surface for an embedding host: a process that brings its own graph backend
and plan/inbox stores and serves many pots from one runtime. Import them from
``potpie_context_engine.api``; this module path is an implementation detail.
The bridges below are internal; ``run_in_worker_thread`` is how a host that
drives the sync operations from its event loop keeps async-only ports working.
"""

from __future__ import annotations

import asyncio
import importlib
import inspect
import logging
import re
from collections.abc import Awaitable, Callable, Collection, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from datetime import timedelta
from hashlib import sha256
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from potpie_context_engine.core.claim_codec import (
    claim_is_applicable,
    row_from_record,
)
from potpie_context_engine.core.commit_service import (
    UNNAMED_COMMIT_ACTOR,
    GraphCommitService,
    GraphCommitSurface,
    deny_commit_access,
)
from potpie_context_engine.core.definition import (
    DEFAULT_GRAPH_DEFINITION,
    GraphDefinition,
)
from potpie_context_engine.core.mutation_policy import (
    DEFAULT_MUTATION_POLICY,
    GraphMutationPolicy,
)
from potpie_context_engine.core.mutation_execution import MutationCapabilities
from potpie_context_engine.core.ports.claim_query import (
    AllowedSources,
    ClaimQueryFilter,
    ClaimRow,
    takes_keyword,
)
from potpie_context_engine.core.ports.graph.backend import GraphBackend
from potpie_context_engine.core.ports.graph.inbox_store import GraphInboxStorePort
from potpie_context_engine.core.ports.graph.plan_store import GraphPlanStorePort
from potpie_context_engine.core.reconciliation_config import (
    ReconciliationConfig,
)
from potpie_context_engine.core.reconciliation_flags import (
    reconciliation_config_from_env,
)
from potpie_context_engine.core.repository_visibility import (
    REPOSITORIES_PROPERTY,
    SOURCES_PROPERTY,
    NoteAuthor,
    allowed_for_read,
    allowed_lookup,
    documents_hidden,
    is_hidden,
    note_shown,
    own_values,
    opened_only,
    sources_of,
)
from potpie_context_engine.core.workbench_service import GraphWorkbenchService

#: A host's answer to "which repositories may this request read?".
AllowedRepositories = Callable[[str], Collection[str] | None]
#: A host's answer to "which source ids may this request read?".
AllowedSourceIds = Callable[[str], Collection[int] | None]
#: Both answers together, validated, as the read ports use them.
AllowedLookup = Callable[[str], AllowedSources | None]

if TYPE_CHECKING:
    from potpie_context_engine.core.ports.graph.preview_store import (
        RollbackPreviewStorePort,
    )
    from potpie_context_engine.core.ports.resource_index import ResourceIndexPort
    from potpie_context_engine.core.ports.resource_store import ResourceStorePort


class RuntimeCompositionError(TypeError):
    """Runtime wiring does not implement the documented public contracts."""


_BRIDGE_LOOP: ContextVar[asyncio.AbstractEventLoop | None] = ContextVar(
    "graph_runtime_bridge_loop", default=None
)
_LOG = logging.getLogger(__name__)


class _SyncAsyncBridge:
    """Bridge one named call without hiding a facade's protocol members."""

    def __init__(self, target: Any) -> None:
        self._target = target

    def call(self, name: str, *args: Any, **kwargs: Any) -> Any:
        sync_method = getattr(self._target, name, None)
        if callable(sync_method):
            return sync_method(*args, **kwargs)
        async_method = getattr(self._target, f"{name}_async", None)
        if not callable(async_method):
            raise AttributeError(name)
        loop = _BRIDGE_LOOP.get()
        if loop is None or not loop.is_running():
            raise RuntimeCompositionError(
                f"async-only port method {name!r} requires the GraphRuntime "
                "async service path (an *_async operation, or a sync call made "
                "through run_in_worker_thread)"
            )
        future = asyncio.run_coroutine_threadsafe(async_method(*args, **kwargs), loop)
        return future.result()

    async def call_async(self, name: str, *args: Any, **kwargs: Any) -> Any:
        return await self.call_async_named(name, f"{name}_async", *args, **kwargs)

    async def call_async_named(
        self,
        name: str,
        async_name: str,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        async_method = getattr(self._target, async_name, None)
        if callable(async_method):
            result = async_method(*args, **kwargs)
            return await result if inspect.isawaitable(result) else result
        sync_method = getattr(self._target, name, None)
        if not callable(sync_method):
            raise AttributeError(name)
        return await asyncio.to_thread(sync_method, *args, **kwargs)


def run_async_from_sync(operation, *args, **kwargs):
    """Enter one authorized async service without crossing an active driver loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        loop = _BRIDGE_LOOP.get()
        if loop is not None and loop.is_running():
            return asyncio.run_coroutine_threadsafe(
                operation(*args, **kwargs), loop
            ).result()
        return asyncio.run(operation(*args, **kwargs))
    raise RuntimeCompositionError("use the async operation inside a running event loop")


class _MutationPortBridge:
    """Protocol-visible facade for a sync or async mutation port."""

    def __init__(self, target: Any) -> None:
        self._target = target
        self._bridge = _SyncAsyncBridge(target)

    @property
    def capabilities(self) -> MutationCapabilities:
        declared = getattr(self._target, "capabilities", None)
        return (
            declared
            if isinstance(declared, MutationCapabilities)
            else MutationCapabilities()
        )

    @property
    def atomic_mutations_supported(self) -> bool:
        return self.capabilities.atomic_writes and self.capabilities.revision_check

    def current_version(self, *args: Any, **kwargs: Any) -> Any:
        return self._bridge.call("current_version", *args, **kwargs)

    async def current_version_async(self, *args: Any, **kwargs: Any) -> Any:
        return await self._bridge.call_async("current_version", *args, **kwargs)

    def compare_and_apply(self, *args: Any, **kwargs: Any) -> Any:
        return self._bridge.call("compare_and_apply", *args, **kwargs)

    async def compare_and_apply_async(self, *args: Any, **kwargs: Any) -> Any:
        return await self._bridge.call_async("compare_and_apply", *args, **kwargs)

    def apply(self, *args: Any, **kwargs: Any) -> Any:
        return self._bridge.call("apply", *args, **kwargs)

    async def apply_async(self, *args: Any, **kwargs: Any) -> Any:
        return await self._bridge.call_async("apply", *args, **kwargs)

    def lookup_execution(self, *args: Any, **kwargs: Any) -> Any:
        return self._bridge.call("lookup_execution", *args, **kwargs)

    async def lookup_execution_async(self, *args: Any, **kwargs: Any) -> Any:
        return await self._bridge.call_async("lookup_execution", *args, **kwargs)

    def invalidate(self, *args: Any, **kwargs: Any) -> Any:
        return self._bridge.call("invalidate", *args, **kwargs)

    async def invalidate_async(self, *args: Any, **kwargs: Any) -> Any:
        return await self._bridge.call_async("invalidate", *args, **kwargs)

    def reset_pot(self, *args: Any, **kwargs: Any) -> Any:
        return self._bridge.call("reset_pot", *args, **kwargs)

    async def reset_pot_async(self, *args: Any, **kwargs: Any) -> Any:
        return await self._bridge.call_async("reset_pot", *args, **kwargs)

    def readiness(self, *args: Any, **kwargs: Any) -> Any:
        return self._bridge.call("readiness", *args, **kwargs)

    async def readiness_async(self, *args: Any, **kwargs: Any) -> Any:
        return await self._bridge.call_async("readiness", *args, **kwargs)


def _hides_in_query(target: Any) -> bool:
    """Whether a port applies allowed sources inside its own queries."""
    return bool(getattr(target, "hides_in_query", False))


class _ClaimQueryPortBridge:
    """Protocol-visible facade for a sync or async claim-query port.

    With a host's ``allowed`` lookup it leaves out, on every read that
    filters, the claims and entities the allowed sources do not show: inside
    the port's query when the port declares ``hides_in_query``, otherwise
    here after reading.
    """

    def __init__(self, target: Any, allowed: AllowedLookup | None = None) -> None:
        self._target = target
        self._bridge = _SyncAsyncBridge(target)
        self._allowed = allowed
        self._in_query = _hides_in_query(target)

    @property
    def match_mode(self) -> str:
        return getattr(self._target, "match_mode", "lexical")

    @property
    def scores_calibrated(self) -> bool:
        return bool(getattr(self._target, "scores_calibrated", False))

    def _asked(
        self, filter_: ClaimQueryFilter, allowed: AllowedSources
    ) -> ClaimQueryFilter:
        if self._in_query:
            return replace(filter_, allowed=allowed)
        return _wider(filter_)

    def _visible(self, rows: Any, allowed: AllowedSources, limit: int | None) -> Any:
        return rows if self._in_query else _visible_rows(rows, allowed, limit)

    def find_claims(self, filter_: ClaimQueryFilter) -> Any:
        allowed = allowed_for_read(self._allowed, filter_.pot_id)
        if allowed is None:
            return self._bridge.call("find_claims", filter_)
        own = _own(allowed)
        rows = self._bridge.call("find_claims", self._asked(filter_, own))
        rows = _noted_rows(self._visible(rows, own, filter_.limit), own)
        extra = _opened_filter(filter_, allowed)
        if extra is None:
            return rows
        found = self.opened(extra, allowed)
        return _with_opened(rows, found, allowed, filter_.fact_query, filter_.limit)

    async def find_claims_async(self, filter_: ClaimQueryFilter) -> Any:
        allowed = allowed_for_read(self._allowed, filter_.pot_id)
        if allowed is None:
            return await self._bridge.call_async("find_claims", filter_)
        own = _own(allowed)
        rows = await self._bridge.call_async("find_claims", self._asked(filter_, own))
        rows = _noted_rows(self._visible(rows, own, filter_.limit), own)
        extra = _opened_filter(filter_, allowed)
        if extra is None:
            return rows
        found = await self.opened_async(extra, allowed)
        return _with_opened(rows, found, allowed, filter_.fact_query, filter_.limit)

    def _opened_asked(
        self, filter_: ClaimQueryFilter, allowed: AllowedSources
    ) -> ClaimQueryFilter:
        if self._in_query:
            return replace(filter_, allowed=replace(allowed, only_opened=True))
        # The port cannot tell opened claims apart: look at all of them.
        return replace(filter_, limit=None)

    def opened(self, filter_: ClaimQueryFilter, allowed: AllowedSources) -> Any:
        """The stored claims an ``_opened_filter`` finds, not yet cut down."""
        return self._bridge.call("find_claims", self._opened_asked(filter_, allowed))

    async def opened_async(
        self, filter_: ClaimQueryFilter, allowed: AllowedSources
    ) -> Any:
        return await self._bridge.call_async(
            "find_claims", self._opened_asked(filter_, allowed)
        )

    def entity_labels(self, *, pot_id: str, entity_keys: Any) -> Any:
        keys = tuple(entity_keys)
        allowed = allowed_for_read(self._allowed, pot_id)
        if allowed is not None and self._in_query:
            return self._bridge.call(
                "entity_labels", pot_id=pot_id, entity_keys=keys, allowed=allowed
            )
        labels = self._bridge.call("entity_labels", pot_id=pot_id, entity_keys=keys)
        if allowed is None:
            return labels
        visible = self.entity_properties_many(pot_id=pot_id, entity_keys=keys)
        return {key: value for key, value in labels.items() if visible.get(key)}

    async def entity_labels_async(self, *, pot_id: str, entity_keys: Any) -> Any:
        keys = tuple(entity_keys)
        allowed = allowed_for_read(self._allowed, pot_id)
        if allowed is not None and self._in_query:
            return await self._bridge.call_async(
                "entity_labels", pot_id=pot_id, entity_keys=keys, allowed=allowed
            )
        labels = await self._bridge.call_async(
            "entity_labels", pot_id=pot_id, entity_keys=keys
        )
        if allowed is None:
            return labels
        out = {}
        for key, value in labels.items():
            if await self.entity_properties_async(pot_id=pot_id, entity_key=key):
                out[key] = value
        return out

    def entity_properties_many(self, *, pot_id, entity_keys, include_retired=False):
        allowed = allowed_for_read(self._allowed, pot_id)
        # A port that hides in its query leaves hidden entities out itself.
        extra = {"allowed": allowed} if allowed is not None and self._in_query else {}
        bulk = getattr(self._target, "entity_properties_many", None)
        if not callable(bulk):
            bulk = getattr(self._target, "entity_properties_many_async", None)
        if callable(bulk):
            retired = (
                {"include_retired": True}
                if include_retired and takes_keyword(bulk, "include_retired")
                else {}
            )
            found = self._bridge.call(
                "entity_properties_many",
                pot_id=pot_id,
                entity_keys=entity_keys,
                **extra,
                **retired,
            )
        else:
            found = {
                key: self._bridge.call(
                    "entity_properties", pot_id=pot_id, entity_key=key, **extra
                )
                for key in entity_keys
            }
        if allowed is None:
            return found
        if not extra:
            found = {
                key: ({} if is_hidden(props, allowed) else props)
                for key, props in found.items()
            }
        for key, props in found.items():
            _note_entity(props, key)
        return {key: own_values(props, allowed) for key, props in found.items()}

    def entity_properties(self, *, pot_id: str, entity_key: str) -> Any:
        allowed = allowed_for_read(self._allowed, pot_id)
        extra = {"allowed": allowed} if allowed is not None and self._in_query else {}
        props = self._bridge.call(
            "entity_properties", pot_id=pot_id, entity_key=entity_key, **extra
        )
        if not extra and is_hidden(props, allowed):
            return {}
        if allowed is not None:
            _note_entity(props, entity_key)
        return own_values(props, allowed)

    async def entity_properties_async(self, *, pot_id: str, entity_key: str) -> Any:
        allowed = allowed_for_read(self._allowed, pot_id)
        extra = {"allowed": allowed} if allowed is not None and self._in_query else {}
        props = await self._bridge.call_async(
            "entity_properties", pot_id=pot_id, entity_key=entity_key, **extra
        )
        if not extra and is_hidden(props, allowed):
            return {}
        if allowed is not None:
            _note_entity(props, entity_key)
        return own_values(props, allowed)


def _wider(filter_: ClaimQueryFilter) -> ClaimQueryFilter:
    """Ask for more than the caller's limit, since hidden rows are dropped after.

    A similarity search needs a bound, so it asks for a few times the limit;
    any other read asks for everything that matches.
    """
    if filter_.limit is None:
        return filter_
    return replace(filter_, limit=filter_.limit * 4 if filter_.fact_query else None)


def _visible_rows(rows: Any, allowed: AllowedSources, limit: int | None) -> list:
    visible = [
        row for row in rows if not is_hidden(row.properties, allowed, row.predicate)
    ]
    return visible if limit is None else visible[:limit]


def _structure_text(subject: str, predicate: str, obj: str) -> str:
    return f"{subject} {predicate.lower().replace('_', ' ')} {obj}"


def _structure(
    pot_id: str,
    subject: str,
    predicate: str,
    obj: str,
    properties: Mapping[str, Any],
) -> dict[str, Any]:
    """What a claim seen only through an opened source keeps: who it is about,
    how they relate and which sources it came from. Its key is made from
    that alone: the stored one carries a hash of the source reference."""
    named = "\0".join((pot_id, subject, predicate, obj))
    return {
        "claim_key": f"opened:{sha256(named.encode()).hexdigest()[:16]}",
        "name": predicate,
        "fact": _structure_text(subject, predicate, obj),
        "opened": True,
        **{
            name: properties[name]
            for name in (SOURCES_PROPERTY, REPOSITORIES_PROPERTY)
            if name in properties
        },
    }


#: The most opened claims one read looks at beside the reader's own.
_OPENED_LIMIT = 200

#: Filters over what an opened claim does not show. A read that uses one finds
#: no opened claim, or its answer would tell what the filter matched.
_CONTENT_FILTERS = (
    "claim_key_in",
    "record_id_in",
    "mutation_id_in",
    "source_ref_in",
    "valid_at_after",
    "valid_at_before",
    "as_of",
    "source_system_in",
    "exact_text_in",
    "exact_text_pattern",
    "environment_in",
    "truth_in",
    "subject_label",
    "object_label",
    "endpoint_label",
)


def _asks_content(filter_: ClaimQueryFilter | None) -> bool:
    """Whether which claims ``filter_`` finds depends on what their source wrote."""
    return filter_ is not None and bool(
        filter_.fact_query or any(getattr(filter_, name) for name in _CONTENT_FILTERS)
    )


def _own(allowed: AllowedSources) -> AllowedSources:
    """``allowed`` without what other sources opened."""
    if not (allowed.opened_ids or allowed.opened_repositories):
        return allowed
    return replace(allowed, opened_ids=frozenset(), opened_repositories=frozenset())


def _opened_filter(
    filter_: ClaimQueryFilter, allowed: AllowedSources
) -> ClaimQueryFilter | None:
    """The read that finds the opened claims ``filter_`` may show, or ``None``.

    It asks by structure alone: neither which claims come back nor their order
    may depend on what their source wrote.
    """
    opened = {name for _, name in allowed.opened_ids}
    if filter_.predicate_in:
        opened &= set(filter_.predicate_in)
    if not opened or _asks_content(replace(filter_, fact_query=None)):
        return None
    return replace(
        filter_,
        predicate_in=tuple(sorted(opened)),
        include_invalidated=False,
        include_retired=False,
        fact_query=None,
        limit=_OPENED_LIMIT,
    )


def _words(text: str) -> set[str]:
    return {word for word in re.findall(r"[a-z0-9]+", text.lower()) if len(word) > 2}


def _with_opened(
    rows: list,
    found: Any,
    allowed: AllowedSources,
    query: str | None,
    limit: int | None,
) -> list:
    """``rows`` and, of ``found``, each opened claim cut to its structure:
    none of the words, dates or evidence its source wrote. With a query, only
    those whose structure shares a word with it."""
    asked = _words(query) if query else set()
    structures: dict[str, ClaimRow] = {}
    for row in found:
        if not opened_only(row.properties, allowed, row.predicate):
            continue
        kept = _structure(
            row.pot_id, row.subject_key, row.predicate, row.object_key, row.properties
        )
        if query:
            shared = asked & _words(kept["fact"])
            if not shared:
                continue
            kept["semantic_similarity"] = len(shared) / len(asked)
        structures.setdefault(
            kept["claim_key"],
            ClaimRow(
                pot_id=row.pot_id,
                predicate=row.predicate,
                subject_key=row.subject_key,
                object_key=row.object_key,
                fact=kept["fact"],
                properties=kept,
                claim_key=kept["claim_key"],
                subgraph=row.subgraph,
            ),
        )
    opened = sorted(
        structures.values(),
        key=lambda row: (
            -row.properties.get("semantic_similarity", 0.0),
            row.subject_key,
            row.predicate,
            row.object_key,
        ),
    )
    if limit is None:
        return [*rows, *opened]
    # The reader's own come first; opened ones take what is left of the page,
    # and at least a quarter of it.
    own = rows[: max(limit - len(opened), limit - limit // 4)]
    return [*own, *opened[: limit - len(own)]]


def _note_claim(
    properties: Mapping[str, Any],
    allowed: AllowedSources,
    claim_key: Any,
    subject: str,
    predicate: str,
    obj: str,
    *texts: Any,
) -> None:
    """Note a claim's sources for the host. One seen only through an opened
    source is nothing the reader could read, so it is not theirs to lose."""
    if not opened_only(properties, allowed, predicate):
        named = [(name,) for name in (claim_key, *texts) if isinstance(name, str)]
        note_shown(sources_of(properties), *named, (subject, obj))


def _note_entity(properties: Mapping[str, Any] | None, key: str) -> None:
    note_shown(sources_of(properties), (key,))


def _noted_rows(rows: Any, allowed: AllowedSources) -> list:
    rows = list(rows)
    for row in rows:
        _note_claim(
            row.properties,
            allowed,
            row.claim_key,
            row.subject_key,
            row.predicate,
            row.object_key,
            row.fact,
            row.description,
        )
    return rows


def _shown_slice(graph_slice: Any, allowed: AllowedSources | None) -> Any:
    """``graph_slice`` with each claim seen only through an opened source cut
    to its structure, as ``_shown_rows`` does."""
    if allowed is not None:
        for node in graph_slice.nodes:
            _note_entity(node.properties, node.key)
        for edge in graph_slice.edges:
            _note_claim(
                edge.properties,
                allowed,
                edge.properties.get("claim_key"),
                edge.from_key,
                edge.predicate,
                edge.to_key,
            )
        graph_slice = replace(
            graph_slice,
            nodes=tuple(
                replace(node, properties=own_values(node.properties, allowed))
                for node in graph_slice.nodes
            ),
        )
    if allowed is None or not (allowed.opened_ids or allowed.opened_repositories):
        return graph_slice
    edges: list = []
    structures: set[str] = set()
    for edge in graph_slice.edges:
        if opened_only(edge.properties, allowed, edge.predicate):
            if not claim_is_applicable(row_from_record({"props": edge.properties})):
                continue  # Only what holds now is opened.
            kept = _structure(
                graph_slice.pot_id,
                edge.from_key,
                edge.predicate,
                edge.to_key,
                edge.properties,
            )
            if kept["claim_key"] in structures:
                continue  # How often it was said is not structure either.
            structures.add(kept["claim_key"])
            edge = replace(edge, properties=kept)
        edges.append(edge)
    return replace(graph_slice, edges=tuple(edges))


def _visible_slice(graph_slice: Any, allowed: AllowedSources) -> Any:
    """What a reader allowed ``allowed`` sees of a slice.

    A claim shows when its own sources are allowed. An entity shows when its
    own are; one that a source the reader may not read also knew is left out
    of the nodes, so a claim that reaches it names it by its key alone, and
    none of what that source may have written about it shows.
    """
    return replace(
        graph_slice,
        nodes=tuple(
            n for n in graph_slice.nodes if not is_hidden(n.properties, allowed)
        ),
        edges=tuple(
            e
            for e in graph_slice.edges
            if not is_hidden(e.properties, allowed, e.predicate)
        ),
    )


class _SemanticPortBridge:
    def __init__(
        self,
        target: Any,
        allowed: AllowedLookup | None = None,
        claims: _ClaimQueryPortBridge | None = None,
    ) -> None:
        self._bridge = _SyncAsyncBridge(target)
        self._allowed = allowed
        self._claims = claims
        self._in_query = _hides_in_query(target)

    def _request(
        self, pot_id: str, k: int, kwargs: dict[str, Any]
    ) -> tuple[AllowedSources | None, int, dict[str, Any]]:
        """What the read allows, and the ``k`` and arguments to search with:
        the reader's own sources alone, since what a search finds and in which
        order depends on the words a claim's source wrote."""
        allowed = allowed_for_read(self._allowed, pot_id)
        if allowed is None:
            return None, k, kwargs
        if self._in_query:
            base = kwargs.get("filter_") or ClaimQueryFilter(pot_id=pot_id)
            return (
                allowed,
                k,
                {**kwargs, "filter_": replace(base, allowed=_own(allowed))},
            )
        return allowed, k * 4, kwargs

    def _own_rows(self, rows: Any, allowed: AllowedSources, k: int) -> list:
        own = _own(allowed)
        rows = rows if self._in_query else _visible_rows(rows, own, k)
        return _noted_rows(rows, own)

    def _opened(
        self, pot_id: str, allowed: AllowedSources, kwargs: dict[str, Any]
    ) -> ClaimQueryFilter | None:
        if self._claims is None:
            return None
        base = kwargs.get("filter_") or ClaimQueryFilter(pot_id=pot_id)
        return _opened_filter(base, allowed)

    def search(self, *, pot_id: str, query: str, k: int = 10, **kwargs: Any) -> Any:
        allowed, ask, asked = self._request(pot_id, k, kwargs)
        rows = self._bridge.call("search", pot_id=pot_id, query=query, k=ask, **asked)
        if allowed is None:
            return rows
        rows = self._own_rows(rows, allowed, k)
        extra = self._opened(pot_id, allowed, kwargs)
        if extra is None:
            return rows
        found = self._claims.opened(extra, allowed)
        return _with_opened(rows, found, allowed, query, k)

    async def search_async(
        self, *, pot_id: str, query: str, k: int = 10, **kwargs: Any
    ) -> Any:
        allowed, ask, asked = self._request(pot_id, k, kwargs)
        rows = await self._bridge.call_async(
            "search", pot_id=pot_id, query=query, k=ask, **asked
        )
        if allowed is None:
            return rows
        rows = self._own_rows(rows, allowed, k)
        extra = self._opened(pot_id, allowed, kwargs)
        if extra is None:
            return rows
        found = await self._claims.opened_async(extra, allowed)
        return _with_opened(rows, found, allowed, query, k)


class _InspectionPortBridge:
    def __init__(
        self,
        target: Any,
        allowed: AllowedLookup | None = None,
        claims: _ClaimQueryPortBridge | None = None,
    ) -> None:
        self._bridge = _SyncAsyncBridge(target)
        self._allowed = allowed
        self._claims = claims
        self._in_query = _hides_in_query(target)

    def _allowed_for(
        self, pot_id: str, kwargs: dict[str, Any]
    ) -> AllowedSources | None:
        allowed = allowed_for_read(self._allowed, pot_id)
        if allowed is not None and _asks_content(kwargs.get("filter_")):
            return _own(allowed)
        return allowed

    def _args(self, pot_id: str, kwargs: dict[str, Any]) -> dict[str, Any]:
        """A call's arguments, with the allowed sources for a port that takes them."""
        allowed = self._allowed_for(pot_id, kwargs)
        if allowed is not None and self._in_query:
            return {"pot_id": pot_id, **kwargs, "allowed": allowed}
        return {"pot_id": pot_id, **kwargs}

    def _slice(self, graph_slice: Any, pot_id: str, kwargs: dict[str, Any]) -> Any:
        allowed = self._allowed_for(pot_id, kwargs)
        if allowed is None:
            return graph_slice
        if not self._in_query:
            graph_slice = _visible_slice(graph_slice, allowed)
        return _shown_slice(graph_slice, allowed)

    def _path(self, graph_slice: Any, pot_id: str, kwargs: dict[str, Any]) -> Any:
        # A path with a hidden step is no path the caller may see.
        shown = self._slice(graph_slice, pot_id, kwargs)
        whole = len(shown.nodes) == len(graph_slice.nodes) and len(shown.edges) == len(
            graph_slice.edges
        )
        return shown if whole else replace(graph_slice, nodes=(), edges=())

    def neighborhood(self, *, pot_id: str, **kwargs: Any) -> Any:
        return self._slice(
            self._bridge.call("neighborhood", **self._args(pot_id, kwargs)),
            pot_id,
            kwargs,
        )

    async def neighborhood_async(self, *, pot_id: str, **kwargs: Any) -> Any:
        return self._slice(
            await self._bridge.call_async("neighborhood", **self._args(pot_id, kwargs)),
            pot_id,
            kwargs,
        )

    def path(self, *, pot_id: str, **kwargs: Any) -> Any:
        return self._path(
            self._bridge.call("path", **self._args(pot_id, kwargs)), pot_id, kwargs
        )

    async def path_async(self, *, pot_id: str, **kwargs: Any) -> Any:
        return self._path(
            await self._bridge.call_async("path", **self._args(pot_id, kwargs)),
            pot_id,
            kwargs,
        )

    def labels(self, *, pot_id: str, entity_keys: Any) -> Any:
        keys = tuple(entity_keys)
        args = self._args(pot_id, {"entity_keys": keys})
        labels = self._bridge.call("labels", **args)
        if (
            "allowed" in args
            or self._claims is None
            or allowed_for_read(self._allowed, pot_id) is None
        ):
            return labels
        visible = self._claims.entity_properties_many(pot_id=pot_id, entity_keys=keys)
        return {key: value for key, value in labels.items() if visible.get(key)}

    async def labels_async(self, *, pot_id: str, entity_keys: Any) -> Any:
        keys = tuple(entity_keys)
        args = self._args(pot_id, {"entity_keys": keys})
        labels = await self._bridge.call_async("labels", **args)
        if (
            "allowed" in args
            or self._claims is None
            or allowed_for_read(self._allowed, pot_id) is None
        ):
            return labels
        out = {}
        for key, value in labels.items():
            if await self._claims.entity_properties_async(
                pot_id=pot_id, entity_key=key
            ):
                out[key] = value
        return out

    def slice(self, *, pot_id: str, **kwargs: Any) -> Any:
        return self._slice(
            self._bridge.call("slice", **self._args(pot_id, kwargs)), pot_id, kwargs
        )

    async def slice_async(self, *, pot_id: str, **kwargs: Any) -> Any:
        return self._slice(
            await self._bridge.call_async("slice", **self._args(pot_id, kwargs)),
            pot_id,
            kwargs,
        )


class _AnalyticsPortBridge:
    """Pot-wide numbers: counts, freshness and quality move when any source
    writes, so a read that may not see the whole pot gets none."""

    def __init__(self, target: Any, allowed: AllowedLookup | None = None) -> None:
        self._bridge = _SyncAsyncBridge(target)
        self._allowed = allowed

    def _withheld(self, args: tuple, kwargs: dict) -> bool:
        pot_id = kwargs.get("pot_id", args[0] if args else None)
        return isinstance(pot_id, str) and documents_hidden(
            allowed_for_read(self._allowed, pot_id)
        )

    def _pot_wide(self, name: str, args: tuple, kwargs: dict) -> Any:
        return (
            {}
            if self._withheld(args, kwargs)
            else self._bridge.call(name, *args, **kwargs)
        )

    async def _pot_wide_async(self, name: str, args: tuple, kwargs: dict) -> Any:
        if self._withheld(args, kwargs):
            return {}
        return await self._bridge.call_async(name, *args, **kwargs)

    def counts(self, *args: Any, **kwargs: Any) -> Any:
        return self._pot_wide("counts", args, kwargs)

    async def counts_async(self, *args: Any, **kwargs: Any) -> Any:
        return await self._pot_wide_async("counts", args, kwargs)

    def freshness(self, *args: Any, **kwargs: Any) -> Any:
        return self._pot_wide("freshness", args, kwargs)

    async def freshness_async(self, *args: Any, **kwargs: Any) -> Any:
        return await self._pot_wide_async("freshness", args, kwargs)

    def quality(self, *args: Any, **kwargs: Any) -> Any:
        return self._pot_wide("quality", args, kwargs)

    async def quality_async(self, *args: Any, **kwargs: Any) -> Any:
        return await self._pot_wide_async("quality", args, kwargs)

    def repair(self, *args: Any, **kwargs: Any) -> Any:
        return self._bridge.call("repair", *args, **kwargs)

    def integrity(self, pot_id: str) -> tuple[str, ...] | None:
        """Whole-pot integrity issues, or None when the backend has no check."""
        if not callable(getattr(self._bridge._target, "integrity", None)):
            return None
        return tuple(self._bridge.call("integrity", pot_id))

    async def repair_async(self, *args: Any, **kwargs: Any) -> Any:
        return await self._bridge.call_async("repair", *args, **kwargs)


class _SnapshotPortBridge:
    def __init__(self, target: Any) -> None:
        self._bridge = _SyncAsyncBridge(target)

    def export_data(self, *args: Any, **kwargs: Any) -> Any:
        return self._bridge.call("export_data", *args, **kwargs)

    async def export_data_async(self, *args: Any, **kwargs: Any) -> Any:
        return await self._bridge.call_async("export_data", *args, **kwargs)

    def import_data(self, *args: Any, **kwargs: Any) -> Any:
        return self._bridge.call("import_data", *args, **kwargs)

    async def import_data_async(self, *args: Any, **kwargs: Any) -> Any:
        return await self._bridge.call_async("import_data", *args, **kwargs)

    def export(self, *args: Any, **kwargs: Any) -> Any:
        return self._bridge.call("export", *args, **kwargs)

    async def export_async(self, *args: Any, **kwargs: Any) -> Any:
        return await self._bridge.call_async("export", *args, **kwargs)

    def import_(self, *args: Any, **kwargs: Any) -> Any:
        return self._bridge.call("import_", *args, **kwargs)

    async def import_async(self, *args: Any, **kwargs: Any) -> Any:
        return await self._bridge.call_async_named(
            "import_", "import_async", *args, **kwargs
        )


class _StoreBridge:
    """Protocol-visible facade for a sync or async inbox store."""

    def __init__(self, target: Any) -> None:
        self._bridge = _SyncAsyncBridge(target)

    def save(self, *args: Any, **kwargs: Any) -> Any:
        return self._bridge.call("save", *args, **kwargs)

    async def save_async(self, *args: Any, **kwargs: Any) -> Any:
        return await self._bridge.call_async("save", *args, **kwargs)

    def get(self, *args: Any, **kwargs: Any) -> Any:
        return self._bridge.call("get", *args, **kwargs)

    async def get_async(self, *args: Any, **kwargs: Any) -> Any:
        return await self._bridge.call_async("get", *args, **kwargs)

    def list(self, *args: Any, **kwargs: Any) -> Any:
        return self._bridge.call("list", *args, **kwargs)

    async def list_async(self, *args: Any, **kwargs: Any) -> Any:
        return await self._bridge.call_async("list", *args, **kwargs)


class _PlanStoreBridge(_StoreBridge):
    """Plan-store facade including the atomic commit-state transition."""

    def reserve_idempotency(self, *args: Any, **kwargs: Any) -> Any:
        self._require_reservation()
        return self._bridge.call("reserve_idempotency", *args, **kwargs)

    async def reserve_idempotency_async(self, *args: Any, **kwargs: Any) -> Any:
        self._require_reservation()
        return await self._bridge.call_async("reserve_idempotency", *args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        # Expose the target's keyed reservation lookup only when it has one,
        # so callers fall back to listing for stores without it.
        if name == "get_reservation" and any(
            callable(getattr(self._bridge._target, candidate, None))
            for candidate in ("get_reservation", "get_reservation_async")
        ):
            return lambda **kwargs: self._bridge.call("get_reservation", **kwargs)
        raise AttributeError(name)

    def _require_reservation(self) -> None:
        if not any(
            callable(getattr(self._bridge._target, name, None))
            for name in ("reserve_idempotency", "reserve_idempotency_async")
        ):
            raise ValueError("plan store does not support atomic request reservation")

    def compare_and_set(self, *args: Any, **kwargs: Any) -> Any:
        return self._bridge.call("compare_and_set", *args, **kwargs)

    async def compare_and_set_async(self, *args: Any, **kwargs: Any) -> Any:
        return await self._bridge.call_async("compare_and_set", *args, **kwargs)


class _InboxStoreBridge(_StoreBridge):
    """Inbox-store facade including the atomic claim transition."""

    def compare_and_set(self, *args: Any, **kwargs: Any) -> Any:
        return self._bridge.call("compare_and_set", *args, **kwargs)

    async def compare_and_set_async(self, *args: Any, **kwargs: Any) -> Any:
        return await self._bridge.call_async("compare_and_set", *args, **kwargs)


class _ResourceIndexBridge:
    """The resource index, answering a read that may not see documents as
    one that found none. The search still runs, so the answer takes as long."""

    def __init__(self, index, allowed: Callable[[str], AllowedSources | None]) -> None:
        self._index = index
        self._allowed = allowed

    def search(self, *, pot_id: str, **kwargs):
        result = self._index.search(pot_id=pot_id, **kwargs)
        allowed = allowed_for_read(self._allowed, pot_id)
        if not documents_hidden(allowed):
            if allowed is not None and result.hits:
                # A document records no source: it can be from any of them.
                note_shown(allowed.ids, ())
            return result
        return replace(result, hits=(), lexical_candidates=0, semantic_candidates=0)

    def __getattr__(self, name: str):
        return getattr(self._index, name)


class _BackendBridge:
    """Protocol-visible facade for a backend with async-capable nested ports."""

    def __init__(self, backend: Any, allowed: AllowedLookup | None = None) -> None:
        self._backend = backend
        self._allowed = allowed
        self._mutation = _MutationPortBridge(backend.mutation)
        self._claim_query = _ClaimQueryPortBridge(backend.claim_query, allowed)
        self._semantic = _SemanticPortBridge(
            backend.semantic, allowed, self._claim_query
        )
        self._inspection = _InspectionPortBridge(
            backend.inspection, allowed, self._claim_query
        )
        self._analytics = _AnalyticsPortBridge(backend.analytics, allowed)
        self._snapshot = _SnapshotPortBridge(backend.snapshot)

    @property
    def profile(self) -> str:
        return self._backend.profile

    @property
    def match_mode(self) -> str:
        mode = getattr(self._backend, "match_mode", None)
        return mode if mode is not None else self._claim_query.match_mode

    @property
    def mutation(self) -> _MutationPortBridge:
        return self._mutation

    @property
    def claim_query(self) -> _ClaimQueryPortBridge:
        return self._claim_query

    @property
    def semantic(self) -> _SemanticPortBridge:
        return self._semantic

    @property
    def inspection(self) -> _InspectionPortBridge:
        return self._inspection

    @property
    def analytics(self) -> _AnalyticsPortBridge:
        return self._analytics

    @property
    def snapshot(self) -> _SnapshotPortBridge:
        return self._snapshot

    @property
    def journal(self):
        return getattr(self._backend, "journal", None)

    def capabilities(self) -> Any:
        return self._backend.capabilities()

    def bind_definition(self, definition: GraphDefinition) -> _BackendBridge:
        return _BackendBridge(self._backend.bind_definition(definition), self._allowed)


@runtime_checkable
class GraphObserver(Protocol):
    def observe(self, event: str, fields: Mapping[str, Any]) -> None: ...


@dataclass(frozen=True, slots=True)
class NoOpGraphObserver:
    def observe(self, event: str, fields: Mapping[str, Any]) -> None:
        del event, fields


@dataclass(frozen=True, slots=True)
class GraphRuntime(GraphCommitSurface):
    """One fully wired graph runtime sharing one definition and policy.

    Build it with :func:`build_graph_runtime`; do not construct or
    ``dataclasses.replace`` it directly. A runtime is not bound to a pot: every
    operation that touches context data takes the pot explicitly, and the host
    authenticates the caller and authorizes that pot before calling.

    Stable for embedding hosts:

    * attributes ``backend`` (the definition-bound, sync/async-bridged view of
      the supplied backend, satisfying ``GraphBackend``), ``plan_store``,
      ``inbox_store``, ``definition``, ``policy``, ``reconciliation_config``,
      ``observability`` and ``graph`` (a ``GraphService``);
    * the operations ``status``, ``catalog``, ``resolve``, ``describe``,
      ``read``, ``search``, ``record``, ``search_entities``, ``mutate``,
      ``propose``, ``commit``, ``commit_status``, ``verify_commit``,
      ``history``, ``quality`` and the ``inbox_*`` family;
    * the commit-history operations ``journal_status``, ``commits``,
      ``commit_show``, ``revert_preview``, ``rollback_preview``,
      ``apply_preview``, ``disable_rollback`` and ``rebuild_commits``.

    Every operation has an ``*_async`` twin; use the twin from inside a running
    event loop. A host that calls the sync operations, or the services built
    over this runtime (``graph``, ``workbench``), from a coroutine runs them
    through :func:`run_in_worker_thread`, never a bare ``asyncio.to_thread``,
    so async-only ports still run on its loop. ``workbench``,
    ``commit_service``, ``commit_mirror`` and underscore members are
    composition details with no stability promise.
    """

    backend: GraphBackend
    plan_store: GraphPlanStorePort
    inbox_store: GraphInboxStorePort | None
    definition: GraphDefinition
    policy: GraphMutationPolicy
    reconciliation_config: ReconciliationConfig
    observability: GraphObserver
    graph: Any
    workbench: GraphWorkbenchService
    commit_mirror: Any = None
    commit_service: Any = None

    def _notify(self, event: str, fields: Mapping[str, Any]) -> None:
        try:
            self.observability.observe(event, fields)
        except Exception:
            _LOG.warning("graph observer failed for %s", event, exc_info=True)

    def status(self, pot_id: str) -> dict[str, Any]:
        data_plane = self.graph.data_plane_status(pot_id)
        return {
            "pot_id": pot_id,
            "definition": self.definition.status_metadata(),
            "backend": {
                "profile": data_plane.backend_profile,
                "ready": data_plane.backend_ready,
                "detail": data_plane.detail,
                "match_mode": data_plane.match_mode,
                "counts": dict(data_plane.counts),
                "freshness": dict(data_plane.freshness),
                "quality": dict(data_plane.quality),
            },
            "readers": sorted(data_plane.reader_backed_includes),
        }

    def catalog(self, request):
        return self.graph.catalog(request)

    def resolve(self, request):
        return self.graph.resolve(request)

    def describe(self, request):
        return self.graph.describe(request)

    def read(self, request):
        result = self.graph.read(request)
        self._notify(
            "graph.read",
            {
                "pot_id": request.pot_id,
                "view": f"{request.subgraph}.{request.view}",
                "ok": result.ok,
            },
        )
        return result

    def search(self, request):
        return self.graph.search(request)

    def record(self, request):
        return self.graph.record(request)

    def search_entities(self, request):
        return self.graph.search_entities(request)

    def mutate(self, request):
        result = self.graph.mutate(request)
        self._notify(
            "graph.mutate",
            {
                "pot_id": request.pot_id,
                "status": result.status,
                "mutation_id": result.mutation_id,
                "ok": result.ok,
            },
        )
        return result

    def propose(
        self,
        payload,
        *,
        pot_id: str,
        ttl_seconds: int | None = None,
        approved_by: str | None = None,
    ):
        result = self.workbench.propose(
            payload,
            pot_id=pot_id,
            ttl_seconds=ttl_seconds,
            approved_by=approved_by,
        )
        self._notify(
            "graph.propose",
            {
                "pot_id": pot_id,
                "plan_id": result.plan_id,
                "status": result.status,
                "ok": result.ok,
            },
        )
        return result

    def commit(
        self,
        plan_id: str,
        *,
        pot_id: str,
        approved_by: str | None = None,
        verify: bool = False,
        recover_stale: bool = True,
        defer_verification: bool = False,
    ):
        result = self.workbench.commit(
            plan_id,
            pot_id=pot_id,
            approved_by=approved_by,
            verify=verify,
            recover_stale=recover_stale,
            defer_verification=defer_verification,
        )
        self._notify(
            "graph.commit",
            {
                "pot_id": pot_id,
                "plan_id": plan_id,
                "mutation_id": result.mutation_id,
                "status": result.status,
                "ok": result.ok,
            },
        )
        return result

    def commit_status(self, plan_id: str, *, pot_id: str):
        return self.workbench.commit_status(plan_id, pot_id=pot_id)

    def verify_commit(self, plan_id: str, *, pot_id: str):
        return self.workbench.verify_commit(plan_id, pot_id=pot_id)

    def history(self, **kwargs):
        return self.workbench.history(**kwargs)

    def quality(self, **kwargs):
        return self.workbench.quality(**kwargs)

    def inbox_add(self, **kwargs):
        return self.workbench.inbox_add(**kwargs)

    def inbox_list(self, **kwargs):
        return self.workbench.inbox_list(**kwargs)

    def inbox_show(self, **kwargs):
        return self.workbench.inbox_show(**kwargs)

    def inbox_claim(self, **kwargs):
        return self.workbench.inbox_claim(**kwargs)

    def inbox_mark_applied(self, **kwargs):
        return self.workbench.inbox_mark_applied(**kwargs)

    def inbox_mark_rejected(self, **kwargs):
        return self.workbench.inbox_mark_rejected(**kwargs)

    def inbox_close(self, **kwargs):
        return self.workbench.inbox_close(**kwargs)

    async def status_async(self, pot_id: str) -> dict[str, Any]:
        return await run_in_worker_thread(self.status, pot_id)

    async def catalog_async(self, request):
        return await _async_call(self.graph, "catalog", request)

    async def resolve_async(self, request):
        return await _async_call(self.graph, "resolve", request)

    async def describe_async(self, request):
        return await _async_call(self.graph, "describe", request)

    async def read_async(self, request):
        result = await _async_call(self.graph, "read", request)
        self._notify(
            "graph.read",
            {
                "pot_id": request.pot_id,
                "view": f"{request.subgraph}.{request.view}",
                "ok": result.ok,
            },
        )
        return result

    async def search_async(self, request):
        return await _async_call(self.graph, "search", request)

    async def record_async(self, request):
        return await _async_call(self.graph, "record", request)

    async def search_entities_async(self, request):
        return await _async_call(self.graph, "search_entities", request)

    async def mutate_async(self, request):
        result = await _async_call(self.graph, "mutate", request)
        self._notify(
            "graph.mutate",
            {
                "pot_id": request.pot_id,
                "status": result.status,
                "mutation_id": result.mutation_id,
                "ok": result.ok,
            },
        )
        return result

    async def propose_async(
        self,
        payload,
        *,
        pot_id: str,
        ttl_seconds: int | None = None,
        approved_by: str | None = None,
    ):
        result = await _async_call(
            self.workbench,
            "propose",
            payload,
            pot_id=pot_id,
            ttl_seconds=ttl_seconds,
            approved_by=approved_by,
        )
        self._notify(
            "graph.propose",
            {
                "pot_id": pot_id,
                "plan_id": result.plan_id,
                "status": result.status,
                "ok": result.ok,
            },
        )
        return result

    async def commit_async(
        self,
        plan_id: str,
        *,
        pot_id: str,
        approved_by: str | None = None,
        verify: bool = False,
        recover_stale: bool = True,
        defer_verification: bool = False,
    ):
        result = await _async_call(
            self.workbench,
            "commit",
            plan_id,
            pot_id=pot_id,
            approved_by=approved_by,
            verify=verify,
            recover_stale=recover_stale,
            defer_verification=defer_verification,
        )
        self._notify(
            "graph.commit",
            {
                "pot_id": pot_id,
                "plan_id": plan_id,
                "mutation_id": result.mutation_id,
                "status": result.status,
                "ok": result.ok,
            },
        )
        return result

    async def commit_status_async(self, plan_id: str, *, pot_id: str):
        return await _async_call(
            self.workbench, "commit_status", plan_id, pot_id=pot_id
        )

    async def verify_commit_async(self, plan_id: str, *, pot_id: str):
        return await _async_call(
            self.workbench, "verify_commit", plan_id, pot_id=pot_id
        )

    async def history_async(self, **kwargs):
        return await _async_call(self.workbench, "history", **kwargs)

    async def quality_async(self, **kwargs):
        return await _async_call(self.workbench, "quality", **kwargs)

    async def inbox_add_async(self, **kwargs):
        return await _async_call(self.workbench, "inbox_add", **kwargs)

    async def inbox_list_async(self, **kwargs):
        return await _async_call(self.workbench, "inbox_list", **kwargs)

    async def inbox_show_async(self, **kwargs):
        return await _async_call(self.workbench, "inbox_show", **kwargs)

    async def inbox_claim_async(self, **kwargs):
        return await _async_call(self.workbench, "inbox_claim", **kwargs)

    async def inbox_mark_applied_async(self, **kwargs):
        return await _async_call(self.workbench, "inbox_mark_applied", **kwargs)

    async def inbox_mark_rejected_async(self, **kwargs):
        return await _async_call(self.workbench, "inbox_mark_rejected", **kwargs)

    async def inbox_close_async(self, **kwargs):
        return await _async_call(self.workbench, "inbox_close", **kwargs)


async def _async_call(target: Any, method: str, *args: Any, **kwargs: Any) -> Any:
    token = _BRIDGE_LOOP.set(asyncio.get_running_loop())
    try:
        async_method = getattr(target, f"{method}_async", None)
        if callable(async_method):
            result = async_method(*args, **kwargs)
            return await result if inspect.isawaitable(result) else result
        return await asyncio.to_thread(getattr(target, method), *args, **kwargs)
    finally:
        _BRIDGE_LOOP.reset(token)


async def run_in_worker_thread(
    function: Callable[..., Any], /, *args: Any, **kwargs: Any
) -> Any:
    """Run one sync runtime call in a worker thread, bridged to this loop.

    Use it instead of ``asyncio.to_thread`` for any sync call that reaches a
    runtime's ports: the runtime's own sync operations and the services built
    over it (the graph service, the workbench, an agent door over them). A
    port that only implements ``*_async`` methods, such as a plan or inbox
    store over an async database pool, then runs on the calling event loop
    while the worker thread waits for it. A bare ``asyncio.to_thread`` call
    reaching such a port raises :class:`RuntimeCompositionError`.

    Must be awaited from a running event loop, which must stay free to run
    those port calls while the worker waits.
    """

    with bridged_to_running_loop():
        return await asyncio.to_thread(function, *args, **kwargs)


@contextmanager
def bridged_to_running_loop() -> Iterator[None]:
    """Let worker threads this task starts reach async-only ports on its loop.

    ``asyncio.to_thread`` copies the task's context, so a sync port call in
    such a thread runs its port's ``*_async`` method on this loop.
    """
    token = _BRIDGE_LOOP.set(asyncio.get_running_loop())
    try:
        yield
    finally:
        _BRIDGE_LOOP.reset(token)


def build_graph_runtime(
    backend: GraphBackend,
    plan_store: GraphPlanStorePort,
    inbox_store: GraphInboxStorePort | None = None,
    definition: GraphDefinition = DEFAULT_GRAPH_DEFINITION,
    *,
    policy: GraphMutationPolicy = DEFAULT_MUTATION_POLICY,
    observability: GraphObserver | None = None,
    reconciliation_config: ReconciliationConfig | None = None,
    resource_index: ResourceIndexPort | None = None,
    resource_store: ResourceStorePort | None = None,
    code_index: Any = None,
    commit_mirror: Any = None,
    preview_store: RollbackPreviewStorePort | None = None,
    commit_host: str = "local",
    commit_actor: Callable[[], str] | None = None,
    commit_authorize: Callable[[str, str], Awaitable[object]] | None = None,
) -> GraphRuntime:
    """Validate composition and return the single supported graph runtime.

    This is the supported builder for an embedding host. Every dependency and
    wiring choice is a construction argument, so a host never patches the
    returned runtime or its collaborators. Supplied dependencies are borrowed:
    the runtime never closes them.

    Stable parameters:

    * ``backend``, ``plan_store``, ``inbox_store`` and ``definition`` may be
      passed by position or keyword. Ports may implement each method as a
      sync method, an ``*_async`` coroutine, or both.
    * Everything else is keyword-only: ``policy``, ``observability`` (a
      ``GraphObserver``; observer failures never hide results),
      ``reconciliation_config`` (read once from the environment when omitted),
      ``resource_index`` and ``resource_store`` (the document store behind the
      ``resources`` include family), ``code_index`` (a ``CodeIndexPort``
      behind the ``code`` family), and the commit-history wiring:
      ``commit_mirror`` (the rebuildable commit listing index),
      ``preview_store`` (a ``RollbackPreviewStorePort``), ``commit_host`` and
      ``commit_actor`` (the host label and a callable returning the acting
      principal; a rollback preview can only be applied by the host and actor
      that created it) and ``commit_authorize`` (an async ``(pot_id, access)``
      check that raises to deny, where access is ``"read"``, ``"write"`` or
      ``"admin"``).

    Both belong to the host. When ``commit_authorize`` is omitted, commit
    history and rollback are refused; when ``commit_actor`` is omitted, restore
    receipts and previews record an anonymous ``"unnamed"`` actor, never the
    account that owns the process.

    ``resource_index`` is optional and unvalidated on purpose: a runtime
    composed without a document store (an ingestion pipeline, a test) is a
    legitimate deployment, and the read trunk substitutes a fail-closed profile
    that answers ``match_mode="disabled"`` rather than dropping the family from
    the advertised contract.

    Raises ``RuntimeCompositionError`` when a dependency does not implement
    its documented contract.
    """
    return build_graph_runtime_with_sources(
        backend,
        plan_store,
        inbox_store,
        definition,
        policy=policy,
        observability=observability,
        reconciliation_config=reconciliation_config,
        resource_index=resource_index,
        resource_store=resource_store,
        code_index=code_index,
        commit_mirror=commit_mirror,
        preview_store=preview_store,
        commit_host=commit_host,
        commit_actor=commit_actor,
        commit_authorize=commit_authorize,
    )


def build_graph_runtime_with_sources(
    backend: GraphBackend,
    plan_store: GraphPlanStorePort,
    inbox_store: GraphInboxStorePort | None = None,
    definition: GraphDefinition = DEFAULT_GRAPH_DEFINITION,
    *,
    policy: GraphMutationPolicy = DEFAULT_MUTATION_POLICY,
    observability: GraphObserver | None = None,
    reconciliation_config: ReconciliationConfig | None = None,
    resource_index: ResourceIndexPort | None = None,
    resource_store: ResourceStorePort | None = None,
    code_index: Any = None,
    commit_mirror: Any = None,
    preview_store: RollbackPreviewStorePort | None = None,
    commit_host: str = "local",
    commit_actor: Callable[[], str] | None = None,
    commit_authorize: Callable[[str, str], Awaitable[object]] | None = None,
    source_repository: Callable[[str], str | None] | None = None,
    allowed_repositories: AllowedRepositories | None = None,
    source_id: Callable[[str], int | None] | None = None,
    allowed_source_ids: AllowedSourceIds | None = None,
    hidden_repositories: AllowedRepositories | None = None,
    note_author: Callable[[str], NoteAuthor | None] | None = None,
    viewer: Callable[[str], str | None] | None = None,
    whole_pot: Callable[[str], bool] | None = None,
    reuse: Callable[[str], bool] | None = None,
    opened: Callable[[str], Collection[Any] | None] | None = None,
) -> GraphRuntime:
    """``build_graph_runtime`` for a host that limits reads to sources.

    Not part of the stable API: a host that uses it pins an exact engine
    revision, and these parameters may change between revisions. The stable
    way to hide a source's knowledge is to remove the source from its pot.

    * ``source_repository``: a callable taking a pot id and returning the
      repository (any spelling of its remote) the running request writes from,
      or ``None`` for a write tied to no repository. Every node and claim a
      write touches records it, so what is known from a repository can be
      left out of reads that do not allow it. A payload cannot set it.
      Omitted, nothing is recorded.
    * ``allowed_repositories``: a callable taking a pot id and returning the
      repositories (any spelling of their remotes) the running request may
      read, or ``None``. At most 10,000; an answer that is not a collection
      of names fails the read.
    * ``source_id``: like ``source_repository``, but returning the opaque
      positive integer the host assigned to the source the running request
      writes from (any provider), or ``None``. Every node and claim a write
      touches adds it to its ``prov_sources`` list. Ids must never be reused.
    * ``allowed_source_ids``: like ``allowed_repositories``, but returning the
      source ids the running request may read: at most 10,000 positive
      integers, or the read fails.
    * ``hidden_repositories``: a callable taking a pot id and returning the
      repositories removed from it, or ``None``. What they recorded is hidden
      from every read, whatever the allow lists say; with no allow list, the
      rest is shown.
    * ``note_author``: a callable taking a pot id and returning the
      ``NoteAuthor`` of a write tied to no source: the actor the host
      verified wrote it, and whether the run it came from recorded every
      source it used. Every node and claim such a write touches adds the
      actor to its ``prov_authors`` list, and is marked ``prov_partial``
      unless the run's record is complete. ``None``, or omitted, records the
      write as known outside sources. A payload cannot set either.
    * ``viewer``: a callable taking a pot id and returning the actor reading,
      when notes are their authors' own, or ``None``. A note, and a plan tied
      to no source, is then shown only to a verified author it records; what
      has no verified author (stored before authors were recorded) is shown
      to no one. An entity several people's notes touch is shown to each of
      them with only the values a source or their own note gave it. A note
      that gives it another value than it has from someone else changes it for
      its author alone, until a source gives a new one.
    * ``whole_pot``: a callable taking a pot id and answering whether the
      reader may read every source the pot's imports can have come from.
      Documents record no source, so a read that filters finds no document
      passages unless it answers ``True``.
    * ``reuse``: a callable taking a pot id and answering whether the read
      feeds new work (an agent's turn) rather than its author's archive.
      With notes their authors' own, such a read shows a note only when the
      run that wrote it recorded every source it used.
    * ``opened``: a callable taking a pot id and answering
      ``(source id, repository, predicates)`` for each source the reader may
      not open whose admin opened those predicates to them. A claim with one
      of them shows by its structure alone: subject, predicate and object,
      none of its text, dates or evidence. Writes never see through it.

    A read filters when either allow callback answers something other than
    ``None``; a kind answered ``None`` then allows nothing, and an empty
    collection allows nothing of that kind. A read that filters shows a node
    or claim that records no source (a note, or one stored before sources
    were recorded), or one whose every source id and repository is allowed:
    a source nobody allowed hides it. When ``allowed_source_ids`` answers a
    list, one that records a repository but no source id (an untagged
    import) is hidden too. Claims and entities left out
    are missing from what the claim, semantic and inspection ports return,
    from plan and commit history, and from restore previews; writes still see
    them. Omitted, or both answering ``None``, reads return everything.
    Backends that support it apply this inside their queries; for the others
    it is applied after reading.
    """

    if not isinstance(definition, GraphDefinition):
        raise RuntimeCompositionError("definition must be a GraphDefinition")
    reconciliation = (
        reconciliation_config_from_env()
        if reconciliation_config is None
        else reconciliation_config
    )
    if not isinstance(reconciliation, ReconciliationConfig):
        raise RuntimeCompositionError(
            "reconciliation_config must be a ReconciliationConfig"
        )
    _require_methods(backend, "backend", ("bind_definition",))
    try:
        backend = backend.bind_definition(definition)
    except Exception as exc:
        raise RuntimeCompositionError(
            f"backend failed to bind graph definition: {exc}"
        ) from exc
    if backend is None:
        raise RuntimeCompositionError(
            "backend.bind_definition must return a definition-bound backend"
        )
    _require_methods(
        backend,
        "backend",
        (
            "bind_definition",
            "capabilities",
            "mutation",
            "claim_query",
            "semantic",
            "inspection",
            "analytics",
            "snapshot",
        ),
    )
    _require_sync_or_async_methods(
        backend.mutation,
        "backend.mutation",
        ("apply", "invalidate", "reset_pot", "readiness"),
    )
    _require_sync_or_async_methods(
        backend.claim_query,
        "backend.claim_query",
        ("find_claims", "entity_labels", "entity_properties"),
    )
    _require_sync_or_async_methods(
        plan_store,
        "plan_store",
        ("save", "get", "compare_and_set", "list"),
    )
    if inbox_store is not None:
        _require_sync_or_async_methods(
            inbox_store,
            "inbox_store",
            # ``compare_and_set`` backs the claim lease: without it two workers
            # can hold the same inbox item, so a store that cannot swap
            # atomically is rejected at build rather than at claim time.
            ("save", "get", "compare_and_set", "list"),
        )
    observer = observability or NoOpGraphObserver()
    _require_methods(observer, "observability", ("observe",))
    for name, value in (
        ("commit_actor", commit_actor),
        ("commit_authorize", commit_authorize),
        ("source_repository", source_repository),
        ("allowed_repositories", allowed_repositories),
        ("source_id", source_id),
        ("allowed_source_ids", allowed_source_ids),
        ("hidden_repositories", hidden_repositories),
        ("note_author", note_author),
        ("viewer", viewer),
        ("whole_pot", whole_pot),
        ("reuse", reuse),
    ):
        if value is not None and not callable(value):
            raise RuntimeCompositionError(f"{name} must be callable")

    try:
        composition = importlib.import_module("potpie_context_engine.composition")
    except ImportError as exc:
        raise RuntimeCompositionError(
            "potpie-context-engine is required to build the default graph "
            "implementation"
        ) from exc
    if resource_store is not None and hasattr(backend, "resource_exists"):
        from potpie_context_engine.core.ports.resource_store import ResourceStoreError

        def resource_exists(pot_id: str, ref: str) -> bool:
            try:
                return (
                    len(resource_store.get_many(pot_id=pot_id, resource_ids=(ref,)))
                    == 1
                )
            except ResourceStoreError:
                return False

        backend.resource_exists = resource_exists
        # The reference mutation adapter holds its own injected callback.
        if hasattr(backend.mutation, "resource_exists"):
            backend.mutation.resource_exists = resource_exists
    allowed_sources = allowed_lookup(
        allowed_repositories,
        allowed_source_ids,
        hidden_repositories,
        viewer,
        whole_pot,
        reuse,
        opened,
    )
    if resource_index is not None and allowed_sources is not None:
        resource_index = _ResourceIndexBridge(resource_index, allowed_sources)
    runtime_backend = _BackendBridge(backend, allowed_sources)
    runtime_plan_store = _PlanStoreBridge(plan_store)
    runtime_inbox_store = (
        _InboxStoreBridge(inbox_store) if inbox_store is not None else None
    )
    workbench = GraphWorkbenchService(
        backend=runtime_backend,
        plan_store=runtime_plan_store,
        inbox_store=runtime_inbox_store,
        definition=definition,
        policy=policy,
        reconciliation_config=reconciliation,
        source_repository=source_repository,
        source_id=source_id,
        allowed_sources=allowed_sources,
        note_author=note_author,
    )
    graph = composition.build_graph_service(
        backend=runtime_backend,
        record_workbench=workbench,
        definition=definition,
        policy=policy,
        reconciliation_config=reconciliation,
        resource_index=resource_index,
        code_index=code_index,
        **({"resource_store": resource_store} if resource_store is not None else {}),
    )
    # Fail closed: a runtime composed without an explicit authorization serves
    # no commit history and applies no rollback, and an unnamed actor is
    # recorded as such rather than as whoever owns the process.
    commits = GraphCommitService(
        journal=runtime_backend.journal,
        mirror=commit_mirror,
        previews=preview_store,
        host=commit_host,
        actor=commit_actor or (lambda: UNNAMED_COMMIT_ACTOR),
        authorize=commit_authorize or deny_commit_access,
        # Unfiltered: redaction judges elements by what is stored.
        claim_query=_ClaimQueryPortBridge(backend.claim_query),
        allowed_sources=allowed_sources,
        plan_store=runtime_plan_store,
        plan_ttl=timedelta(seconds=workbench.default_plan_ttl_seconds),
    )
    workbench.commit_service = commits
    return GraphRuntime(
        backend=runtime_backend,
        plan_store=runtime_plan_store,
        inbox_store=runtime_inbox_store,
        definition=definition,
        policy=policy,
        reconciliation_config=reconciliation,
        observability=observer,
        graph=graph,
        workbench=workbench,
        commit_mirror=commit_mirror,
        commit_service=commits,
    )


def _require_methods(target: Any, name: str, methods: tuple[str, ...]) -> None:
    missing: list[str] = []
    for method in methods:
        try:
            value = getattr(target, method)
        except Exception:
            missing.append(method)
            continue
        if method in {
            "mutation",
            "claim_query",
            "semantic",
            "inspection",
            "analytics",
            "snapshot",
        }:
            if value is None:
                missing.append(method)
        elif not callable(value):
            missing.append(method)
    if missing:
        raise RuntimeCompositionError(
            f"{name} is missing required contract member(s): "
            + ", ".join(sorted(missing))
        )


def _require_sync_or_async_methods(
    target: Any, name: str, methods: tuple[str, ...]
) -> None:
    missing = [
        method
        for method in methods
        if not callable(getattr(target, method, None))
        and not callable(getattr(target, f"{method}_async", None))
    ]
    if missing:
        raise RuntimeCompositionError(
            f"{name} is missing required sync/async contract member(s): "
            + ", ".join(sorted(missing))
        )


__all__ = [
    "GraphObserver",
    "GraphRuntime",
    "NoOpGraphObserver",
    "RuntimeCompositionError",
    "build_graph_runtime",
    "run_in_worker_thread",
]
