"""FalkorDB :class:`GraphInspectionPort` — structural traversal projection.

Backs ``potpie graph inspect`` and the local graph explorer UI. A rebuildable
view over the canonical ``(:Entity {group_id})-[:RELATES_TO {name}]->(:Entity)``
claim edges — *not* the agent read path (that is the readers over
:class:`ClaimQueryPort`). Reuses the writer's graph handle + result-row
normalization so it runs unchanged on both Lite (``redislite``) and server
FalkorDB.

Traversal is done as a bounded breadth-first expansion in Python rather than a
variable-length Cypher pattern: FalkorDB requires literal hop bounds, and its
``shortestPath`` cannot filter the path it searches. Each hop asks only for the
claims of the frontier's entities, through the ``Entity.entity_key`` index, so
a hop costs what the frontier touches and not the size of the pot.

A graph that holds one pot needs no pot filter. An inspection handed one graph
for several pots also scopes every query by ``group_id``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import replace
from itertools import islice
from typing import Any

from potpie_context_engine.core.claim_codec import claim_properties
from potpie_context_engine.core.ports.claim_query import (
    AllowedSources,
    ClaimQueryFilter,
    ClaimQueryPort,
    ClaimRow,
)
from potpie_context_engine.core.ports.graph.inspection import (
    MAX_INSPECTION_DEPTH as _MAX_DEPTH,
    MAX_INSPECTION_EDGES as _MAX_EDGES,
    MAX_INSPECTION_NODES as _MAX_NODES,
    GraphEdge,
    GraphNode,
    GraphSlice,
)

from potpie_context_engine.adapters.outbound.graph.canonical_claim_query import (
    allowed_params,
    claim_is_applicable,
    row_from_record,
    visible_cypher,
    visible_only,
)
from potpie_context_engine.adapters.outbound.graph.claim_text_tokens import (
    TEXT_TOKENS,
)
from potpie_context_engine.adapters.outbound.graph.falkordb_claim_cypher import (
    one_pot_per_graph,
)
from potpie_context_engine.adapters.outbound.graph.falkordb_pots import (
    FalkorDBGraphProvider,
    read_query,
)
from potpie_context_engine.adapters.outbound.graph.falkordb_writer import (
    _records_from_result,
)
from potpie_context_engine.domain.ports.embedder import EmbedderPort
from potpie_context_engine.domain.ports.settings import ContextEngineSettingsPort

# Fewest rows one paged edge read asks for, and most claims whose ends one
# node load covers.
_MIN_PAGE = 500
_HYDRATE_BATCH = 500

# Steps a path search may read per hop before it reports itself incomplete.
_MAX_PATH_STEPS = 50_000
# Subjects whose claims a whole-pot slice reads before it sorts every claim.
# A large pot fills the page from its first subjects; 6,000 is half as many
# again as the edges of a page, for subjects that have no claim to show.
_PAGE_SUBJECTS = 6000

_LIVE = (
    "coalesce(r.retired,false)=false AND coalesce(a.retired,false)=false "
    "AND coalesce(b.retired,false)=false"
)
_EDGE_PROPS = f"r{{.*, fact_embedding: NULL, {TEXT_TOKENS}: NULL}} AS props"


def _visible(elements: tuple[str, ...]) -> str:
    # Source visibility goes in the WHERE before the page is cut: added after
    # the LIMIT, as ``visible_only`` would, it is not valid Cypher, and a page
    # cut first would come back short.
    return "".join(f" AND {visible_cypher(e)}" for e in elements)


def _ends_shown(visible: tuple[str, ...]) -> str:
    """Whether the reader may see each end, returned with a filtered edge.

    A claim shows when its own sources are allowed. An end known also to a
    source the reader may not read is left out of the nodes, so the claim
    names it by its key alone.
    """
    if not visible:
        return ""
    return f", {visible_cypher('a')} AS source_shown, {visible_cypher('b')} AS target_shown"


def _hidden_ends(rec: Mapping[str, Any]) -> set[str]:
    """The live ends of an edge that ``_ends_shown`` found hidden."""
    return {
        rec[end] for end in ("source", "target") if rec.get(f"{end}_shown") is False
    }


def _nodes_cypher(per_pot: bool, *, visible: tuple[str, ...] = ()) -> str:
    scope = "" if per_pot else " {group_id: $gid}"
    # Order and cut on the key alone, then read the properties of the page.
    return (
        f"MATCH (e:Entity{scope}) WHERE coalesce(e.retired,false)=false"
        f"{_visible(visible)} "
        "WITH e ORDER BY CASE WHEN e.entity_key STARTS WITH 'docsection:' "
        "THEN 1 ELSE 0 END, e.entity_key LIMIT $limit "
        "RETURN e.entity_key AS key, labels(e) AS labels, properties(e) AS props"
    )


_EDGE_ORDER = (
    "a.entity_key, b.entity_key, r.name, r.claim_key,"
    " coalesce(r.record_id, r.uuid), id(r)"
)


def _edges_cypher(
    per_pot: bool,
    *,
    predicates: bool,
    include_invalid: bool,
    visible: tuple[str, ...] = (),
) -> str:
    if per_pot:
        match = "MATCH (a:Entity)-[r:RELATES_TO]->(b:Entity) WITH a, r, b"
        scope = ""
    else:
        # Anonymous endpoints keep FalkorDB on one edge-index scan.
        match = (
            "MATCH ()-[r:RELATES_TO]->() WHERE r.group_id = $gid "
            "WITH r, startNode(r) AS a, endNode(r) AS b"
        )
        scope = (
            " AND 'Entity' IN labels(a) AND 'Entity' IN labels(b)"
            " AND a.group_id = $gid AND b.group_id = $gid"
        )
    return (
        f"{match} WHERE {_LIVE}{scope}"
        + ("" if include_invalid else " AND r.invalid_at IS NULL")
        + (" AND r.name IN $preds" if predicates else "")
        + _visible(visible)
        # The page is ordered and cut before any property map is built. The
        # claim's id settles claims that tie on every other key, here and in
        # ``_first_edges_cypher``, so pages read with SKIP neither repeat nor
        # leave out a claim.
        + "\nWITH a, r, b ORDER BY CASE WHEN a.entity_key STARTS WITH 'docsection:'"
        " OR b.entity_key STARTS WITH 'docsection:' THEN 1 ELSE 0 END,"
        f" {_EDGE_ORDER} SKIP $skip LIMIT $limit"
        "\nRETURN a.entity_key AS source, b.entity_key AS target,"
        f" r.name AS predicate, {_EDGE_PROPS}{_ends_shown(visible)}"
    )


def _first_edges_cypher(
    *, predicates: bool, include_invalid: bool, visible: tuple[str, ...] = ()
) -> str:
    """The first page of ``_edges_cypher``, read from the pot's first subjects.

    That order puts claims with no ``docsection:`` endpoint first, by subject
    key. So the claims of the ``$subjects`` smallest such keys, in the same
    order, are the head of it: every other claim sorts after them. The query
    returns them only when they fill the page and the last one is
    ``settled``: its subject is not the last one read, whose key a second
    entity cut off by the limit may share, unless every subject was read.
    Otherwise it returns nothing, and the caller sorts every claim.

    For a pot's own graph only: the subjects are not scoped by pot.
    """
    return (
        # ``coalesce``: an entity without a key sorts with these, and last.
        "MATCH (s:Entity) WHERE"
        " coalesce(s.entity_key STARTS WITH 'docsection:', false) = false"
        " AND coalesce(s.retired,false)=false"
        "\nWITH s ORDER BY s.entity_key LIMIT $subjects"
        "\nWITH collect(s) AS first UNWIND first AS a"
        "\nMATCH (a)-[r:RELATES_TO]->(b:Entity)"
        f" WHERE {_LIVE}"
        " AND coalesce(b.entity_key STARTS WITH 'docsection:', false) = false"
        + ("" if include_invalid else " AND r.invalid_at IS NULL")
        + (" AND r.name IN $preds" if predicates else "")
        + _visible(visible)
        + "\nWITH a, r, b, (size(first) < $subjects"
        " OR a.entity_key <> last(first).entity_key) AS settled"
        f" ORDER BY {_EDGE_ORDER} LIMIT $limit"
        # No property map is built for a page that is not used.
        "\nWITH collect([a, r, b, settled]) AS page"
        " WHERE size(page) = $limit AND last(page)[3]"
        "\nUNWIND page AS claim WITH claim[0] AS a, claim[1] AS r, claim[2] AS b"
        "\nRETURN a.entity_key AS source, b.entity_key AS target,"
        f" r.name AS predicate, {_EDGE_PROPS}{_ends_shown(visible)}"
    )


def _incident_cypher(
    per_pot: bool,
    axis: str,
    *,
    predicates: bool = False,
    paged: bool = False,
    visible: tuple[str, ...] = (),
) -> str:
    """Live, current claims leaving (``out``) or entering (``in``) ``$frontier``.

    A paged read returns each claim's properties a page at a time (``$skip``,
    ``$limit``) in a stable order, with source visibility in its ``WHERE``.
    Otherwise it returns endpoints, predicate, id and validity times, up to
    ``$limit``.
    """
    anchor, other = ("a", "b") if axis == "out" else ("b", "a")
    scope = "" if per_pot else f"{anchor}.group_id = $gid AND "
    match = (
        "MATCH (a:Entity)-[r:RELATES_TO]->(b:Entity) "
        f"WHERE {scope}{anchor}.entity_key IN $frontier WITH a, r, b "
        f"WHERE {_LIVE} AND r.invalid_at IS NULL"
        + ("" if per_pot else f" AND {other}.group_id = $gid")
        + (" AND toUpper(r.name) IN $preds" if predicates else "")
    )
    if not paged:
        return (
            match + "\nRETURN a.entity_key AS source, b.entity_key AS target,"
            " r.name AS predicate, id(r) AS id,"
            " r{.valid_from, .valid_at, .valid_until,"
            " .invalid_at} AS props LIMIT $limit"
        )
    return (
        match
        + _visible(visible)
        + "\nWITH a, r, b ORDER BY a.entity_key, b.entity_key, r.name, r.claim_key,"
        " coalesce(r.record_id, r.uuid) SKIP $skip LIMIT $limit"
        "\nRETURN a.entity_key AS source, b.entity_key AS target,"
        f" r.name AS predicate, {_EDGE_PROPS}{_ends_shown(visible)}"
    )


def _claims_cypher(per_pot: bool) -> str:
    """The claims ``$ids`` among those leaving ``$keys``, with their properties."""
    scope = "" if per_pot else "a.group_id = $gid AND "
    return (
        "MATCH (a:Entity)-[r:RELATES_TO]->(b:Entity) "
        f"WHERE {scope}a.entity_key IN $keys AND id(r) IN $ids AND {_LIVE}"
        " AND r.invalid_at IS NULL"
        f"\nRETURN id(r) AS id, {_EDGE_PROPS}"
    )


def _hydrate_cypher(per_pot: bool) -> str:
    scope = "" if per_pot else " {group_id: $gid}"
    return (
        f"MATCH (e:Entity{scope}) "
        "WHERE e.entity_key IN $keys"
        " AND ($include_retired OR coalesce(e.retired,false)=false)\n"
        "RETURN e.entity_key AS key, labels(e) AS labels, properties(e) AS props"
    )


def _edge_key(rec: Mapping[str, Any], props: Mapping[str, Any]) -> tuple[str, ...]:
    """One edge per claim: distinct claims on the same endpoints stay apart."""
    identity = str(
        props.get("record_id") or props.get("uuid") or props.get("claim_key") or ""
    )
    return (rec["source"], rec["predicate"], rec["target"], identity)


def _is_embedding(key: str, value: Any) -> bool:
    """Heuristic: drop large float vectors / embedding props from explorer payloads."""
    if "embedding" in key.lower() or "vector" in key.lower():
        return True
    if key.startswith("prov_"):
        # Who may see an element is judged by these, however many there are.
        return False
    if (
        isinstance(value, (list, tuple))
        and len(value) > 32
        and all(isinstance(x, (int, float)) for x in value)
    ):
        return True
    return False


def _clean_props(props: Any, *, claim: bool = False) -> dict[str, Any]:
    """``props`` without what the engine stores for itself: a claim's
    exact-text tokens are left out, an entity's property of that name is not."""
    if not isinstance(props, Mapping):
        return {}
    hidden = ("group_id", TEXT_TOKENS) if claim else ("group_id",)
    return {
        k: v
        for k, v in props.items()
        if k not in hidden and not _is_embedding(str(k), v)
    }


class FalkorDBInspection:
    """:class:`GraphInspectionPort` over canonical ``:RELATES_TO`` edges in FalkorDB.

    Given ``allowed`` sources, every query leaves out the nodes and edges they
    do not show. An edge with a hidden endpoint names it by its key alone.
    """

    hides_in_query = True

    def __init__(
        self,
        settings: ContextEngineSettingsPort,
        *,
        graph: Any | None = None,
        graph_provider: Callable[[str], Any] | None = None,
        embedder: EmbedderPort | None = None,
        claim_query: ClaimQueryPort | None = None,
    ) -> None:
        self._settings = settings
        self._graph = graph  # one graph for every pot, injectable for unit tests
        self._graph_provider = graph_provider  # pot graphs shared by the container
        # Accepted for construction parity with the other FalkorDB capability
        # adapters (the backend hands the same embedder to all of them).
        # Structural inspection reads embeddings already written by the writer,
        # so it never embeds at read time — kept for that uniform wiring.
        self._embedder = embedder
        self._claim_query = claim_query
        self._per_pot = one_pot_per_graph(graph, graph_provider)

    def _get_graph(self, pot_id: str) -> Any:
        if self._graph is not None:
            return self._graph
        if self._graph_provider is None:
            self._graph_provider = FalkorDBGraphProvider(self._settings)
        return self._graph_provider(pot_id)

    def _query(
        self,
        cypher: str,
        params: Mapping[str, Any],
        allowed: AllowedSources | None = None,
        *elements: str,
    ) -> list[dict[str, Any]]:
        params = dict(params)
        if allowed is not None:
            params.update(allowed_params(allowed))
            cypher = visible_only(cypher, *elements)
        # Every read binds its pot as ``gid``, which names the graph to query.
        graph = self._get_graph(params["gid"])
        return _records_from_result(read_query(graph, cypher, params))

    def _hydrate_nodes(
        self,
        pot_id: str,
        keys: list[str],
        allowed: AllowedSources | None = None,
        *,
        include_retired: bool = False,
        server_limit: int | None = None,
    ) -> tuple[GraphNode, ...]:
        """The entities among ``keys`` that load.

        With the server's row limit given, keys are read in chunks of at most
        that many, so no read is cut short and a key missing from the result
        is absent.
        """
        chunk = server_limit or len(keys) or 1
        recs = [
            rec
            for start in range(0, len(keys), chunk)
            for rec in self._query(
                _hydrate_cypher(self._per_pot),
                {
                    "gid": pot_id,
                    "keys": keys[start : start + chunk],
                    "include_retired": include_retired,
                },
                allowed,
                "e",
            )
        ]
        return tuple(
            GraphNode(
                key=rec["key"],
                labels=tuple(lbl for lbl in (rec.get("labels") or [])),
                properties=_clean_props(rec.get("props")),
            )
            for rec in recs
        )

    def neighborhood(
        self,
        *,
        pot_id: str,
        entity_key: str,
        depth: int = 1,
        direction: str = "both",
        predicates: tuple[str, ...] = (),
        limit: int | None = None,
        allowed: AllowedSources | None = None,
    ) -> GraphSlice:
        requested_depth = int(depth)
        depth = max(1, min(requested_depth, _MAX_DEPTH))
        max_edges = (
            min(max(0, int(limit)), _MAX_EDGES) if limit is not None else _MAX_EDGES
        )
        preds = sorted({p.upper() for p in predicates if p})
        axes = tuple(axis for axis in ("out", "in") if direction in (axis, "both"))
        visible = ("r",) if allowed is not None else ()
        hidden: set[str] = set()
        visited: set[str] = {entity_key}
        frontier: set[str] = {entity_key}
        edges: dict[tuple[str, ...], GraphEdge] = {}
        truncated = False
        server_limit, limit_known = self._server_limit(pot_id)

        def hop(frontier: set[str]) -> Iterator[tuple[dict[str, Any], dict[str, Any]]]:
            for axis in axes:
                params: dict[str, Any] = {"gid": pot_id, "frontier": sorted(frontier)}
                if preds:
                    params["preds"] = preds
                yield from self._current_edges(
                    _incident_cypher(
                        self._per_pot,
                        axis,
                        predicates=bool(preds),
                        paged=True,
                        visible=visible,
                    ),
                    params,
                    allowed,
                    page=max_edges + 1,
                    server_limit=server_limit,
                    limit_known=limit_known,
                )

        for _ in range(depth):
            if not frontier:
                break
            new: set[str] = set()
            for rec, props in hop(frontier):
                key = _edge_key(rec, props)
                if key in edges:
                    continue
                src, tgt = rec["source"], rec["target"]
                # Keep an edge only with both its ends, so none dangles.
                unseen = {src, tgt} - visited
                if len(edges) >= max_edges or len(visited) + len(unseen) > _MAX_NODES:
                    truncated = True
                    break
                edges[key] = GraphEdge(
                    predicate=rec["predicate"],
                    from_key=src,
                    to_key=tgt,
                    properties=props,
                )
                visited |= unseen
                new |= unseen
                hidden |= _hidden_ends(rec)
            frontier = new
            if truncated:
                break
        if not truncated and requested_depth > depth and frontier:
            # The depth cap stopped the walk; it left something out only if
            # one more hop would add an edge.
            truncated = any(
                _edge_key(rec, props) not in edges for rec, props in hop(frontier)
            )
        nodes = self._hydrate_nodes(
            pot_id, sorted(visited), allowed, server_limit=server_limit
        )
        # The graph can change between the edge reads and this node load, so
        # keep only edges whose ends both loaded, or are hidden.
        loaded = {node.key for node in nodes} | hidden
        return GraphSlice(
            pot_id=pot_id,
            nodes=nodes,
            edges=tuple(
                edge
                for edge in edges.values()
                if edge.from_key in loaded and edge.to_key in loaded
            ),
            truncated=truncated,
        )

    def _current_edges(
        self,
        cypher: str,
        params: Mapping[str, Any],
        allowed: AllowedSources | None,
        *,
        page: int,
        server_limit: int | None,
        limit_known: bool,
        include_invalid: bool = False,
        first: str | None = None,
    ) -> Iterator[tuple[dict[str, Any], dict[str, Any]]]:
        """Edge records with their cleaned properties, read page by page.

        Validity compares parsed instants after the query, so a page can hold
        fewer current edges than it read; the next page fills the gap. The
        query carries its own visibility check, before its page is cut.
        ``first``, when given, is tried for the first page with
        ``$subjects`` and answers it when it returns rows.
        """
        # Rows rejected after the query still cost a round trip each page,
        # so a small limit never means tiny pages.
        page = max(page, _MIN_PAGE)
        skip = 0
        while True:
            recs = []
            if first is not None and skip == 0:
                recs = self._query(
                    first,
                    {**params, "limit": page, "subjects": _PAGE_SUBJECTS},
                    allowed,
                )
            if not recs:
                recs = self._query(
                    cypher, {**params, "skip": skip, "limit": page}, allowed
                )
            for rec in recs:
                props = _clean_props(rec.get("props"), claim=True)
                if include_invalid or claim_is_applicable(
                    row_from_record({"props": props})
                ):
                    yield rec, props
            # The server may cut a page below ``page`` (RESULTSET_SIZE). With
            # that limit known, a page shorter than both is the last one;
            # without it, only an empty page is.
            full = page if server_limit is None else min(page, server_limit)
            if not recs or (limit_known and len(recs) < full):
                return
            skip += len(recs)

    def _server_limit(self, pot_id: str) -> tuple[int | None, bool]:
        """FalkorDB's RESULTSET_SIZE (None for none) and whether it was read."""
        from potpie_context_engine.core.mutation_execution import (
            MutationPersistenceError,
        )

        from .falkordb_journal import result_limit

        try:
            return result_limit(self._get_graph(pot_id)), True
        except MutationPersistenceError:
            return None, False

    def slice(
        self,
        *,
        pot_id: str,
        filter_: ClaimQueryFilter,
        allowed: AllowedSources | None = None,
    ) -> GraphSlice:
        if self._claim_query is not None and self._requires_filtered_slice(filter_):
            return self._filtered_slice(
                pot_id=pot_id, filter_=replace(filter_, allowed=allowed)
            )
        preds = list(filter_.predicate_in) or None
        visible = allowed is not None
        max_edges = (
            min(filter_.limit, _MAX_EDGES)
            if filter_.limit is not None and filter_.limit >= 0
            else _MAX_EDGES
        )
        node_recs = self._query(
            _nodes_cypher(self._per_pot, visible=("e",) if visible else ()),
            {"gid": pot_id, "limit": _MAX_NODES + 1},
            allowed,
        )
        # An edge counts toward the limit only with both its ends among the
        # nodes returned, or hidden, so none dangles past the node cap.
        kept_nodes = {rec["key"] for rec in node_recs[:_MAX_NODES]}
        edge_params: dict[str, Any] = {"gid": pot_id}
        server_limit, limit_known = self._server_limit(pot_id)
        if preds:
            edge_params["preds"] = preds
        shape: dict[str, Any] = {
            "predicates": bool(preds),
            "include_invalid": bool(filter_.include_invalidated),
            "visible": ("r",) if visible else (),
        }
        # A pot whose entities fit the node page is cheap to sort whole. A
        # larger one starts from its first subjects, and one whose first
        # subjects cannot fill the page, because few of its entities have
        # claims to show, is read twice.
        first = (
            _first_edges_cypher(**shape)
            if self._per_pot and _PAGE_SUBJECTS and len(node_recs) > _MAX_NODES
            else None
        )
        edge_recs = list(
            islice(
                (
                    (rec, props)
                    for rec, props in self._current_edges(
                        _edges_cypher(self._per_pot, **shape),
                        edge_params,
                        allowed,
                        page=max_edges + 1,
                        server_limit=server_limit,
                        limit_known=limit_known,
                        include_invalid=bool(filter_.include_invalidated),
                        first=first,
                    )
                    if {rec["source"], rec["target"]} <= kept_nodes | _hidden_ends(rec)
                ),
                max_edges + 1,
            )
        )
        nodes = tuple(
            GraphNode(
                key=rec["key"],
                labels=tuple(lbl for lbl in (rec.get("labels") or [])),
                properties=_clean_props(rec.get("props")),
            )
            for rec in node_recs
        )
        edges = tuple(
            GraphEdge(
                predicate=rec["predicate"],
                from_key=rec["source"],
                to_key=rec["target"],
                properties=props,
            )
            for rec, props in edge_recs
        )
        return GraphSlice(
            pot_id=pot_id,
            nodes=nodes[:_MAX_NODES],
            edges=edges[:max_edges],
            truncated=len(node_recs) > _MAX_NODES or len(edge_recs) > max_edges,
        )

    def _filtered_slice(self, *, pot_id: str, filter_: ClaimQueryFilter) -> GraphSlice:
        assert self._claim_query is not None
        # The explorer's own bound holds when the caller sets none.
        requested_limit = (
            min(filter_.limit, _MAX_EDGES)
            if filter_.limit is not None and filter_.limit >= 0
            else _MAX_EDGES
        )
        # Claims with a retired end are dropped after the query.
        # When too many are dropped, read the rest once rather than in
        # growing rounds: the store may scan every claim on each call.
        probe = requested_limit + 1
        found = self._claim_query.find_claims(replace(filter_, limit=probe))
        # An end hidden from the reader is kept as None: named, not shown.
        hydrated: dict[str, GraphNode | None] = {}
        tried: set[str] = set()
        server_limit, limit_known = self._server_limit(pot_id)

        def shown(claims: list[ClaimRow]) -> list[ClaimRow]:
            return self._shown_claims(
                pot_id,
                filter_,
                claims,
                hydrated,
                tried,
                want=probe,
                server_limit=server_limit,
                limit_known=limit_known,
            )

        rows = shown(found)
        if len(rows) < probe and len(found) >= probe:
            found = self._claim_query.find_claims(replace(filter_, limit=None))
            rows = shown(found)
        # Without the server's row limit, an end that did not load may only
        # have been cut from a short read, so the slice may be incomplete.
        truncated = len(rows) > requested_limit or (
            not limit_known
            and any(
                row.subject_key not in hydrated or row.object_key not in hydrated
                for row in found
            )
        )
        rows = rows[:requested_limit]
        # Keep each claim with both its ends, within the node cap.
        node_keys: set[str] = set()
        kept = []
        for row in rows:
            ends = {row.subject_key, row.object_key}
            if len(node_keys | ends) > _MAX_NODES:
                truncated = True
                break
            node_keys |= ends
            kept.append(row)
        rows = kept
        return GraphSlice(
            pot_id=pot_id,
            nodes=tuple(
                node for key in sorted(node_keys) if (node := hydrated[key]) is not None
            ),
            edges=tuple(
                GraphEdge(
                    predicate=row.predicate,
                    from_key=row.subject_key,
                    to_key=row.object_key,
                    # The row keeps canonical fields out of ``properties``,
                    # and the retired flag out of both.
                    properties={
                        key: value
                        for key, value in _clean_props(
                            claim_properties(row), claim=True
                        ).items()
                        if value is not None
                    }
                    | ({"retired": True} if row.retired else {}),
                )
                for row in rows
            ),
            truncated=truncated,
        )

    def _shown_claims(
        self,
        pot_id: str,
        filter_: ClaimQueryFilter,
        claims: list[ClaimRow],
        hydrated: dict[str, GraphNode | None],
        tried: set[str],
        *,
        want: int,
        server_limit: int | None,
        limit_known: bool,
    ) -> list[ClaimRow]:
        """The first ``want`` claims whose ends both load, loading in batches.

        ``hydrated`` collects the loaded nodes, None for one hidden from the
        reader, and ``tried`` the keys known not to load, so a later call asks
        for neither again.
        """
        shown: list[ClaimRow] = []
        for start in range(0, len(claims), _HYDRATE_BATCH):
            batch = claims[start : start + _HYDRATE_BATCH]
            keys = {k for row in batch for k in (row.subject_key, row.object_key)}
            for node in self._hydrate_nodes(
                pot_id,
                sorted(keys - tried),
                filter_.allowed,
                include_retired=filter_.include_retired,
                server_limit=server_limit,
            ):
                hydrated[node.key] = node
            missing = keys - tried - hydrated.keys()
            if filter_.allowed is not None and missing:
                for node in self._hydrate_nodes(
                    pot_id,
                    sorted(missing),
                    include_retired=filter_.include_retired,
                    server_limit=server_limit,
                ):
                    hydrated[node.key] = None
            # Without the server's row limit a short read may have been cut,
            # so a key that did not load is known absent only with it.
            tried |= keys if limit_known else keys & hydrated.keys()
            shown.extend(
                row
                for row in batch
                if row.subject_key in hydrated and row.object_key in hydrated
            )
            if len(shown) >= want:
                return shown[:want]
        return shown

    @staticmethod
    def _requires_filtered_slice(filter_: ClaimQueryFilter) -> bool:
        """Whether the filter asks for more than a cap on the current graph.

        The full-graph path also returns entities without claims, so a bare
        ``limit`` stays on it.
        """
        return replace(filter_, allowed=None, limit=None) != ClaimQueryFilter(
            pot_id=filter_.pot_id
        )

    def labels(
        self,
        *,
        pot_id: str,
        entity_keys: Iterable[str],
        allowed: AllowedSources | None = None,
    ) -> Mapping[str, tuple[str, ...]]:
        keys = list(entity_keys)
        if not keys:
            return {}
        recs = self._query(
            _hydrate_cypher(self._per_pot),
            {"gid": pot_id, "keys": keys, "include_retired": False},
            allowed,
            "e",
        )
        return {
            rec["key"]: tuple(lbl for lbl in (rec.get("labels") or [])) for rec in recs
        }

    def path(
        self,
        *,
        pot_id: str,
        from_key: str,
        to_key: str,
        max_depth: int = 4,
        allowed: AllowedSources | None = None,
    ) -> GraphSlice:
        max_depth = max(1, min(int(max_depth), _MAX_DEPTH))
        empty = GraphSlice(pot_id=pot_id, nodes=(), edges=())
        if from_key == to_key:
            return empty
        # Breadth-first from both ends over live, current, visible claims; the
        # smaller frontier grows first. ``parents`` maps each reached entity to
        # the claim that reached it, oriented as stored.
        parents: dict[str, dict[str, tuple[str, str, str, int] | None]] = {
            "from": {from_key: None},
            "to": {to_key: None},
        }
        depths: dict[str, dict[str, int]] = {"from": {from_key: 0}, "to": {to_key: 0}}
        frontiers: dict[str, set[str]] = {"from": {from_key}, "to": {to_key}}
        truncated = False
        meeting: str | None = None
        # A hop reads at most this many claims. It stays under the server's
        # RESULTSET_SIZE, so a hop the server would cut short is reported as
        # truncated instead of as no path.
        from potpie_context_engine.core.mutation_execution import (
            MutationPersistenceError,
        )

        from .falkordb_journal import result_limit

        try:
            server_limit = result_limit(self._get_graph(pot_id))
            limit_known = True
        except MutationPersistenceError:
            # Without the limit a short hop cannot be told from a whole one,
            # so "no path" is reported as possibly incomplete.
            server_limit, limit_known = None, False
        # At a limit of 1 no hop is read whole: any row marks it truncated.
        max_steps = (
            _MAX_PATH_STEPS
            if server_limit is None
            else min(_MAX_PATH_STEPS, server_limit - 1)
        )
        for _ in range(max_depth):
            side = min(
                (name for name in ("from", "to") if frontiers[name]),
                key=lambda name: len(frontiers[name]),
                default=None,
            )
            if side is None:
                break
            other = "to" if side == "from" else "from"
            reached: set[str] = set()
            for axis in ("out", "in"):
                recs = self._query(
                    _incident_cypher(self._per_pot, axis),
                    {
                        "gid": pot_id,
                        "frontier": list(frontiers[side]),
                        "limit": max_steps + 1,
                    },
                    allowed,
                    "r",
                    "a",
                    "b",
                )
                truncated = truncated or len(recs) > max_steps
                for rec in recs:
                    # Expired and not-yet-valid claims are not structure.
                    if not claim_is_applicable(row_from_record(rec)):
                        continue
                    src, tgt, pred = rec["source"], rec["target"], rec["predicate"]
                    near, far = (src, tgt) if axis == "out" else (tgt, src)
                    if far in parents[side]:
                        continue
                    parents[side][far] = (src, pred, tgt, rec["id"])
                    depths[side][far] = depths[side][near] + 1
                    reached.add(far)
            met = reached & parents[other].keys()
            if met:
                # Every entity of this hop is equally far from its own end, so
                # the shortest path meets where the other end is nearest.
                meeting = min(met, key=lambda key: (depths[other][key], key))
                break
            frontiers[side] = reached
        if meeting is None or (
            depths["from"][meeting] + depths["to"][meeting] > max_depth
        ):
            return GraphSlice(
                pot_id=pot_id,
                nodes=(),
                edges=(),
                truncated=truncated or not limit_known,
            )

        def steps(side: str) -> list[tuple[str, str, str, int]]:
            out: list[tuple[str, str, str, int]] = []
            key = meeting
            while (step := parents[side][key]) is not None:
                out.append(step)
                key = step[2] if step[0] == key else step[0]
            return out

        path = [*reversed(steps("from")), *steps("to")]
        keys = [from_key]
        for src, _, tgt, _ in path:
            keys.append(tgt if src == keys[-1] else src)
        # A hop reads no properties; the few claims of the path get theirs here,
        # at most as many a read as the server returns.
        ids = [id_ for *_, id_ in path]
        chunk = server_limit or len(ids)
        props = {
            rec["id"]: _clean_props(rec["props"], claim=True)
            for start in range(0, len(ids), chunk)
            for rec in self._query(
                _claims_cypher(self._per_pot),
                {"gid": pot_id, "keys": keys, "ids": ids[start : start + chunk]},
                allowed,
                "r",
                "a",
                "b",
            )
        }
        if any(id_ not in props for id_ in ids):
            # A write ended a step meanwhile, so this is no longer a path.
            return replace(empty, truncated=True)
        edges = tuple(
            GraphEdge(predicate=pred, from_key=src, to_key=tgt, properties=props[id_])
            for src, pred, tgt, id_ in path
        )
        # The graph returns the entities in its own order; a path has one.
        found = {
            node.key: node
            for node in self._hydrate_nodes(
                pot_id, keys, allowed, server_limit=server_limit
            )
        }
        nodes = tuple(found[key] for key in keys if key in found)
        # Without the limit a hop the server cut short can hide a shorter path.
        return GraphSlice(
            pot_id=pot_id,
            nodes=nodes,
            edges=edges,
            truncated=truncated or not limit_known,
        )


__all__ = ["FalkorDBInspection"]
