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

from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace
from typing import Any

from potpie_context_engine.core.ports.claim_query import (
    AllowedSources,
    ClaimQueryFilter,
    ClaimQueryPort,
)
from potpie_context_engine.core.ports.graph.inspection import (
    GraphEdge,
    GraphNode,
    GraphSlice,
)

from potpie_context_engine.adapters.outbound.graph.canonical_claim_query import (
    allowed_params,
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

# Hard caps so a runaway pot can never OOM the explorer / the daemon process.
_MAX_NODES = 2000
_MAX_EDGES = 4000
_MAX_DEPTH = 4

# Subjects whose claims a whole-pot slice reads before it sorts every claim.
# A large pot fills the page from its first subjects; 6,000 is half as many
# again as the edges of a page, for subjects that have no claim to show.
_PAGE_SUBJECTS = 6000
# Steps a path search may read per hop before it reports itself incomplete.
_MAX_PATH_STEPS = 50_000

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
        # claim's id settles which of several claims of one triple the cut
        # keeps, here and in ``_first_edges_cypher``.
        + "\nWITH a, r, b ORDER BY CASE WHEN a.entity_key STARTS WITH 'docsection:'"
        " OR b.entity_key STARTS WITH 'docsection:' THEN 1 ELSE 0 END,"
        " a.entity_key, b.entity_key, r.name, id(r) LIMIT $limit"
        "\nRETURN a.entity_key AS source, b.entity_key AS target,"
        f" r.name AS predicate, {_EDGE_PROPS}"
    )


def _first_edges_cypher(
    *, predicates: bool, include_invalid: bool, visible: tuple[str, ...] = ()
) -> str:
    """The head of ``_edges_cypher``'s page, read from its first subjects.

    That page puts claims with no ``docsection:`` endpoint first, by subject
    key. So the claims of the ``$subjects`` smallest such keys, in the same
    order, are the head of the page: every other claim sorts after them. The
    query returns them only when they fill the page and the last one is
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
        " ORDER BY a.entity_key, b.entity_key, r.name, id(r) LIMIT $limit"
        # No property map is built for a page that is not used.
        "\nWITH collect([a, r, b, settled]) AS page"
        " WHERE size(page) = $limit AND last(page)[3]"
        "\nUNWIND page AS claim WITH claim[0] AS a, claim[1] AS r, claim[2] AS b"
        "\nRETURN a.entity_key AS source, b.entity_key AS target,"
        f" r.name AS predicate, {_EDGE_PROPS}"
    )


def _incident_cypher(
    per_pot: bool, axis: str, *, predicates: bool = False, properties: bool = True
) -> str:
    """Live, current claims leaving (``out``) or entering (``in``) ``$frontier``."""
    anchor, other = ("a", "b") if axis == "out" else ("b", "a")
    scope = "" if per_pot else f"{anchor}.group_id = $gid AND "
    return (
        "MATCH (a:Entity)-[r:RELATES_TO]->(b:Entity) "
        f"WHERE {scope}{anchor}.entity_key IN $frontier WITH a, r, b "
        f"WHERE {_LIVE} AND r.invalid_at IS NULL"
        + ("" if per_pot else f" AND {other}.group_id = $gid")
        + (" AND toUpper(r.name) IN $preds" if predicates else "")
        + "\nRETURN a.entity_key AS source, b.entity_key AS target, r.name AS predicate"
        + (f", {_EDGE_PROPS}" if properties else "")
        + " LIMIT $limit"
    )


def _hydrate_cypher(per_pot: bool) -> str:
    scope = "" if per_pot else " {group_id: $gid}"
    return (
        f"MATCH (e:Entity{scope}) "
        "WHERE e.entity_key IN $keys AND coalesce(e.retired,false)=false\n"
        "RETURN e.entity_key AS key, labels(e) AS labels, properties(e) AS props"
    )


def _is_embedding(key: str, value: Any) -> bool:
    """Heuristic: drop large float vectors / embedding props from explorer payloads."""
    if "embedding" in key.lower() or "vector" in key.lower():
        return True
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
    do not show, and edges whose endpoints are hidden.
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
        self, pot_id: str, keys: list[str], allowed: AllowedSources | None = None
    ) -> tuple[GraphNode, ...]:
        if not keys:
            return ()
        recs = self._query(
            _hydrate_cypher(self._per_pot), {"gid": pot_id, "keys": keys}, allowed, "e"
        )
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
        depth = max(1, min(int(depth), _MAX_DEPTH))
        max_edges = (
            min(max(0, int(limit)), _MAX_EDGES) if limit is not None else _MAX_EDGES
        )
        predicate_set = {p.upper() for p in predicates if p}
        axes = tuple(axis for axis in ("out", "in") if direction in (axis, "both"))
        visited: set[str] = {entity_key}
        frontier: set[str] = {entity_key}
        edges: dict[tuple[str, ...], GraphEdge] = {}
        truncated = False
        # One more than the cap, so a full reply shows that more claims exist.
        fetch = max_edges + 1
        for _ in range(depth):
            if not frontier or not axes:
                break
            new: set[str] = set()
            for axis in axes:
                params: dict[str, Any] = {
                    "gid": pot_id,
                    "frontier": list(frontier),
                    "limit": fetch,
                }
                if predicate_set:
                    params["preds"] = sorted(predicate_set)
                recs = self._query(
                    _incident_cypher(
                        self._per_pot, axis, predicates=bool(predicate_set)
                    ),
                    params,
                    allowed,
                    "r",
                    "a",
                    "b",
                )
                for rec in recs:
                    src, tgt, pred = rec["source"], rec["target"], rec["predicate"]
                    props = _clean_props(rec.get("props"), claim=True)
                    # A traversal can encounter the same edge twice; distinct
                    # claims on the same endpoints must still be visible
                    # independently.
                    identity = str(
                        props.get("record_id")
                        or props.get("uuid")
                        or props.get("claim_key")
                        or ""
                    )
                    edges[(src, pred, tgt, identity)] = GraphEdge(
                        predicate=pred,
                        from_key=src,
                        to_key=tgt,
                        properties=props,
                    )
                    reached = tgt if axis == "out" else src
                    if reached not in visited:
                        new.add(reached)
                    if len(edges) >= max_edges:
                        truncated = True
                        break
                truncated = truncated or len(recs) >= fetch
                if truncated:
                    break
            if truncated:
                break
            visited |= new
            frontier = new
        nodes = self._hydrate_nodes(pot_id, list(visited)[:_MAX_NODES], allowed)
        return GraphSlice(
            pot_id=pot_id,
            nodes=nodes,
            edges=tuple(edges.values()),
            truncated=truncated or len(visited) > _MAX_NODES,
        )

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
        node_recs = self._query(
            _nodes_cypher(self._per_pot, visible=("e",) if visible else ()),
            {"gid": pot_id, "limit": _MAX_NODES + 1},
            allowed,
        )
        edge_params: dict[str, Any] = {"gid": pot_id, "limit": _MAX_EDGES + 1}
        if preds:
            edge_params["preds"] = preds
        shape: dict[str, Any] = {
            "predicates": bool(preds),
            "include_invalid": bool(filter_.include_invalidated),
            "visible": ("r", "a", "b") if visible else (),
        }
        edge_recs: list[dict[str, Any]] = []
        # A pot whose entities fit the node page is cheap to sort whole. A
        # larger one whose first subjects cannot fill the page, because few
        # of its entities have claims to show, is read twice.
        if self._per_pot and _PAGE_SUBJECTS and len(node_recs) > _MAX_NODES:
            edge_recs = self._query(
                _first_edges_cypher(**shape),
                {**edge_params, "subjects": _PAGE_SUBJECTS},
                allowed,
            )
        if not edge_recs:
            edge_recs = self._query(
                _edges_cypher(self._per_pot, **shape), edge_params, allowed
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
                properties=_clean_props(rec.get("props"), claim=True),
            )
            for rec in edge_recs
        )
        return GraphSlice(
            pot_id=pot_id,
            nodes=nodes[:_MAX_NODES],
            edges=edges[:_MAX_EDGES],
            truncated=len(node_recs) > _MAX_NODES or len(edge_recs) > _MAX_EDGES,
        )

    def _filtered_slice(self, *, pot_id: str, filter_: ClaimQueryFilter) -> GraphSlice:
        assert self._claim_query is not None
        requested_limit = filter_.limit
        probe_limit = None
        if requested_limit is not None and requested_limit >= 0:
            probe_limit = requested_limit + 1
        rows = self._claim_query.find_claims(
            replace(
                filter_,
                limit=probe_limit if probe_limit is not None else requested_limit,
            )
        )
        truncated = probe_limit is not None and len(rows) > requested_limit
        if truncated and requested_limit is not None:
            rows = rows[:requested_limit]
        node_keys = {k for row in rows for k in (row.subject_key, row.object_key)}
        nodes = self._hydrate_nodes(pot_id, sorted(node_keys), filter_.allowed)
        if filter_.allowed is not None:
            # A claim between hidden entities is no edge the caller may see.
            shown = {node.key for node in nodes}
            rows = [
                row
                for row in rows
                if row.subject_key in shown and row.object_key in shown
            ]
        return GraphSlice(
            pot_id=pot_id,
            nodes=nodes,
            edges=tuple(
                GraphEdge(
                    predicate=row.predicate,
                    from_key=row.subject_key,
                    to_key=row.object_key,
                    properties=dict(row.properties),
                )
                for row in rows
            ),
            truncated=truncated,
        )

    @staticmethod
    def _requires_filtered_slice(filter_: ClaimQueryFilter) -> bool:
        return any(
            (
                filter_.predicate_in,
                filter_.subject_key_in,
                filter_.object_key_in,
                filter_.claim_key_in,
                filter_.subgraph_in,
                filter_.mutation_id_in,
                filter_.source_ref_in,
                filter_.subject_label,
                filter_.object_label,
                filter_.valid_at_after,
                filter_.valid_at_before,
                filter_.include_invalidated,
                filter_.as_of,
                filter_.source_system_in,
                filter_.fact_query,
            )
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
            _hydrate_cypher(self._per_pot), {"gid": pot_id, "keys": keys}, allowed, "e"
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
        parents: dict[str, dict[str, tuple[str, str, str] | None]] = {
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
                    _incident_cypher(self._per_pot, axis, properties=False),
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
                    src, tgt, pred = rec["source"], rec["target"], rec["predicate"]
                    near, far = (src, tgt) if axis == "out" else (tgt, src)
                    if far in parents[side]:
                        continue
                    parents[side][far] = (src, pred, tgt)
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

        def steps(side: str) -> list[tuple[str, str, str]]:
            out: list[tuple[str, str, str]] = []
            key = meeting
            while (step := parents[side][key]) is not None:
                out.append(step)
                key = step[2] if step[0] == key else step[0]
            return out

        path = [*reversed(steps("from")), *steps("to")]
        keys = [from_key]
        for src, _, tgt in path:
            keys.append(tgt if src == keys[-1] else src)
        edges = tuple(
            GraphEdge(predicate=pred, from_key=src, to_key=tgt)
            for src, pred, tgt in path
        )
        # The graph returns the entities in its own order; a path has one.
        found = {node.key: node for node in self._hydrate_nodes(pot_id, keys, allowed)}
        nodes = tuple(found[key] for key in keys if key in found)
        # Without the limit a hop the server cut short can hide a shorter path.
        return GraphSlice(
            pot_id=pot_id,
            nodes=nodes,
            edges=edges,
            truncated=truncated or not limit_known,
        )


__all__ = ["FalkorDBInspection"]
