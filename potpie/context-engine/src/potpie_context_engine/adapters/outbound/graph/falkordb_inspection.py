"""FalkorDB :class:`GraphInspectionPort` — structural traversal projection.

Backs ``potpie graph inspect`` and the local graph explorer UI. A rebuildable
view over the canonical ``(:Entity {group_id})-[:RELATES_TO {name}]->(:Entity)``
claim edges — *not* the agent read path (that is the readers over
:class:`ClaimQueryPort`). Reuses the writer's graph handle + result-row
normalization so it runs unchanged on both Lite (``redislite``) and server
FalkorDB.

Traversal is done as a bounded breadth-first expansion in Python rather than a
variable-length Cypher pattern: FalkorDB requires literal hop bounds and the
local pot graphs are small, so a handful of 1-hop edge queries is both portable
and easy to cap.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import replace
from itertools import islice
from typing import Any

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
from potpie_context_engine.adapters.outbound.graph.falkordb_writer import (
    _records_from_result,
    build_falkordb_graph,
)
from potpie_context_engine.domain.ports.embedder import EmbedderPort
from potpie_context_engine.domain.ports.settings import ContextEngineSettingsPort

_NODES_CYPHER = """
MATCH (e:Entity {group_id: $gid})
WHERE coalesce(e.retired,false)=false
RETURN e.entity_key AS key, labels(e) AS labels, properties(e) AS props
ORDER BY CASE WHEN e.entity_key STARTS WITH 'docsection:' THEN 1 ELSE 0 END, e.entity_key
LIMIT $limit
"""

_EDGES_CYPHER = """
MATCH (a:Entity {group_id: $gid})-[r:RELATES_TO]->(b:Entity {group_id: $gid})
WHERE coalesce(r.retired,false)=false AND coalesce(a.retired,false)=false AND coalesce(b.retired,false)=false
  AND ($include_invalid OR r.invalid_at IS NULL)
  AND ($preds IS NULL OR r.name IN $preds)
RETURN a.entity_key AS source, b.entity_key AS target, r.name AS predicate, properties(r) AS props
ORDER BY CASE
    WHEN a.entity_key STARTS WITH 'docsection:' OR b.entity_key STARTS WITH 'docsection:' THEN 1
    ELSE 0
END, a.entity_key, b.entity_key, r.name, r.claim_key, coalesce(r.record_id, r.uuid)
SKIP $skip
LIMIT $limit
"""

# Edges the BFS follows from its current frontier, in a stable order so a
# capped walk keeps the same edges every time.
_INCIDENT_CYPHER = """
MATCH (a:Entity {group_id: $gid})-[r:RELATES_TO]->(b:Entity {group_id: $gid})
WHERE coalesce(r.retired,false)=false AND coalesce(a.retired,false)=false AND coalesce(b.retired,false)=false
  AND (($out AND a.entity_key IN $frontier) OR ($in AND b.entity_key IN $frontier))
  AND r.invalid_at IS NULL
  AND ($preds IS NULL OR toUpper(r.name) IN $preds)
RETURN a.entity_key AS source, b.entity_key AS target, r.name AS predicate, properties(r) AS props
ORDER BY a.entity_key, b.entity_key, r.name, r.claim_key, coalesce(r.record_id, r.uuid)
SKIP $skip
LIMIT $limit
"""

# Fewest rows one paged edge read asks for, and most claims whose ends one
# node load covers.
_MIN_PAGE = 500
_HYDRATE_BATCH = 500

_HYDRATE_CYPHER = """
MATCH (e:Entity {group_id: $gid})
WHERE e.entity_key IN $keys AND ($include_retired OR coalesce(e.retired,false)=false)
RETURN e.entity_key AS key, labels(e) AS labels, properties(e) AS props
"""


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
    if (
        isinstance(value, (list, tuple))
        and len(value) > 32
        and all(isinstance(x, (int, float)) for x in value)
    ):
        return True
    return False


def _clean_props(props: Any) -> dict[str, Any]:
    if not isinstance(props, Mapping):
        return {}
    return {
        k: v
        for k, v in props.items()
        if k not in ("group_id",) and not _is_embedding(str(k), v)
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
        graph_provider: Callable[[], Any] | None = None,
        embedder: EmbedderPort | None = None,
        claim_query: ClaimQueryPort | None = None,
    ) -> None:
        self._settings = settings
        self._graph = graph  # injectable for unit tests
        self._graph_provider = graph_provider  # shared handle from the container
        # Accepted for construction parity with the other FalkorDB capability
        # adapters (the backend hands the same embedder to all of them).
        # Structural inspection reads embeddings already written by the writer,
        # so it never embeds at read time — kept for that uniform wiring.
        self._embedder = embedder
        self._claim_query = claim_query

    def _get_graph(self) -> Any:
        if self._graph is None:
            self._graph = (
                self._graph_provider()
                if self._graph_provider is not None
                else build_falkordb_graph(self._settings)
            )
        return self._graph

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
        return _records_from_result(self._get_graph().query(cypher, params=params))

    def _hydrate_nodes(
        self,
        pot_id: str,
        keys: list[str],
        allowed: AllowedSources | None = None,
        *,
        include_retired: bool = False,
    ) -> tuple[GraphNode, ...]:
        if not keys:
            return ()
        recs = self._query(
            _HYDRATE_CYPHER,
            {"gid": pot_id, "keys": keys, "include_retired": include_retired},
            allowed,
            "e",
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
        requested_depth = int(depth)
        depth = max(1, min(requested_depth, _MAX_DEPTH))
        max_edges = (
            min(max(0, int(limit)), _MAX_EDGES) if limit is not None else _MAX_EDGES
        )
        preds = sorted({p.upper() for p in predicates if p}) or None
        visited: set[str] = {entity_key}
        frontier: set[str] = {entity_key}
        edges: dict[tuple[str, ...], GraphEdge] = {}
        truncated = False

        def hop(frontier: set[str]) -> Iterator[tuple[dict[str, Any], dict[str, Any]]]:
            return self._current_edges(
                _INCIDENT_CYPHER,
                {
                    "gid": pot_id,
                    "frontier": sorted(frontier),
                    "out": direction in ("out", "both"),
                    "in": direction in ("in", "both"),
                    "preds": preds,
                },
                allowed,
                page=max_edges + 1,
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
            frontier = new
            if truncated:
                break
        if not truncated and requested_depth > depth and frontier:
            # The depth cap stopped the walk; it left something out only if
            # one more hop would add an edge.
            truncated = any(
                _edge_key(rec, props) not in edges for rec, props in hop(frontier)
            )
        nodes = self._hydrate_nodes(pot_id, sorted(visited), allowed)
        # The graph can change between the edge reads and this node load, so
        # keep only edges whose ends both loaded.
        loaded = {node.key for node in nodes}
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
        include_invalid: bool = False,
    ) -> Iterator[tuple[dict[str, Any], dict[str, Any]]]:
        """Edge records with their cleaned properties, read page by page.

        Validity compares parsed instants after the query, so a page can hold
        fewer current edges than it read; the next page fills the gap.
        """
        # Rows rejected after the query still cost a round trip each page,
        # so a small limit never means tiny pages.
        page = max(page, _MIN_PAGE)
        skip = 0
        while True:
            recs = self._query(
                cypher, {**params, "skip": skip, "limit": page}, allowed, "r", "a", "b"
            )
            for rec in recs:
                props = _clean_props(rec.get("props"))
                if include_invalid or claim_is_applicable(
                    row_from_record({"props": props})
                ):
                    yield rec, props
            if len(recs) < page:
                return
            skip += page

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
        max_edges = (
            min(filter_.limit, _MAX_EDGES)
            if filter_.limit is not None and filter_.limit >= 0
            else _MAX_EDGES
        )
        node_recs = self._query(
            _NODES_CYPHER, {"gid": pot_id, "limit": _MAX_NODES + 1}, allowed, "e"
        )
        edge_recs = list(
            islice(
                self._current_edges(
                    _EDGES_CYPHER,
                    {
                        "gid": pot_id,
                        "preds": preds,
                        "include_invalid": bool(filter_.include_invalidated),
                    },
                    allowed,
                    page=max_edges + 1,
                    include_invalid=bool(filter_.include_invalidated),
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
        # Claims with a hidden or retired end are dropped after the query.
        # When too many are dropped, read the rest once rather than in
        # growing rounds: the store may scan every claim on each call.
        probe = requested_limit + 1
        found = self._claim_query.find_claims(replace(filter_, limit=probe))
        hydrated: dict[str, GraphNode] = {}
        rows = self._shown_claims(pot_id, filter_, found, hydrated, want=probe)
        if len(rows) < probe and len(found) >= probe:
            found = self._claim_query.find_claims(replace(filter_, limit=None))
            rows = self._shown_claims(pot_id, filter_, found, hydrated, want=probe)
        truncated = len(rows) > requested_limit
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
            nodes=tuple(hydrated[key] for key in sorted(node_keys)),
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

    def _shown_claims(
        self,
        pot_id: str,
        filter_: ClaimQueryFilter,
        claims: list[ClaimRow],
        hydrated: dict[str, GraphNode],
        *,
        want: int,
    ) -> list[ClaimRow]:
        """The first ``want`` claims whose ends both load, loading in batches.

        ``hydrated`` collects the loaded nodes, shared across calls.
        """
        tried: set[str] = set(hydrated)
        shown: list[ClaimRow] = []
        for start in range(0, len(claims), _HYDRATE_BATCH):
            batch = claims[start : start + _HYDRATE_BATCH]
            keys = {k for row in batch for k in (row.subject_key, row.object_key)}
            for node in self._hydrate_nodes(
                pot_id,
                sorted(keys - tried),
                filter_.allowed,
                include_retired=filter_.include_retired,
            ):
                hydrated[node.key] = node
            tried |= keys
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
            _HYDRATE_CYPHER,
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
        # A path with a hidden step is no path the caller may see.
        visible = (
            f"AND all(n IN nodes(p) WHERE {visible_cypher('n')}) "
            f"AND all(r IN relationships(p) WHERE {visible_cypher('r')}) "
            if allowed is not None
            else ""
        )
        cypher = (
            "MATCH (a:Entity {group_id: $gid}), (b:Entity {group_id: $gid}), "
            f"p = shortestPath((a)-[:RELATES_TO*1..{max_depth}]-(b)) "
            "WHERE a.entity_key = $from AND b.entity_key = $to AND coalesce(a.retired,false)=false AND coalesce(b.retired,false)=false "
            "AND all(n IN nodes(p) WHERE coalesce(n.retired,false)=false) "
            "AND all(r IN relationships(p) WHERE coalesce(r.retired,false)=false AND r.invalid_at IS NULL) "
            f"{visible}"
            "RETURN [n IN nodes(p) | n.entity_key] AS keys, "
            "[r IN relationships(p) | [startNode(r).entity_key, r.name, endNode(r).entity_key]] AS rels "
            "LIMIT 1"
        )
        params = {"gid": pot_id, "from": from_key, "to": to_key}
        if allowed is not None:
            params.update(allowed_params(allowed))
        recs = self._query(cypher, params)
        if not recs:
            return GraphSlice(pot_id=pot_id, nodes=(), edges=())
        rec = recs[0]
        edges = tuple(
            GraphEdge(predicate=r[1], from_key=r[0], to_key=r[2])
            for r in (rec.get("rels") or [])
        )
        nodes = self._hydrate_nodes(pot_id, list(rec.get("keys") or []))
        return GraphSlice(pot_id=pot_id, nodes=nodes, edges=edges)


__all__ = ["FalkorDBInspection"]
