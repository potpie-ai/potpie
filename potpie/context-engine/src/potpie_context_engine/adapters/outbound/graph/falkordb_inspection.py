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
    neighborhood_edge_order,
)

from potpie_context_engine.adapters.outbound.graph.canonical_claim_query import (
    allowed_params,
    visible_only,
)
from potpie_context_engine.adapters.outbound.graph.falkordb_writer import (
    _records_from_result,
    build_falkordb_graph,
)
from potpie_context_engine.domain.ports.embedder import EmbedderPort
from potpie_context_engine.domain.ports.settings import ContextEngineSettingsPort

# Hard caps so a runaway pot can never OOM the explorer / the daemon process.
_MAX_NODES = 2000
_MAX_EDGES = 4000
_MAX_DEPTH = 4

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
END, a.entity_key, b.entity_key, r.name
LIMIT $limit
"""

# Edges incident (either direction) to the current BFS frontier.
_INCIDENT_CYPHER = """
MATCH (a:Entity {group_id: $gid})-[r:RELATES_TO]->(b:Entity {group_id: $gid})
WHERE coalesce(r.retired,false)=false AND coalesce(a.retired,false)=false AND coalesce(b.retired,false)=false
  AND (a.entity_key IN $frontier OR b.entity_key IN $frontier)
  AND ($include_invalid OR r.invalid_at IS NULL)
RETURN a.entity_key AS source, b.entity_key AS target, r.name AS predicate, properties(r) AS props
"""

_HYDRATE_CYPHER = """
MATCH (e:Entity {group_id: $gid})
WHERE e.entity_key IN $keys AND coalesce(e.retired,false)=false
RETURN e.entity_key AS key, labels(e) AS labels, properties(e) AS props
"""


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
        if self._graph is None and self._graph_provider is not None:
            # Asked every time: the provider replaces a handle whose server died.
            return self._graph_provider()
        if self._graph is None:
            self._graph = build_falkordb_graph(self._settings)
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
        self, pot_id: str, keys: list[str], allowed: AllowedSources | None = None
    ) -> tuple[GraphNode, ...]:
        if not keys:
            return ()
        recs = self._query(_HYDRATE_CYPHER, {"gid": pot_id, "keys": keys}, allowed, "e")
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
        walk_out = direction in ("out", "both")
        walk_in = direction in ("in", "both")
        visited: set[str] = {entity_key}
        frontier: set[str] = {entity_key}
        edges: dict[tuple[str, ...], GraphEdge] = {}
        truncated = False
        for _ in range(depth):
            if not frontier:
                break
            recs = self._query(
                _INCIDENT_CYPHER,
                {"gid": pot_id, "frontier": list(frontier), "include_invalid": False},
                allowed,
                "r",
                "a",
                "b",
            )
            new: set[str] = set()
            hop: dict[tuple[str, ...], GraphEdge] = {}
            for rec in recs:
                src, tgt, pred = rec["source"], rec["target"], rec["predicate"]
                if predicate_set and str(pred).upper() not in predicate_set:
                    continue
                follows_out = walk_out and src in frontier
                follows_in = walk_in and tgt in frontier
                if not (follows_out or follows_in):
                    continue
                props = _clean_props(rec.get("props"))
                # A traversal can encounter the same edge twice; distinct claims
                # on the same endpoints must still be visible independently.
                identity = str(
                    props.get("record_id")
                    or props.get("uuid")
                    or props.get("claim_key")
                    or ""
                )
                if (src, pred, tgt, identity) not in edges:
                    hop[(src, pred, tgt, identity)] = GraphEdge(
                        predicate=pred,
                        from_key=src,
                        to_key=tgt,
                        properties=props,
                    )
                if follows_out and tgt not in visited:
                    new.add(tgt)
                if follows_in and src not in visited:
                    new.add(src)
            # The query is unordered; sort before cutting so a truncated walk
            # keeps the same edges on every run.
            for key, edge in sorted(
                hop.items(), key=lambda item: neighborhood_edge_order(item[1])
            ):
                if len(edges) >= max_edges:
                    truncated = True
                    break
                edges[key] = edge
            if truncated:
                # Keep the endpoints of the edges that made the cut.
                for edge in edges.values():
                    visited.update((edge.from_key, edge.to_key))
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
        node_recs = self._query(
            _NODES_CYPHER, {"gid": pot_id, "limit": _MAX_NODES + 1}, allowed, "e"
        )
        edge_recs = self._query(
            _EDGES_CYPHER,
            {
                "gid": pot_id,
                "preds": preds,
                "include_invalid": bool(filter_.include_invalidated),
                "limit": _MAX_EDGES + 1,
            },
            allowed,
            "r",
            "a",
            "b",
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
                properties=_clean_props(rec.get("props")),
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
        recs = self._query(_HYDRATE_CYPHER, {"gid": pot_id, "keys": keys}, allowed, "e")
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
        predicates: tuple[str, ...] = (),
        allowed: AllowedSources | None = None,
    ) -> GraphSlice:
        # Breadth-first over undirected edges, one hop per query. FalkorDB
        # allows ``shortestPath`` only in WITH or RETURN, and cannot filter its
        # edges by predicate, retirement, or visibility; the incident query can.
        max_depth = max(1, min(int(max_depth), _MAX_DEPTH))
        predicate_set = {p.upper() for p in predicates if p}
        reached_by: dict[str, GraphEdge | None] = {from_key: None}
        frontier = {from_key}
        truncated = False
        for _ in range(max_depth):
            if to_key in reached_by or not frontier:
                break
            recs = self._query(
                _INCIDENT_CYPHER,
                {"gid": pot_id, "frontier": sorted(frontier), "include_invalid": False},
                allowed,
                "r",
                "a",
                "b",
            )
            recs.sort(key=lambda rec: (rec["source"], rec["predicate"], rec["target"]))
            reached: set[str] = set()
            for rec in recs:
                src, tgt, pred = rec["source"], rec["target"], rec["predicate"]
                if predicate_set and str(pred).upper() not in predicate_set:
                    continue
                for here, there in ((src, tgt), (tgt, src)):
                    if here in frontier and there not in reached_by:
                        reached_by[there] = GraphEdge(
                            predicate=pred,
                            from_key=src,
                            to_key=tgt,
                            properties=_clean_props(rec.get("props")),
                        )
                        reached.add(there)
            if len(reached_by) > _MAX_NODES and to_key not in reached_by:
                truncated = True
                break
            frontier = reached
        if to_key not in reached_by:
            return GraphSlice(pot_id=pot_id, truncated=truncated)
        keys = [to_key]
        edges: list[GraphEdge] = []
        while (edge := reached_by[keys[-1]]) is not None:
            edges.append(edge)
            keys.append(edge.from_key if edge.to_key == keys[-1] else edge.to_key)
        keys.reverse()
        edges.reverse()
        nodes = self._hydrate_nodes(pot_id, keys, allowed)
        if len(nodes) != len(set(keys)):
            # A retired or hidden endpoint is no path the caller may see.
            return GraphSlice(pot_id=pot_id)
        order = {key: index for index, key in enumerate(keys)}
        return GraphSlice(
            pot_id=pot_id,
            nodes=tuple(sorted(nodes, key=lambda node: order[node.key])),
            edges=tuple(edges),
        )


__all__ = ["FalkorDBInspection"]
