"""FalkorDB implementation of :class:`ClaimQueryPort`.

Parity with :class:`Neo4jClaimQueryStore`: same canonical ``:RELATES_TO``
claim shape, filters and ``ClaimRow`` output. The adapter shares its scan query,
row decoding and hydrated predicates with the other native readers. Temporal
comparisons use parsed instants before ranking and limiting, so legacy ISO
offsets never rely on Cypher string ordering.

``fact_query`` uses FalkorDB's native relationship vector index when an embedder
is wired. If the vector index/procedure is unavailable, the adapter falls back
to the labeled lexical scorer so local/dev profiles still return useful rows.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from datetime import datetime, timezone
from typing import Any

from potpie_context_engine.core.ports.claim_query import (
    ClaimQueryFilter,
    AllowedSources,
    ClaimRow,
)
from potpie_context_engine.core.search_profile import (
    annotate,
    defer_plan,
    profile_claim_lookup,
    statement,
)

from potpie_context_engine.adapters.outbound.graph.canonical_claim_query import (
    FIND_CLAIMS_CYPHER,
    allowed_params,
    claim_matches_post_filter,
    claim_query_params,
    row_from_record,
    stamp_scored_rows,
    stamp_similarity,
    vector_candidate_k,
    vector_filter_is_selective,
    visible_only,
)
from potpie_context_engine.adapters.outbound.graph.falkordb_writer import (
    _records_from_result,
    build_falkordb_graph,
)

from potpie_context_engine.domain.ports.embedder import EmbedderPort
from potpie_context_engine.domain.ports.settings import ContextEngineSettingsPort

# Endpoint-free on purpose, twice over: re-matching each KNN hit through a
# ``(a)-[rel]->(b) WHERE id(rel) = id(r)`` pattern costs one full edge scan per
# hit (O(k * E)), and falkordb_lite additionally drops endpoint-resolving plans
# for yielded relationships after an RDB reload. Every filter below reads edge
# properties only; label filters use one batched entity lookup after hydration.
_VECTOR_CLAIMS_CYPHER = """
CALL db.idx.vector.queryRelationships(
    'RELATES_TO',
    'fact_embedding',
    $k,
    vecf32($embedding)
) YIELD relationship AS r, score
WHERE r.group_id = $gid
  AND ($include_retired OR coalesce(r.retired,false)=false)
  AND ($preds IS NULL OR r.name IN $preds)
  AND ($subjects IS NULL OR r.subject_key IN $subjects)
  AND ($objects IS NULL OR r.object_key IN $objects)
  AND ($claim_keys IS NULL OR r.claim_key IN $claim_keys)
  AND ($record_ids IS NULL OR coalesce(r.record_id,r.uuid) IN $record_ids)
  AND ($subgraphs IS NULL OR r.subgraph IN $subgraphs)
  AND ($excluded_subgraphs IS NULL OR NOT (r.subgraph IN $excluded_subgraphs))
  AND ($mutation_ids IS NULL OR r.mutation_id IN $mutation_ids)
  AND ($source_refs IS NULL OR r.source_ref IN $source_refs OR any(ref IN [] + coalesce(r.source_refs, []) WHERE ref IN $source_refs))
  AND ($sources IS NULL OR r.source_system IN $sources)
RETURN r{.*, fact_embedding: NULL} AS props, score
ORDER BY score ASC
"""

# The vector index spans every pot, so a query that asks for this many
# neighbours has seen all of them.
_INDEXED_CLAIMS_CYPHER = "MATCH ()-[r:RELATES_TO]->() RETURN count(r) AS n"

_ENTITY_PROPERTIES_CYPHER = """
MATCH (e:Entity {group_id: $gid})
WHERE e.entity_key = $key AND coalesce(e.retired,false)=false
RETURN properties(e) AS props
LIMIT 1
"""
_ENTITY_LABELS_CYPHER = (
    "MATCH (e:Entity {group_id:$gid}) WHERE e.entity_key IN $keys "
    "AND ($include_retired OR coalesce(e.retired,false)=false) "
    "RETURN e.entity_key AS key,labels(e) AS labels"
)
_ENTITY_PROPERTIES_MANY_CYPHER = "MATCH (e:Entity {group_id: $gid}) WHERE e.entity_key IN $keys AND coalesce(e.retired,false)=false RETURN e.entity_key AS key, properties(e) AS props"

# GRAPH.PROFILE executes even writes. Only these exact reader templates can
# be replayed; neither the caller nor an exported trace supplies Cypher.
_PROFILE_READS = frozenset(
    (
        FIND_CLAIMS_CYPHER,
        _VECTOR_CLAIMS_CYPHER,
        _INDEXED_CLAIMS_CYPHER,
        _ENTITY_LABELS_CYPHER,
        _ENTITY_PROPERTIES_CYPHER,
        _ENTITY_PROPERTIES_MANY_CYPHER,
    )
)
_READ_OPERATORS = frozenset(
    (
        "Results",
        "Project",
        "Filter",
        "All Node Scan",
        "Node By Label Scan",
        "Node By Index Scan",
        "Edge By Index Scan",
        "Conditional Traverse",
        "Conditional Variable Length Traverse",
        "Expand Into",
        "ProcedureCall",
        "Cartesian Product",
        "Apply",
        "Argument",
        "Aggregate",
        "Limit",
        "Sort",
        "Semi Apply",
        "Distinct",
        "Unwind",
    )
)


def _profile_operators(graph, cypher, params):
    def walk(op, depth):
        # Operator arguments can contain literal binding values. Unknown
        # labels retain their place and counters, never their raw text.
        node = {
            "depth": depth,
            "operator": op.name if op.name in _READ_OPERATORS else "Other",
        }
        if op.profile_stats is not None:
            node.update(rows=op.records_produced, db_ms=op.execution_time)
        yield node
        for child in op.children:
            yield from walk(child, depth + 1)

    return walk(graph.profile(cypher, params=params).structured_plan, 0)


#: When a read filters by source, the vector query asks for this many
#: neighbours at most; see ``_filtered_candidate_k``.
_VECTOR_K_FILTERED_CAP = 5000

#: How many times the caller's k a filtered vector query asks for.
_VECTOR_K_FILTERED_FACTOR = 20


def _filtered_candidate_k(k: int) -> int:
    """More neighbours when a read filters by source, since the index cuts
    its top k before the query's filter runs.

    The share of the pot the read allows is unknown, so k grows twentyfold:
    enough for a read allowing one source in twenty. Bounded at
    ``_VECTOR_K_FILTERED_CAP``; a read allowing a smaller share asks again.
    """
    return min(max(k, _VECTOR_K_FILTERED_CAP), k * _VECTOR_K_FILTERED_FACTOR)


def _filtering(
    cypher: str, params: dict[str, Any], allowed: AllowedSources | None, *elements: str
) -> str:
    """``cypher`` leaving out what ``allowed`` hides, when the read filters."""
    if allowed is None:
        return cypher
    params.update(allowed_params(allowed))
    return visible_only(cypher, *elements)


def _distance_to_similarity(distance: float) -> float:
    """FalkorDB vector queries return distance; readers expect similarity."""
    return max(0.0, min(1.0, 1.0 - distance))


class FalkorDBClaimQueryStore:
    """:class:`ClaimQueryPort` over canonical ``:RELATES_TO`` edges in FalkorDB.

    Leaves out what the read's allowed sources do not show inside its queries.
    """

    hides_in_query = True

    def __init__(
        self,
        settings: ContextEngineSettingsPort,
        *,
        graph: Any | None = None,
        graph_provider: Callable[[], Any] | None = None,
        embedder: EmbedderPort | None = None,
    ) -> None:
        self._settings = settings
        self._graph = graph  # injectable for unit tests
        self._graph_provider = graph_provider  # shared handle from the container
        self._embedder = embedder

    @property
    def match_mode(self) -> str:
        return "vector" if self._embedder is not None else "lexical"

    def _get_graph(self) -> Any:
        if self._graph is None:
            self._graph = (
                self._graph_provider()
                if self._graph_provider is not None
                else build_falkordb_graph(self._settings)
            )
        return self._graph

    def close(self) -> None:
        self._graph = None

    def _query(self, operation: str, cypher: str, params: dict[str, Any]) -> Any:
        graph = self._get_graph()
        with statement("falkordb", operation, cypher, bindings=params) as span:
            result = graph.query(cypher, params=params)
            if span:
                span.set_attribute(
                    "rows_returned", len(getattr(result, "result_set", None) or ())
                )
                # run_time_ms parses an optional statistics string and returns
                # zero when absent. Neither missing nor malformed timing means
                # the successful retrieval failed or took zero milliseconds.
                try:
                    db_ms = getattr(result, "run_time_ms", None)
                except (IndexError, TypeError, ValueError):
                    db_ms = None
                if isinstance(db_ms, (int, float)) and db_ms > 0:
                    span.set_attribute("db_ms", db_ms)
                if cypher in _PROFILE_READS:
                    defer_plan(
                        "replayed_actual",
                        lambda: _profile_operators(graph, cypher, params),
                    )
            return result

    @profile_claim_lookup
    def find_claims(self, filter_: ClaimQueryFilter) -> list[ClaimRow]:
        if filter_.limit == 0:
            return []
        query_time = filter_.as_of or datetime.now(timezone.utc)
        params = claim_query_params(filter_, query_time=query_time)
        # FalkorDBLite 4.18.3 corrupts memory when concatenating claim identity
        # fields inside ANY. Check text after hydration instead.
        params["exact_text"] = None
        # Stored ISO offsets do not sort by instant. Apply temporal filters
        # after hydration, before ranking and limiting.
        params.update(include_invalid=True, va_after=None, va_before=None)
        if filter_.fact_query and self._embedder is not None:
            rows = self._find_claims_vector(filter_, params, query_time=query_time)
            if rows:
                return rows

        rows = [
            row
            for row in self._find_claims_lexical(params, filter_.allowed)
            if claim_matches_post_filter(row, filter_, query_time=query_time)
        ]
        annotate(
            match_mode="lexical" if filter_.fact_query else "filter",
            rows_after_filter=len(rows),
        )
        if filter_.fact_query:
            rows = stamp_similarity(rows, filter_.fact_query)

        if filter_.limit is not None and filter_.limit >= 0:
            rows = rows[: filter_.limit]
        return rows

    def _find_claims_lexical(
        self, params: Mapping[str, object], allowed: AllowedSources | None = None
    ) -> list[ClaimRow]:
        params = dict(params)
        cypher = _filtering(FIND_CLAIMS_CYPHER, params, allowed, "r")
        result = self._query("claim_match", cypher, params)
        return [row_from_record(rec) for rec in _records_from_result(result)]

    def _find_claims_vector(
        self,
        filter_: ClaimQueryFilter,
        params: Mapping[str, object],
        *,
        query_time: datetime,
    ) -> list[ClaimRow]:
        assert filter_.fact_query is not None
        assert self._embedder is not None
        # ``None`` (or a negative limit) asks for every match, as the
        # lexical path returns.
        limit = (
            filter_.limit if filter_.limit is not None and filter_.limit > 0 else None
        )
        k = vector_candidate_k(
            limit or 10, selective=vector_filter_is_selective(filter_)
        )
        if filter_.allowed is not None:
            k = _filtered_candidate_k(k)
        label_filtered = bool(
            filter_.subject_label
            or filter_.object_label
            or filter_.endpoint_label
            or not filter_.include_retired
        )
        try:
            vector_params = {
                **dict(params),
                "embedding": [
                    float(x) for x in self._embedder.embed(filter_.fact_query)
                ],
            }
        except Exception:
            annotate(fallback_reason="embedding_error")
            return []
        cypher = _filtering(_VECTOR_CLAIMS_CYPHER, vector_params, filter_.allowed, "r")
        # The index returns its top k across every pot before the query's
        # filters run, so one pot's matches can rank below other pots'
        # neighbours. Ask again for more until enough rows survive or the
        # index has nothing left.
        indexed: int | None = None
        records: list[dict[str, Any]] | None = None
        searched_k = k
        while True:
            try:
                page = _records_from_result(
                    self._query("claim_vector", cypher, {**vector_params, "k": k})
                )
            except Exception:
                if records is None:
                    annotate(fallback_reason="vector_query_error")
                    return []
                # A wider query failed; keep what the last one found.
                k = searched_k
                break
            records, searched_k = page, k
            scored = []
            for rec in records:
                row = row_from_record(rec)
                if claim_matches_post_filter(row, filter_, query_time=query_time):
                    scored.append(
                        (_distance_to_similarity(float(rec.get("score", 1.0))), row)
                    )
            if label_filtered:
                scored = self._filter_by_entity_labels(filter_, scored)
            if limit is not None and len(scored) >= limit:
                break
            if indexed is None:
                try:
                    indexed = self._indexed_claim_count()
                except Exception:
                    # Without the index size, keep what this query found.
                    indexed = k
            if k >= indexed:
                break
            k = min(k * 4, indexed)
        annotate(candidate_k=k)
        if scored:
            annotate(match_mode="vector", rows_after_filter=len(scored))
        else:
            annotate(
                fallback_reason="vector_hits_filtered" if records else "no_vector_hits"
            )
        return stamp_scored_rows(scored[:limit])

    def _indexed_claim_count(self) -> int:
        """Claims in the vector index, across every pot."""
        records = _records_from_result(
            self._query("indexed_claims", _INDEXED_CLAIMS_CYPHER, {})
        )
        return int(records[0]["n"]) if records else 0

    def _filter_by_entity_labels(
        self,
        filter_: ClaimQueryFilter,
        scored: list[tuple[float, ClaimRow]],
    ) -> list[tuple[float, ClaimRow]]:
        keys = {row.subject_key for _, row in scored if row.subject_key}
        keys |= {row.object_key for _, row in scored if row.object_key}
        labels = self._entity_labels(
            pot_id=filter_.pot_id,
            entity_keys=keys,
            include_retired=filter_.include_retired,
        )

        def keep(row: ClaimRow) -> bool:
            if not filter_.include_retired and (
                row.subject_key not in labels or row.object_key not in labels
            ):
                return False
            if filter_.subject_label is not None and filter_.subject_label not in (
                labels.get(row.subject_key) or ()
            ):
                return False
            if filter_.object_label is not None and filter_.object_label not in (
                labels.get(row.object_key) or ()
            ):
                return False
            if filter_.endpoint_label is not None and not any(
                filter_.endpoint_label in (labels.get(key) or ())
                for key in (row.subject_key, row.object_key)
            ):
                return False
            return True

        return [(score, row) for score, row in scored if keep(row)]

    def entity_labels(
        self,
        *,
        pot_id: str,
        entity_keys: Iterable[str],
        allowed: AllowedSources | None = None,
    ) -> Mapping[str, tuple[str, ...]]:
        return self._entity_labels(
            pot_id=pot_id, entity_keys=entity_keys, allowed=allowed
        )

    def _entity_labels(
        self,
        *,
        pot_id: str,
        entity_keys: Iterable[str],
        include_retired: bool = False,
        allowed: AllowedSources | None = None,
    ) -> Mapping[str, tuple[str, ...]]:
        keys = list(entity_keys)
        if not keys:
            return {}
        params = {"gid": pot_id, "keys": keys, "include_retired": include_retired}
        cypher = _filtering(_ENTITY_LABELS_CYPHER, params, allowed, "e")
        result = self._query("entity_labels", cypher, params)
        return {
            rec["key"]: tuple(lbl for lbl in (rec["labels"] or []))
            for rec in _records_from_result(result)
        }

    def entity_properties_many(
        self,
        *,
        pot_id: str,
        entity_keys: Iterable[str],
        allowed: AllowedSources | None = None,
    ) -> dict[str, dict[str, Any]]:
        keys = list(entity_keys)
        if not keys:
            return {}
        params = {"gid": pot_id, "keys": keys}
        cypher = _filtering(_ENTITY_PROPERTIES_MANY_CYPHER, params, allowed, "e")
        records = _records_from_result(
            self._query("entity_properties_many", cypher, params)
        )
        return {rec["key"]: _public_entity_properties(rec["props"]) for rec in records}

    def entity_properties(
        self, *, pot_id: str, entity_key: str, allowed: AllowedSources | None = None
    ) -> dict[str, Any]:
        params = {"gid": pot_id, "key": entity_key}
        cypher = _filtering(_ENTITY_PROPERTIES_CYPHER, params, allowed, "e")
        result = self._query("entity_properties", cypher, params)
        records = _records_from_result(result)
        if not records:
            return {}
        props = records[0].get("props")
        return _public_entity_properties(props)


def _public_entity_properties(props: Any) -> dict[str, Any]:
    if not isinstance(props, Mapping):
        return {}
    return {
        key: value
        for key, value in props.items()
        if key != "__potpie_snapshot_properties_v2"
    }


__all__ = ["_VECTOR_CLAIMS_CYPHER", "FalkorDBClaimQueryStore"]
