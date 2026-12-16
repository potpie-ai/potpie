"""Build the claim-read Cypher FalkorDB can plan well.

``FIND_CLAIMS_CYPHER`` guards every filter with ``$x IS NULL OR ...``. FalkorDB
cannot use an index behind such a guard, so each read walked every claim of
the pot and the result limit was applied after the rows reached Python. The
builder writes only the filters a read sets, leads with the most selective
index it has, and puts the limit in the query:

* subject or object keys: an ``Entity.entity_key`` index scan, then that
  node's claims;
* predicates: a ``RELATES_TO.name`` index scan;
* neither: every claim of the pot.

The query text comes only from the fragments below; every value a caller
supplies is a bound parameter.

A graph that holds one pot needs no pot filter: the graph is the scope. A
reader handed one graph for several pots (``per_pot=False``) also scopes every
pattern by ``group_id``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from potpie_context_engine.core.ports.claim_query import ClaimQueryFilter

from .canonical_claim_query import allowed_params, visible_cypher
from .falkordb_pots import FalkorDBGraphProvider

_PROPS = "r{.*, fact_embedding: NULL} AS props"
# Nearest first, ties in ``claim_tie_key`` order, so a LIMIT inside the query
# keeps the claim the reader's own tie-break would.
_NEAREST_FIRST = (
    "score ASC, coalesce(r.claim_key, '') ASC, r.name ASC, r.subject_key ASC, "
    "r.object_key ASC, coalesce(r.record_id, r.uuid, '') ASC"
)


@dataclass(frozen=True, slots=True)
class ClaimsQuery:
    cypher: str
    params: dict[str, Any]


def build_claims_query(
    filter_: ClaimQueryFilter,
    *,
    per_pot: bool,
    limit: int | None = None,
    embedding: list[float] | None = None,
) -> ClaimsQuery:
    """The query for ``filter_``'s structural filters.

    Validity, exact text, environment and truth are left to the caller, which
    checks them on hydrated rows; ``limit`` is therefore how many rows to
    fetch, not how many the read returns. With ``embedding`` the rows come
    nearest first with their cosine distance as ``score``.
    """
    params: dict[str, Any] = {}
    subjects = list(filter_.subject_key_in)
    objects = list(filter_.object_key_in)
    predicates = list(filter_.predicate_in)
    where: list[str] = []
    edge = _edge_filters(filter_, params)

    def scoped(alias: str) -> str:
        if per_pot:
            return ""
        params["gid"] = filter_.pot_id
        return f"{alias}.group_id = $gid AND "

    if subjects or objects:
        # Lead with the endpoint index. When both ends are named, the other
        # end and the predicates filter the handful of claims that remain.
        anchor = "a" if subjects else "b"
        params["subjects" if subjects else "objects"] = subjects or objects
        match = (
            "MATCH (a:Entity)-[r:RELATES_TO]->(b:Entity) "
            f"WHERE {scoped(anchor)}{anchor}.entity_key IN "
            f"${'subjects' if subjects else 'objects'} "
            "WITH a, r, b"
        )
        if subjects and objects:
            params["objects"] = objects
            where.append("b.entity_key IN $objects")
        if not per_pot:
            where.append(f"{'b' if anchor == 'a' else 'a'}.group_id = $gid")
        if predicates:
            params["preds"] = predicates
            where.append("r.name IN $preds")
    elif predicates or not per_pot or filter_.claim_key_in:
        index = []
        if not per_pot:
            params["gid"] = filter_.pot_id
            index.append("r.group_id = $gid")
        if predicates:
            params["preds"] = predicates
            index.append("r.name IN $preds")
        if not index:
            # A pot's own graph asked for claims by key: lead with the claim
            # filters, so a ``claim_key`` index is used where one exists.
            index, edge = edge, []
        # Anonymous endpoints: naming them here makes FalkorDB run the edge
        # index scan once per node of the graph.
        match = (
            f"MATCH ()-[r:RELATES_TO]->() WHERE {' AND '.join(index)} "
            "WITH r, startNode(r) AS a, endNode(r) AS b"
        )
        where.append("'Entity' IN labels(a) AND 'Entity' IN labels(b)")
        if not per_pot:
            where.append("a.group_id = $gid AND b.group_id = $gid")
    else:
        match = "MATCH (a:Entity)-[r:RELATES_TO]->(b:Entity) WITH a, r, b"

    if not filter_.include_retired:
        where.append(
            "coalesce(r.retired,false)=false AND coalesce(a.retired,false)=false "
            "AND coalesce(b.retired,false)=false"
        )
    where.extend(edge)
    for name, value, clause in (
        (
            "endpoint_label",
            filter_.endpoint_label,
            "($endpoint_label IN labels(a) OR $endpoint_label IN labels(b))",
        ),
        ("subject_label", filter_.subject_label, "$subject_label IN labels(a)"),
        ("object_label", filter_.object_label, "$object_label IN labels(b)"),
    ):
        if value is not None:
            params[name] = value
            where.append(clause)
    if filter_.allowed is not None:
        params.update(allowed_params(filter_.allowed))
        where.append(visible_cypher("r"))
    if embedding is not None:
        # A claim written without a vector, or with a legacy list, has no
        # distance; the lexical scorer still reaches it.
        where.append("typeOf(r.fact_embedding) = 'Vectorf32'")

    cypher = match + (" WHERE " + " AND ".join(where) if where else "")
    if limit is not None:
        params["limit"] = int(limit)
    if embedding is not None:
        params["embedding"] = embedding
        cypher += (
            " WITH r, vec.cosineDistance(r.fact_embedding, vecf32($embedding)) "
            f"AS score ORDER BY {_NEAREST_FIRST}"
            + (" LIMIT $limit" if limit is not None else "")
            + f" RETURN {_PROPS}, score"
        )
    else:
        cypher += f" RETURN {_PROPS}" + (" LIMIT $limit" if limit is not None else "")
    return ClaimsQuery(cypher, params)


def _edge_filters(filter_: ClaimQueryFilter, params: dict[str, Any]) -> list[str]:
    """The set filters that read claim properties only, binding their values."""
    where = []
    for name, values, clause in (
        ("claim_keys", filter_.claim_key_in, "r.claim_key IN $claim_keys"),
        (
            "record_ids",
            filter_.record_id_in,
            "coalesce(r.record_id, r.uuid) IN $record_ids",
        ),
        ("subgraphs", filter_.subgraph_in, "r.subgraph IN $subgraphs"),
        (
            "excluded_subgraphs",
            filter_.subgraph_not_in,
            "NOT (r.subgraph IN $excluded_subgraphs)",
        ),
        ("mutation_ids", filter_.mutation_id_in, "r.mutation_id IN $mutation_ids"),
        (
            "source_refs",
            # Matched ignoring case and surrounding whitespace on both sides.
            [ref.strip().lower() for ref in filter_.source_ref_in if ref.strip()],
            # Concatenating with [] wraps a legacy scalar source_refs as one
            # element before any().
            "(toLower(trim(r.source_ref)) IN $source_refs OR any(ref IN [] + "
            "coalesce(r.source_refs, []) WHERE toLower(trim(ref)) IN $source_refs))",
        ),
        ("sources", filter_.source_system_in, "r.source_system IN $sources"),
    ):
        if values:
            params[name] = list(values)
            where.append(clause)
    return where


def build_vector_query(
    filter_: ClaimQueryFilter,
    *,
    per_pot: bool,
    k: int,
    embedding: list[float],
    limit: int | None = None,
) -> ClaimsQuery:
    """The nearest ``k`` claims by the vector index, then ``filter_``.

    Endpoint-free on purpose, twice over: re-matching each hit through a
    ``(a)-[rel]->(b) WHERE id(rel) = id(r)`` pattern costs one full edge scan
    per hit, and falkordb_lite drops endpoint-resolving plans for yielded
    relationships after an RDB reload. Every filter reads claim properties
    only; the caller checks labels with one batched entity lookup.
    """
    params: dict[str, Any] = {"k": int(k), "embedding": embedding}
    where = []
    if not per_pot:
        params["gid"] = filter_.pot_id
        where.append("r.group_id = $gid")
    if not filter_.include_retired:
        where.append("coalesce(r.retired,false)=false")
    for name, values, clause in (
        ("preds", filter_.predicate_in, "r.name IN $preds"),
        ("subjects", filter_.subject_key_in, "r.subject_key IN $subjects"),
        ("objects", filter_.object_key_in, "r.object_key IN $objects"),
    ):
        if values:
            params[name] = list(values)
            where.append(clause)
    where.extend(_edge_filters(filter_, params))
    if filter_.allowed is not None:
        params.update(allowed_params(filter_.allowed))
        where.append(visible_cypher("r"))
    cypher = (
        "CALL db.idx.vector.queryRelationships('RELATES_TO', 'fact_embedding', "
        "$k, vecf32($embedding)) YIELD relationship AS r, score"
        + (" WHERE " + " AND ".join(where) if where else "")
        + f" WITH r, score ORDER BY {_NEAREST_FIRST}"
    )
    if limit is not None:
        params["limit"] = int(limit)
        cypher += " LIMIT $limit"
    return ClaimsQuery(cypher + f" RETURN {_PROPS}, score", params)


#: How many claims of a pot's own graph carry each predicate. One pass over
#: the graph's claims, whichever indexes it has.
PREDICATE_COUNTS_CYPHER = (
    "MATCH ()-[r:RELATES_TO]->() RETURN r.name AS name, count(r) AS n"
)


def one_pot_per_graph(graph: Any | None, graph_provider: Any | None) -> bool:
    """Whether each graph a reader opens holds exactly one pot.

    The engine's provider opens one graph per pot, so its reads need no pot
    filter. An injected graph, or a plain callable that may hand out one graph
    for several pots, keeps the filter.
    """
    return graph is None and (
        graph_provider is None or isinstance(graph_provider, FalkorDBGraphProvider)
    )


def scoped_entity_cypher(cypher: str, *, per_pot: bool) -> str:
    """An entity lookup template, without its pot filter when the graph is the pot."""
    if not per_pot:
        return cypher
    for scoped in ("(e:Entity {group_id: $gid})", "(e:Entity {group_id:$gid})"):
        cypher = cypher.replace(scoped, "(e:Entity)")
    return cypher


__all__ = [
    "ClaimsQuery",
    "build_claims_query",
    "build_vector_query",
    "one_pot_per_graph",
    "PREDICATE_COUNTS_CYPHER",
    "scoped_entity_cypher",
]
