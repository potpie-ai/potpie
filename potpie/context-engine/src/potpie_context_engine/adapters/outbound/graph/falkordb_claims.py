"""Encode shared correction/assertion results as exact native physical writes.

Lifecycle selection, interval decisions and derived effects belong to the core
planner. Both ordinary publication and journal capture consume this one final
write set while WATCH protects its complete read bracket.
"""

from __future__ import annotations

from potpie_context_engine.core.claim_codec import claim_properties
from potpie_context_engine.core.claim_lifecycle import ClaimLifecycleConflict

from .cypher import (
    _coerce_props,
    _embedding_props,
    claim_embedding_card,
    embed_claim_cards,
)
from .claim_text_tokens import TEXT_TOKENS, claim_text_tokens
from .falkordb_connection import prefetch


def encode_native_claims(
    graph,
    pipe,
    plan,
    params,
    provenance,
    embedder,
    original,
    rows,
    *,
    embeddings=None,
    more_reads=None,
    text_tokens=False,
):
    """Validate native endpoints/identities and encode the planner's final rows.

    ``embeddings`` caches claim vectors by card across a write's attempts.
    ``more_reads`` maps the final writes to reads the caller makes next, which
    travel with this step's last read. ``text_tokens`` stores each written
    claim's exact-text tokens with it, for a pot that indexes them.
    """
    _validate_endpoints(graph, pipe, plan, params["pot"])
    writes, counts = _encode_writes(
        plan, params, provenance, embedder, original, rows, embeddings
    )
    _validate_write_identities(
        graph,
        pipe,
        params["pot"],
        writes,
        original,
        plan.entity_upserts,
        more_reads(writes) if more_reads else (),
    )
    # The vector is written by its own SET, as FalkorDB's vector type.
    native_writes = [
        {
            **item,
            "props": {
                key: value
                for key, value in item["props"].items()
                if key != "fact_embedding"
            },
            "embedding": item["props"].get("fact_embedding"),
        }
        for item in writes
    ]
    if text_tokens:
        # From the complete stored properties, after the journal captured
        # ``writes``: tokens are derived, and no part of a claim's history.
        for item in native_writes:
            item["props"][TEXT_TOKENS] = claim_text_tokens(item["props"])
    params.update(
        claim_updates=[item for item in native_writes if item["record_id"] in original],
        claim_creates=[
            item for item in native_writes if item["record_id"] not in original
        ],
        claim_writes=writes,
        claim_affected=[item["record_id"] for item in writes],
        claim_edges=counts["edges"],
        claim_deletes=counts["deletes"],
        claim_invalidations=counts["invalidations"],
    )


def _endpoint_keys(plan):
    return {
        key
        for edge in plan.edge_upserts
        for key in (edge.from_entity_key, edge.to_entity_key)
    }


def endpoint_request(plan, pot_id):
    """The read :func:`_validate_endpoints` makes, or None when it makes none."""
    keys = _endpoint_keys(plan) | {
        item.entity_key for item in plan.entity_upserts if item.preserve_labels
    }
    if not keys:
        return None
    return (
        "MATCH (e:Entity {group_id:$pot}) WHERE e.entity_key IN $keys "
        "RETURN e.entity_key,coalesce(e.retired,false)=false",
        {"pot": pot_id, "keys": sorted(keys)},
    )


def _validate_endpoints(graph, pipe, plan, pot_id):
    from .falkordb_journal import _read

    claim_keys = _endpoint_keys(plan)
    request = endpoint_request(plan, pot_id)
    if request is None:
        return
    records = _read(graph, pipe, *request)
    if len(records) != len({key for key, _ in records}):
        raise ClaimLifecycleConflict("ambiguous native claim endpoint")
    activity = dict(records)
    present = set(activity)
    for item in plan.entity_upserts:
        if item.preserve_labels and item.entity_key not in present:
            raise ClaimLifecycleConflict(
                "entity projection target is missing or ambiguous"
            )
        present.add(item.entity_key)
        if "retired" in item.properties:
            retired = item.properties["retired"]
            activity[item.entity_key] = retired is None or retired is False
        else:
            activity.setdefault(item.entity_key, True)
    if any(not activity.get(key, False) for key in claim_keys):
        raise ClaimLifecycleConflict("claim endpoint is missing or retired")


def _encode_writes(plan, params, provenance, embedder, original, rows, embeddings):
    annotations, assertions = {}, {}
    counts = {"edges": len(plan.edge_upserts), "deletes": 0, "invalidations": 0}
    for operations, count_key in (
        (plan.edge_deletes, "deletes"),
        (plan.invalidations, "invalidations"),
    ):
        for op in operations:
            for closure in op.closures:
                if closure.before == closure.after:
                    continue
                props = {"expired_at": params["now"], "last_mutation_id": params["mid"]}
                if count_key == "deletes":
                    props["deleted_by"] = params["mid"]
                else:
                    props.update(
                        invalidation_reason=op.reason,
                        invalidated_by=provenance.source_event_id,
                    )
                annotations.setdefault(closure.target.record_id, {}).update(props)
                counts[count_key] += 1
    for edge in plan.edge_upserts:
        assertions[edge.resolution.record_id] = edge
        for identity in edge.resolution.superseded_record_ids:
            annotations.setdefault(identity, {}).update(
                expired_at=params["now"], last_mutation_id=params["mid"]
            )
    by_id = {row.record_id: row for row in rows}
    # One model call embeds every asserted claim; a retry of the write finds
    # the vectors of unchanged claims in ``embeddings``.
    vectors = embed_claim_cards(
        embedder,
        (
            claim_embedding_card(
                predicate=edge.edge_type,
                from_key=edge.from_entity_key,
                to_key=edge.to_entity_key,
                edge_props=claim_properties(by_id[identity]),
            )
            for identity, edge in assertions.items()
            if embedder is not None and not edge.resolution.metadata_review
        ),
        {} if embeddings is None else embeddings,
    )
    writes = []
    for identity in sorted(annotations.keys() | assertions.keys()):
        row = by_id[identity]
        props = dict(
            original.get(identity, {"uuid": identity, "created_at": params["now"]})
        )
        edge = assertions.get(identity)
        if edge is not None and not edge.resolution.metadata_review:
            props.update(
                {
                    key: value
                    for key, value in edge.properties.items()
                    if key not in {"uuid", "created_at"}
                }
            )
            props.update(
                _embedding_props(
                    embedder=embedder,
                    predicate=edge.edge_type,
                    from_key=edge.from_entity_key,
                    to_key=edge.to_entity_key,
                    edge_props=claim_properties(row),
                    vectors=vectors,
                )
            )
        props.update(claim_properties(row))
        # Derived from the properties above: neither the tokens stored with
        # the claim this write replaces nor a property a caller sets.
        props.pop(TEXT_TOKENS, None)
        if edge is not None and not edge.resolution.metadata_review:
            props["provenance_source_event"] = provenance.source_event_id
        props.update(annotations.get(identity, {}))
        if edge is not None:
            props["last_mutation_id"] = params["mid"]
        writes.append(
            {
                "record_id": identity,
                "source": row.subject_key,
                "target": row.object_key,
                "props": _coerce_props(props),
            }
        )
    return writes, counts


# One branch per attribute: FalkorDB 6 scans the whole pot when a filter ORs
# two attributes. A record found by two branches is returned twice.
_CLAIM_ALIASES = " UNION ALL ".join(
    "MATCH ()-[r:RELATES_TO {group_id:$pot}]->() "
    f"WHERE r.{name} IN $identities "
    # Collected, so read_whole can tell a whole reply.
    "RETURN collect([id(r),r.record_id,r.uuid]) AS rows"
    for name in ("record_id", "uuid")
)
_ENTITY_ALIASES = " UNION ALL ".join(
    f"MATCH (e:Entity {{group_id:$pot}}) WHERE e.{name} IN ${values} "
    "RETURN collect([id(e),e.entity_key,properties(e)]) AS rows"
    for name, values in (
        ("record_id", "identities"),
        ("uuid", "identities"),
        ("entity_key", "keys"),
    )
)


def _validate_write_identities(
    graph, pipe, pot_id, writes, existing, entity_upserts, more_reads=()
):
    """Validate claim cardinality and separation from final staged entities."""
    if not writes:
        prefetch(pipe, more_reads)
        return
    from .falkordb_journal import read_whole

    identities = [item["record_id"] for item in writes]
    params = {"pot": pot_id, "identities": identities}
    entity_params = {
        **params,
        "keys": list({item.entity_key for item in entity_upserts}),
    }
    prefetch(
        pipe,
        [(_CLAIM_ALIASES, params), (_ENTITY_ALIASES, entity_params), *more_reads],
    )
    # A record can own an identity through its uuid alias while keeping a
    # different record_id, so both aliases are matched and compared.
    rows = read_whole(graph, pipe, _CLAIM_ALIASES, params)
    owners: dict[str, set[int]] = {}
    for locator, *aliases in rows:
        for alias in aliases:
            owners.setdefault(alias, set()).add(locator)
    if any(
        len(owners.get(identity, ())) != int(identity in existing)
        for identity in identities
    ):
        raise ClaimLifecycleConflict(
            "missing or ambiguous native claim record identity"
        )
    entity_rows = read_whole(graph, pipe, _ENTITY_ALIASES, entity_params)
    staged = list(
        {locator: (key, dict(props)) for locator, key, props in entity_rows}.values()
    )
    for item in entity_upserts:
        matched = [props for key, props in staged if key == item.entity_key]
        if matched:
            for props in matched:
                props.update(item.properties)
        else:
            staged.append((item.entity_key, dict(item.properties)))
    if any(
        props.get(name) in identities
        for _, props in staged
        for name in ("record_id", "uuid")
    ):
        raise ClaimLifecycleConflict(
            "claim incarnation collides with an entity identity"
        )


CLAIM_COUNT_MISMATCH = "Division by zero"
"""FalkorDB's error for the guard below; only a runtime error rolls back the
claim writes before it, where a filtering WHERE would keep them unreceipted."""


def publication_clauses():
    """Physical identity writes; no lifecycle selection occurs inside Cypher.

    The last clause aborts the whole query unless every planned claim update
    matched exactly one edge and every planned create found both endpoints.
    """
    clauses = [
        "CALL { WITH v UNWIND $claim_updates AS item WITH item, item.record_id AS rid "
        "MATCH ()-[r:RELATES_TO {group_id:$pot}]->() "
        # By range index. Every claim updated here has a record_id: a batch
        # that touches one without is refused before it is published.
        "WHERE r.record_id=rid SET r+=item.props "
        "FOREACH (_ IN CASE WHEN item.embedding IS NULL THEN [] ELSE [1] END | SET r.fact_embedding=vecf32(item.embedding)) "
        "RETURN count(r) AS updated_claims }",
        "CALL { WITH v UNWIND $claim_creates AS item "
        "WITH item, item.source AS src, item.target AS dst "
        "MATCH (a:Entity {group_id:$pot,entity_key:src}), (b:Entity {group_id:$pot,entity_key:dst}) "
        "CREATE (a)-[r:RELATES_TO]->(b) "
        "SET r+=item.props "
        "FOREACH (_ IN CASE WHEN item.embedding IS NULL THEN [] ELSE [1] END | SET r.fact_embedding=vecf32(item.embedding)) "
        "RETURN count(r) AS created_claims }",
        "CALL { WITH updated_claims, created_claims RETURN 1/CASE WHEN "
        "updated_claims=size($claim_updates) AND created_claims=size($claim_creates) "
        "THEN 1 ELSE 0 END AS claim_count_guard }",
    ]
    return clauses
