"""Cypher that the FalkorDB writer runs for the Potpie canonical graph.

Rebuild plan P0 (Position B): every claim is one ``:RELATES_TO`` edge
between entities keyed by deterministic ``(group_id, entity_key)``. The
edge carries the predicate (``name``), bitemporal validity
(``valid_at`` / ``invalid_at`` for event time, ``created_at`` /
``expired_at`` for system time), V1.5 claim metadata (``truth``,
``source_refs``, ``claim_key``), and the natural-language fact text the agent
reads + the vector index embeds.

Position B's MERGE key includes ``source_ref`` so two distinct sources
making the same claim land as two corroborating edges, and a re-scan of
the same source updates its edge idempotently in place.

POC reference: ``pocs/position_b/poc.py`` validates this shape end-to-end
including supersession (T6), point-in-time queries (T4), corroboration
(T3), and native-vector semantic search (T9).
"""

from __future__ import annotations

from potpie_context_engine.core.claim_preparation import (
    stable_source_ref as _stable_source_ref,  # noqa: F401 - compatibility export
)

import json
import logging
import re
from datetime import date, datetime, time, timezone
from collections.abc import Iterable
from typing import Any

from potpie_context_engine.core.definition import (
    DEFAULT_GRAPH_DEFINITION,
    GraphDefinition,
)
from potpie_context_engine.core.graph_mutations import (
    EdgeDelete,
    EdgeUpsert,
    EntityUpsert,
    InvalidationOp,
    ProvenanceRef,
)
from potpie_context_engine.core.entity_canonicalization import coherent_entity_labels
from potpie_context_engine.core.graph_entity_summary import compact_entity_summary
from potpie_context_engine.domain.retrieval_card import build_retrieval_card

logger = logging.getLogger(__name__)


# Property keys on EdgeUpsert.properties that map to first-class edge
# properties on the :RELATES_TO edge. Anything not in this set falls
# through to the catch-all property bag the writer also sets so the
# ontology layer can keep its own keys (e.g. environment, code_scope).
_RESERVED_EDGE_PROPERTY_KEYS: frozenset[str] = frozenset(
    {
        "source_system",
        "source_ref",
        "evidence_strength",
        "fact",
        "fact_embedding",
        "confidence",
        "valid_at",
    }
)

# Properties that mark an edge dead. Re-asserting a claim must clear *all* of
# them, not just ``invalid_at``: a row revived with a stale
# ``superseded_by_object`` still reads live everywhere but explains itself as
# superseded, and ``expired_at`` left set makes system-time queries disagree
# with event-time ones. Written as one Cypher fragment so the assert path and
# the SUPERSEDES path cannot drift apart.
_REVIVE_CLAUSE = """
                    r.invalid_at = null,
                    r.expired_at = null,
                    r.invalidation_reason = null,
                    r.invalidated_by = null,
                    r.superseded_by_object = null,
                    r.supersession_reason = null,
                    r.deleted_by = null"""


def _conditional_revive_clause(*, alias: str, preserve_param: str) -> str:
    """Preserve invalidation lifecycle for metadata-only evidence markers."""
    preserve = f"${preserve_param} AND {alias}.invalid_at IS NOT NULL"
    fields = (
        "invalid_at",
        "expired_at",
        "invalidation_reason",
        "invalidated_by",
        "superseded_by_object",
        "supersession_reason",
        "deleted_by",
    )
    return ",\n                    ".join(
        f"{alias}.{field} = CASE WHEN {preserve} THEN {alias}.{field} ELSE null END"
        for field in fields
    )


_POT_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_PREDICATE_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")
_LABEL_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")


def _require_valid_pot_id(pot_id: str) -> None:
    """Fail closed on a malformed partition key at the write boundary.

    Parameter binding already prevents Cypher injection, but an empty /
    whitespace ``pot_id`` reaching a MERGE would act as a *shared*
    partition. Validate here so persistence does not depend solely on the
    upstream policy layer (security review M-3).
    """
    if not isinstance(pot_id, str) or not _POT_ID_RE.match(pot_id):
        raise ValueError(f"invalid pot_id for graph write: {pot_id!r}")


def _utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


def _is_valid_predicate(
    name: str, *, definition: GraphDefinition = DEFAULT_GRAPH_DEFINITION
) -> bool:
    """Predicate names are interpolated only into ``e.name = ...`` (parameterized);
    still require the canonical-vocab membership to bound surface area.
    """
    if not isinstance(name, str) or not _PREDICATE_RE.match(name):
        return False
    from potpie_context_engine.core.ontology import SYSTEM_EDGE_TYPES

    return name in definition.edge_types or name in SYSTEM_EDGE_TYPES


def _clean_entity_text(value: Any) -> str:
    """One-line-normalize an authored display field; '' when absent."""
    if value is None:
        return ""
    text = value if isinstance(value, str) else str(value)
    return " ".join(text.strip().split())


def _render_fact(
    *,
    predicate: str,
    from_key: str,
    to_key: str,
    extra: dict[str, Any] | None = None,
) -> str:
    """Produce a deterministic, agent-readable text representation of the claim.

    P0 ships a simple template; future phases (P7 ranking, P8 envelope)
    may swap in richer per-predicate renderers without touching writers.
    """
    if extra and isinstance(extra.get("fact"), str) and extra["fact"]:
        return extra["fact"]
    return f"{from_key} {predicate} {to_key}"


def embed_claim_cards(
    embedder: Any | None, cards: Iterable[str | None], cache: dict[str, Any]
) -> dict[str, Any]:
    """Embed the cards ``cache`` lacks in one model call, and return ``cache``.

    Best-effort like every claim embedding: a card whose embedding fails stays
    out of the cache and its claim is written without a vector.
    """
    missing = [card for card in dict.fromkeys(cards) if card and card not in cache]
    if embedder is None or not missing:
        return cache
    try:
        vectors = list(embedder.embed_many(missing))
        if len(vectors) != len(missing):
            raise ValueError(f"{len(vectors)} vectors for {len(missing)} cards")
        # Cached only once the whole batch is known to line up.
        cache.update(zip(missing, vectors))
    except Exception as exc:  # noqa: BLE001
        logger.debug("batched claim embedding failed, embedding singly: %s", exc)
        for card in missing:
            try:
                cache[card] = embedder.embed(card)
            except Exception as single:  # noqa: BLE001
                logger.warning("claim embedding skipped: %s", single)
    return cache


def claim_embedding_card(
    *, predicate: str, from_key: str, to_key: str, edge_props: dict[str, Any]
) -> str | None:
    """The text a claim is embedded from."""
    return build_retrieval_card(
        description=edge_props.get("description")
        if isinstance(edge_props.get("description"), str)
        else None,
        fact=edge_props.get("fact")
        if isinstance(edge_props.get("fact"), str)
        else None,
        subject_key=from_key,
        predicate=predicate,
        object_key=to_key,
        scope=edge_props.get("code_scope")
        if isinstance(edge_props.get("code_scope"), dict)
        else None,
    )


def _embedding_props(
    *,
    embedder: Any | None,
    predicate: str,
    from_key: str,
    to_key: str,
    edge_props: dict[str, Any],
    vectors: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build embedding properties for a claim edge, if an embedder is wired.

    ``vectors`` holds embeddings already computed by :func:`embed_claim_cards`;
    a card missing from it gets no embedding.
    """
    if embedder is None:
        return {}
    card = claim_embedding_card(
        predicate=predicate, from_key=from_key, to_key=to_key, edge_props=edge_props
    )
    if not card:
        return {}
    if vectors is not None:
        embedding = vectors.get(card)
        if embedding is None:
            return {}
    else:
        # Embeddings are best-effort enrichment: a model/runtime error must not
        # abort the structural edge write. Degrade to no embedding props and
        # persist anyway.
        try:
            embedding = embedder.embed(card)
        except Exception as exc:  # noqa: BLE001
            logger.warning("claim embedding skipped: %s", exc)
            return {}
    return {
        "fact_embedding": [float(x) for x in embedding],
        "embedding_model": getattr(embedder, "name", "unknown"),
        "embedding_dim": int(getattr(embedder, "dimensions", len(embedding))),
    }


# Temporal values pass through for the driver to encode.
_TEMPORAL_TYPES = (datetime, date, time)


def _graph_safe_value(value: Any) -> Any:
    """Coerce one property value to a type a graph property can hold.

    Node and edge properties take primitives (``bool``/``int``/``float``/
    ``str``), temporals, and homogeneous arrays of primitives, but not maps or
    arrays of maps. Claim metadata carries structured values (``evidence`` as a
    list of dicts, ``created_by`` and ``code_scope`` as dicts), so those are
    JSON-encoded and readers that need the structure parse them back. Flat
    arrays (``source_refs``, ``identity_key``) stay native arrays.
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, _TEMPORAL_TYPES):
        return value
    if isinstance(value, (list, tuple)):
        # Only a list of one primitive type stays a native array; nulls, maps,
        # and mixed types ([1, "x"], [True, 1]) are JSON-encoded instead. bool
        # is a subclass of int, so it is classified separately.
        if all(isinstance(v, (bool, int, float, str)) for v in value):
            kinds = {bool if isinstance(v, bool) else type(v) for v in value}
            if len(kinds) <= 1:  # empty or single-type
                return list(value)
        return json.dumps(list(value), default=str, sort_keys=True)
    if isinstance(value, dict):
        return json.dumps(value, default=str, sort_keys=True)
    # Unknown type: stringify defensively rather than letting the driver raise.
    return str(value)


def _coerce_props(props: dict[str, Any]) -> dict[str, Any]:
    """Make every value in a property bag storable (see :func:`_graph_safe_value`)."""
    return {k: _graph_safe_value(v) for k, v in props.items()}


def _split_edge_properties(
    raw: dict[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Partition ``EdgeUpsert.properties`` into (reserved, extras).

    Reserved keys become first-class edge properties on the ``:RELATES_TO``
    edge; extras are merged in alongside so the ontology can layer
    environment / code_scope / lifecycle_status etc. without writer
    changes.
    """
    reserved: dict[str, Any] = {}
    extras: dict[str, Any] = {}
    for k, v in (raw or {}).items():
        if k in _RESERVED_EDGE_PROPERTY_KEYS:
            reserved[k] = v
        else:
            extras[k] = v
    return reserved, extras


# ----------------------------------------------------------------------
# Entity writes
# ----------------------------------------------------------------------


# A node that holds a key but lost its Entity label. The MATCH has no label, so
# no index serves it: this costs a scan of every node in the graph per batch.
_UNLABELED_KEY_OWNERS = (
    "MATCH (e) WHERE e.group_id = $gid AND e.entity_key IN $keys "
    "AND NOT e:Entity RETURN count(e) AS cnt"
)


async def _refuse_unlabeled_keys(session: Any, pot_id: str, keys: list[str]) -> None:
    """Refuse keys a node without the Entity label holds.

    The upsert MERGEs on the Entity label, so it would create a second node for
    such a key. The atomic write path refuses the same case.
    """
    if not keys:
        return
    result = await session.run(_UNLABELED_KEY_OWNERS, gid=pot_id, keys=keys)
    record = await result.single()
    await result.consume()
    if record is not None and int(record["cnt"]):
        raise ValueError(
            "invalid stored entity: existing entity is missing its Entity label"
        )


async def upsert_entities_async(
    driver: Any,
    pot_id: str,
    items: list[EntityUpsert],
    provenance: ProvenanceRef,
    *,
    definition: GraphDefinition = DEFAULT_GRAPH_DEFINITION,
) -> int:
    _require_valid_pot_id(pot_id)
    if not items:
        return 0
    count = 0
    prov_props = provenance.to_properties()
    async with driver.session() as session:
        await _refuse_unlabeled_keys(
            session,
            pot_id,
            sorted({item.entity_key for item in items if not item.preserve_labels}),
        )
        for item in items:
            if item.preserve_labels:
                result = await session.run(
                    "MATCH (e:Entity {group_id:$gid,entity_key:$key}) SET e += $props RETURN count(e) AS cnt",
                    gid=pot_id,
                    key=item.entity_key,
                    props=_coerce_props(
                        {
                            **item.properties,
                            **prov_props,
                            "group_id": pot_id,
                            "entity_key": item.entity_key,
                        }
                    ),
                )
                record = await result.single()
                await result.consume()
                if record is None or int(record["cnt"]) != 1:
                    from potpie_context_engine.core.claim_lifecycle import (
                        ClaimLifecycleConflict,
                    )

                    raise ClaimLifecycleConflict(
                        "entity projection target is missing or ambiguous"
                    )
                count += 1
                continue
            labels = coherent_entity_labels(
                item.entity_key,
                item.labels,
                entity_types=definition.entity_types,
            )
            props = dict(item.properties)
            # Authored display/retrieval fields overwrite; key-derived
            # fallbacks only fill nodes that have no value yet, so a bare
            # re-reference (key + type only) never clobbers an authored
            # summary/description already stored on the node.
            authored_name = _clean_entity_text(props.pop("name", None))
            authored_summary = compact_entity_summary(
                props.pop("summary", None),
                props.get("description"),
                props.get("title"),
                authored_name,
            )
            authored_description = (
                _clean_entity_text(props.pop("description", None)) or authored_summary
            )
            props["provenance_source_event"] = provenance.source_event_id
            props.update(prov_props)
            props.update(group_id=pot_id, entity_key=item.entity_key)
            await session.run(
                "MERGE (e:Entity {group_id: $gid, entity_key: $key}) "
                "ON CREATE SET e.uuid = randomUUID(), e.created_at = timestamp() "
                "SET e += $props "
                "SET e.name = CASE WHEN $a_name <> '' THEN $a_name "
                "WHEN coalesce(e.name, '') = '' THEN $key ELSE e.name END, "
                "e.summary = CASE WHEN $a_summary <> '' THEN $a_summary "
                "WHEN coalesce(e.summary, '') = '' THEN $key ELSE e.summary END, "
                "e.description = CASE WHEN $a_description <> '' THEN $a_description "
                "WHEN coalesce(e.description, '') = '' THEN $key ELSE e.description END",
                gid=pot_id,
                key=item.entity_key,
                props=_coerce_props(props),
                a_name=authored_name,
                a_summary=authored_summary,
                a_description=authored_description,
            )
            valid_entity_types = {
                label for label in definition.entity_types if _LABEL_RE.fullmatch(label)
            }
            wanted_labels = {label for label in labels if label in valid_entity_types}
            stale_labels = sorted(valid_entity_types - wanted_labels)
            if stale_labels:
                remove_clause = ":".join(stale_labels)
                await session.run(
                    f"MATCH (e:Entity {{group_id: $gid, entity_key: $key}}) REMOVE e:{remove_clause}",  # pyright: ignore[reportArgumentType]
                    gid=pot_id,
                    key=item.entity_key,
                )
            for lbl in sorted(wanted_labels):
                await session.run(
                    f"MATCH (e:Entity {{group_id: $gid, entity_key: $key}}) SET e:{lbl}",  # pyright: ignore[reportArgumentType]
                    gid=pot_id,
                    key=item.entity_key,
                )
            count += 1
    return count


# ----------------------------------------------------------------------
# Edge writes — Position B :RELATES_TO shape
# ----------------------------------------------------------------------


async def upsert_edges_async(
    driver: Any,
    pot_id: str,
    items: list[EdgeUpsert],
    provenance: ProvenanceRef,
    *,
    embedder: Any | None = None,
    definition: GraphDefinition = DEFAULT_GRAPH_DEFINITION,
) -> int:
    """Persist physical incarnations using the canonical lifecycle policy."""

    from .cypher_claim_writes import write_claim

    _require_valid_pot_id(pot_id)
    count = 0
    async with driver.session() as session:
        for item in items:
            if not _is_valid_predicate(item.edge_type, definition=definition):
                continue
            await write_claim(
                session,
                pot_id=pot_id,
                edge=item,
                provenance=provenance,
                definition=definition,
                embedder=embedder,
            )
            count += 1
    return count


# ----------------------------------------------------------------------
# Edge deletes — soft-delete via invalid_at, per P0 audit-preserving model
# ----------------------------------------------------------------------


async def delete_edges_async(
    driver: Any,
    pot_id: str,
    items: list[EdgeDelete],
    provenance: ProvenanceRef,
    *,
    definition: GraphDefinition = DEFAULT_GRAPH_DEFINITION,
) -> int:
    from .cypher_claim_writes import close_claims

    _require_valid_pot_id(pot_id)
    anchor = provenance.graph_updated_at or _utc_now()
    count = 0
    async with driver.session() as session:
        for item in items:
            count += await close_claims(
                session,
                pot_id=pot_id,
                closures=item.closures,
                properties={
                    "expired_at": anchor.isoformat(),
                    "deleted_by": provenance.source_event_id,
                    "last_mutation_id": provenance.mutation_id,
                },
            )
    return count


async def apply_invalidations_async(
    driver: Any,
    pot_id: str,
    items: list[InvalidationOp],
    provenance: ProvenanceRef,
    *,
    definition: GraphDefinition = DEFAULT_GRAPH_DEFINITION,
) -> int:
    """Apply frozen claim intervals. Derived effects are ordinary batch writes."""
    from .cypher_claim_writes import close_claims

    _require_valid_pot_id(pot_id)
    anchor = provenance.graph_updated_at or _utc_now()
    count = 0
    async with driver.session() as session:
        for item in items:
            count += await close_claims(
                session,
                pot_id=pot_id,
                closures=item.closures,
                properties={
                    "expired_at": anchor.isoformat(),
                    "invalidation_reason": item.reason,
                    "invalidated_by": provenance.source_event_id,
                    "last_mutation_id": provenance.mutation_id,
                },
            )
    return count
