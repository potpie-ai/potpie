"""WATCH-scoped inventory and immutable identities for current FalkorDB writes."""

from __future__ import annotations


from collections import Counter


from dataclasses import replace


from potpie_context_engine.core.record_identity import (
    StoredRecord,
    resolve_entity_identity,
    validate_alias_ownership,
)


from .falkordb_connection import prefetch
from .falkordb_journal import _read


from .native_inventory import CLAIM_INVENTORY, ENTITY_INVENTORY, inventory_record


def raw_inventory(graph, pot_id, pipe=None):
    """Return raw records paired with locators used only in this read bracket."""
    captured = []
    for kind, template, locator, names in (
        ("entity", ENTITY_INVENTORY, "id(e)", ("locator", "key", "labels", "props")),
        (
            "claim",
            CLAIM_INVENTORY,
            "id(r)",
            (
                "locator",
                "props",
                "subject_key",
                "object_key",
                "subject_pot_id",
                "object_pot_id",
                "relationship_type",
            ),
        ),
    ):
        rows = _read(graph, pipe, template.format(locator=locator), {"pot": pot_id})
        for values in rows:
            raw = dict(zip(names, values))
            captured.append(
                (
                    inventory_record(raw, pot_id=pot_id, kind=kind),
                    (kind, raw["locator"]),
                )
            )
    captured.sort(key=lambda item: (item[0].kind, item[0].key, item[0].fingerprint))
    return tuple(item[0] for item in captured), tuple(item[1] for item in captured)


_TOUCHED_ENTITIES = (
    "MATCH (e:Entity {group_id:$pot}) WHERE e.entity_key IN $keys "
    "RETURN id(e) AS locator, e.entity_key AS key, labels(e) AS labels, "
    "properties(e) AS props"
)


def touched_entities_request(plan, *, pot_id):
    """The read :func:`touched_entities` makes, or None when it makes none."""
    keys = sorted({item.entity_key for item in plan.entity_upserts})
    return (_TOUCHED_ENTITIES, {"pot": pot_id, "keys": keys}) if keys else None


def touched_entities(graph, pipe, plan, *, pot_id):
    """Raw before-images of the entities a batch upserts, and nothing else."""
    request = touched_entities_request(plan, pot_id=pot_id)
    if request is None:
        return []
    rows = _read(graph, pipe, *request)
    names = ("locator", "key", "labels", "props")
    return [
        inventory_record(dict(zip(names, values)), pot_id=pot_id, kind="entity")
        for values in rows
    ]


def touched_claims(claim_props, *, pot_id):
    """Stored records for the claims a batch read as its candidates."""
    return [
        inventory_record({"props": props}, pot_id=pot_id, kind="claim")
        for props in claim_props.values()
    ]


def pot_integrity_issues(graph, pot_id):
    """Whole-pot checks that writes no longer run, for doctor and repair.

    Writes check only the records they touch. This reads every entity, claim
    and receipt in the pot and reports duplicated entity keys or physical
    record identities, malformed or duplicated receipts, and a revision below
    its receipts.
    """
    from potpie_context_engine.core.mutation_execution import (
        MutationPersistenceError,
    )

    from .falkordb_revision import read_revision

    issues = []
    try:
        read_revision(graph, pot_id, complete=True)
    except MutationPersistenceError as exc:
        issues.append(f"receipts: {exc}")
    records, _ = raw_inventory(graph, pot_id)
    try:
        validate_alias_ownership(records)
    except ValueError as exc:
        issues.append(f"records: {exc}")
    unlabeled = sorted(
        record.key
        for record in records
        if record.kind == "entity" and "Entity" not in record.labels
    )
    if unlabeled:
        # Writes match on the Entity label, so they cannot see these nodes.
        issues.append(
            f"records: {len(unlabeled)} entities are missing their Entity label, "
            f"such as {unlabeled[0]!r}"
        )
    return tuple(issues)


# Who already owns an identity a batch supplies for a new entity. These match
# the same nodes and edges as the whole-pot inventory, and run only when a
# batch supplies identities, so ordinary writes never pay for them.
_ENTITY_OWNERS = (
    "MATCH (e) WHERE e.group_id = $pot "
    "AND (e.record_id IN $ids OR e.uuid IN $ids) RETURN count(e)"
)
_CLAIM_OWNERS = (
    "MATCH (a)-[r]->(b) "
    "WHERE (r.group_id = $pot OR a.group_id = $pot OR b.group_id = $pot) "
    "AND (r.record_id IN $ids OR r.uuid IN $ids) RETURN count(r)"
)


# No label, so no index serves this: it scans every node in the graph. It runs
# only when the node counts below show the graph holds a node writes cannot see.
_KEY_OWNERS = (
    "MATCH (e) WHERE e.group_id = $pot AND e.entity_key IN $keys RETURN count(e)"
)
# Counts FalkorDB answers from its matrices without visiting a node: every
# node, then the nodes under each label a write creates. When the labeled ones
# add up to every node, no node lacks its label and the scan above has nothing
# to find. (A node carrying two of these labels would hide one unlabeled node;
# no write creates one.)
_NODE_COUNTS = (
    "MATCH (n) RETURN count(n)",
    "MATCH (n:Entity) RETURN count(n)",
    "MATCH (n:PotpieRevision) RETURN count(n)",
    "MATCH (n:PotpieMutationReceipt) RETURN count(n)",
)


def unlabeled_key_requests(plan):
    """The counts :func:`_refuse_unlabeled_keys` reads for a batch."""
    return [(query, {}) for query in _NODE_COUNTS] if plan.entity_upserts else []


def _every_node_is_labeled(graph, pipe):
    prefetch(pipe, [(query, {}) for query in _NODE_COUNTS])
    total, *labeled = (
        rows[0][0] if (rows := _read(graph, pipe, query, {})) else 0
        for query in _NODE_COUNTS
    )
    return total == sum(labeled)


def _refuse_unlabeled_keys(graph, pipe, plan, staged, *, pot_id):
    """A new entity cannot take a key a node without the Entity label holds.

    Writes match and MERGE on the Entity label, so they would create a second
    node for that key. Only keys the Entity read did not find are looked up.
    """
    keys = sorted({item.entity_key for item in plan.entity_upserts} - staged.keys())
    if not keys or _every_node_is_labeled(graph, pipe):
        return
    if _read(graph, pipe, _KEY_OWNERS, {"pot": pot_id, "keys": keys})[0][0]:
        raise ValueError(
            "invalid stored entity: existing entity is missing its Entity label"
        )


# The same ownership check by range index, cheap enough for every new entity.
# One attribute per query: FalkorDB 6 scans instead of using a range index
# when a filter ORs two attributes.
_INDEXED_OWNERS = tuple(
    f"MATCH {pattern} WHERE {var}.{name} IN $ids AND {var}.group_id = $pot "
    f"RETURN count({var})"
    for pattern, var in (("(e:Entity)", "e"), ("()-[r:RELATES_TO]->()", "r"))
    for name in ("record_id", "uuid")
)


def _refuse_owned_identities(graph, pipe, plan, staged, *, pot_id):
    """A new entity cannot take an identity another record in the pot owns.

    Identities the batch supplies are matched under any label and edge type.
    Generated identities are checked after resolution by
    :func:`_refuse_indexed_owners`.
    """
    supplied = sorted(
        {
            value
            for item in plan.entity_upserts
            if item.entity_key not in staged
            for name in ("record_id", "uuid")
            if isinstance(value := item.properties.get(name), str) and value
        }
    )
    if not supplied:
        return
    params = {"pot": pot_id, "ids": supplied}
    prefetch(pipe, [(query, params) for query in (_ENTITY_OWNERS, _CLAIM_OWNERS)])
    for query in (_ENTITY_OWNERS, _CLAIM_OWNERS):
        if _read(graph, pipe, query, params)[0][0]:
            raise ValueError("physical identity is shared by multiple records")


def _refuse_indexed_owners(graph, pipe, plan, new_keys, *, pot_id):
    """Check every new entity's final identities, generated ones included.

    A generated identity is a uuid5 of the pot, mutation and key, so an earlier
    batch could have supplied the same value for another record.
    """
    ids = sorted(
        {
            item.properties[name]
            for item in plan.entity_upserts
            if item.entity_key in new_keys
            for name in ("record_id", "uuid")
        }
    )
    if not ids:
        return
    params = {"pot": pot_id, "ids": ids}
    prefetch(pipe, [(query, params) for query in _INDEXED_OWNERS])
    for query in _INDEXED_OWNERS:
        if _read(graph, pipe, query, params)[0][0]:
            raise ValueError("physical identity is shared by multiple records")


def prepare_entities(graph, pipe, plan, *, pot_id, mutation_id):
    """Resolve the identities of the entities a batch upserts.

    Reads only those entities; duplicated keys or identities elsewhere in the
    pot are reported by :func:`pot_integrity_issues`.
    """
    records = touched_entities(graph, pipe, plan, pot_id=pot_id)
    validate_alias_ownership(tuple(records))
    staged = {record.key: record for record in records if record.kind == "entity"}
    new_keys = {item.entity_key for item in plan.entity_upserts} - staged.keys()
    _refuse_unlabeled_keys(graph, pipe, plan, staged, pot_id=pot_id)
    _refuse_owned_identities(graph, pipe, plan, staged, pot_id=pot_id)
    counts = Counter(record.key for record in records if record.kind == "entity")
    for item in plan.entity_upserts:
        if counts[item.entity_key] > 1:
            raise ValueError("ambiguous native entity logical identity")
        old = staged.get(item.entity_key)
        item.properties = resolve_entity_identity(
            old.properties if old else None,
            item.properties,
            pot_id=pot_id,
            mutation_id=mutation_id,
            entity_key=item.entity_key,
        )
        properties = {**(old.properties if old else {}), **item.properties}
        staged[item.entity_key] = (
            replace(old, properties=properties)
            if old
            else StoredRecord(
                pot_id, "entity", item.entity_key, properties, labels=tuple(item.labels)
            )
        )
    _refuse_indexed_owners(graph, pipe, plan, new_keys, pot_id=pot_id)
    return records


def validate_final_aliases(records, plan, claim_writes, *, pot_id):
    """Check final ownership across the touched records and both aliases."""
    final = list(records)
    entities = {
        record.key: index
        for index, record in enumerate(final)
        if record.kind == "entity"
    }
    claims = {
        (record.properties.get("record_id") or record.properties.get("uuid")): index
        for index, record in enumerate(final)
        if record.kind == "claim"
    }
    for item in plan.entity_upserts:
        index = entities.get(item.entity_key)
        if index is not None:
            final[index] = replace(
                final[index], properties={**final[index].properties, **item.properties}
            )
        else:
            entities[item.entity_key] = len(final)
            final.append(
                StoredRecord(pot_id, "entity", item.entity_key, dict(item.properties))
            )
    for write in claim_writes:
        index = claims.get(write["record_id"])
        if index is not None:
            if not final[index].properties.get("record_id"):
                raise ValueError("migration_required: touched claim has no record_id")
            final[index] = replace(final[index], properties=write["props"])
        else:
            claims[write["record_id"]] = len(final)
            final.append(
                StoredRecord(
                    pot_id,
                    "claim",
                    write["props"].get("claim_key") or "",
                    write["props"],
                )
            )
    validate_alias_ownership(tuple(final))
