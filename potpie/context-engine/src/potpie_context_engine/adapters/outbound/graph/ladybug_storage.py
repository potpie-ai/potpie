"""Native Ladybug records for the shared local graph transaction semantics.

Identifiers, claim fields, embeddings and endpoints are native columns. JSON is
used only for open property maps and the existing closed receipt/journal codecs.
"""

from __future__ import annotations

import json
from typing import Any
from uuid import uuid4

from potpie_context_engine.core.search_profile import statement

from ._local_json_atomic import strict_json_load

CLAIM_COLUMNS = {
    **{
        name: "STRING"
        for name in (
            "pot_id",
            "predicate",
            "subject_key",
            "object_key",
            "valid_at",
            "invalid_at",
            "source_system",
            "source_ref",
            "fact",
            "claim_key",
            "subgraph",
            "truth",
            "description",
            "environment",
            "observed_at",
            "valid_until",
            "mutation_id",
            "graph_contract_version",
            "ontology_version",
            "record_id",
            "evidence_strength",
        )
    },
    "confidence": "DOUBLE",
    "fact_embedding": "DOUBLE[]",
    "source_refs": "STRING[]",
    "retired": "BOOL",
}


def encode(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def decode(value: str) -> Any:
    from io import StringIO

    return strict_json_load(StringIO(value))


def identity(*parts: Any) -> str:
    return encode(parts)


def execute(conn, query, params=None):
    result = conn.execute(query, params or {})
    try:
        if isinstance(result, list):
            raise TypeError("expected exactly one Ladybug query result")
        names = result.get_column_names()
        return [dict(zip(names, row)) for row in result.get_all()]
    finally:
        if isinstance(result, list):
            for item in result:
                item.close()
        else:
            result.close()


def ensure_schema(conn) -> None:
    claim_fields = ", ".join(f"{name} {kind}" for name, kind in CLAIM_COLUMNS.items())
    for ddl in (
        "CREATE NODE TABLE IF NOT EXISTS GraphMetadata(key STRING PRIMARY KEY, version INT64)",
        "CREATE NODE TABLE IF NOT EXISTS Entity(storage_id STRING PRIMARY KEY, pot_id STRING, entity_key STRING, labels STRING[], properties STRING, labels_present BOOL, properties_present BOOL)",
        f"CREATE NODE TABLE IF NOT EXISTS Claim(storage_id STRING PRIMARY KEY, row_order INT64, {claim_fields}, metadata STRING)",
        "CREATE REL TABLE IF NOT EXISTS CLAIM_SUBJECT(FROM Claim TO Entity)",
        "CREATE REL TABLE IF NOT EXISTS CLAIM_OBJECT(FROM Claim TO Entity)",
        "CREATE NODE TABLE IF NOT EXISTS GraphRevision(pot_id STRING PRIMARY KEY, version INT64)",
        "CREATE NODE TABLE IF NOT EXISTS ExecutionReceipt(storage_id STRING PRIMARY KEY, pot_id STRING, mutation_id STRING, payload STRING)",
        "CREATE NODE TABLE IF NOT EXISTS JournalEntry(storage_id STRING PRIMARY KEY, category STRING, pot_id STRING, ordinal INT64, payload STRING)",
    ):
        execute(conn, ddl)
    versions = execute(
        conn, "MATCH (m:GraphMetadata) RETURN m.key AS key, m.version AS version"
    )
    if not versions:
        execute(conn, "CREATE (:GraphMetadata {key: 'schema', version: 1})")
    elif versions != [{"key": "schema", "version": 1}]:
        raise ValueError("unsupported Ladybug graph schema version")


def read_payload(conn) -> dict[str, Any]:
    from potpie_context_engine.core.graph_journal import decode_journal, encode_journal

    def read(operation, query):
        # Snapshot reads span all pots. A pot-scoped trace must not count them.
        with statement("ladybug", operation, query):
            return execute(conn, query)

    entities = read(
        "snapshot_entities",
        "MATCH (e:Entity) RETURN e.pot_id AS pot_id, e.entity_key AS key, e.labels AS labels, e.properties AS properties, e.labels_present AS labels_present, e.properties_present AS properties_present ORDER BY e.pot_id, e.entity_key",
    )
    fields = ", ".join(f"c.{name} AS {name}" for name in CLAIM_COLUMNS)
    claims = read(
        "snapshot_claims",
        f"MATCH (c:Claim) RETURN {fields}, c.metadata AS metadata ORDER BY c.row_order",
    )
    rows = []
    for claim in claims:
        metadata = decode(claim.pop("metadata"))
        # Preserve absent versus null canonical fields for legacy repair.
        if (
            not isinstance(metadata, dict)
            or set(metadata) != {"present", "extra"}
            or not isinstance(metadata["present"], list)
            or not all(isinstance(name, str) for name in metadata["present"])
            or not isinstance(metadata["extra"], dict)
            or set(metadata["extra"]) & CLAIM_COLUMNS.keys()
        ):
            raise ValueError("invalid Ladybug claim metadata")
        present = metadata["present"]
        raw = {name: value for name, value in claim.items() if name in present}
        raw.update(metadata["extra"])
        rows.append(raw)
    revisions = read(
        "snapshot_revisions",
        "MATCH (r:GraphRevision) RETURN r.pot_id AS pot_id, r.version AS version",
    )
    receipts = read(
        "snapshot_receipts",
        "MATCH (r:ExecutionReceipt) RETURN r.payload AS payload ORDER BY r.storage_id",
    )
    journal = {}
    for entry in read(
        "snapshot_journal",
        "MATCH (j:JournalEntry) RETURN j.category AS category, j.pot_id AS pot_id, j.ordinal AS ordinal, j.payload AS payload ORDER BY j.ordinal",
    ):
        values = journal.setdefault(entry["category"], {})
        value = decode_journal(decode(entry["payload"]))
        if entry["ordinal"] < 0:
            values[entry["pot_id"]] = value
        else:
            values.setdefault(entry["pot_id"], []).append(value)
    return {
        "schema_version": 1,
        "format_version": "2",
        "rows": rows,
        "labels": [
            [e["pot_id"], e["key"], e["labels"]]
            for e in entities
            if e["labels_present"]
        ],
        "entity_properties": [
            [e["pot_id"], e["key"], decode(e["properties"])]
            for e in entities
            if e["properties_present"]
        ],
        "graph_revisions": {r["pot_id"]: r["version"] for r in revisions},
        "mutation_receipts": [decode(r["payload"]) for r in receipts],
        "graph_journal": encode_journal(journal),
    }


_TABLE_KEYS = {
    "Claim": "storage_id",
    "Entity": "storage_id",
    "GraphRevision": "pot_id",
    "ExecutionReceipt": "storage_id",
    "JournalEntry": "storage_id",
}


#: A write's token lives on an Entity row with no labels or properties, which
#: every reader skips. Releases before this token rewrote the Entity table on
#: every write, so their writes erase it and the next reader reloads.
_GENERATION_ID = "potpie:generation"


def read_generation(conn) -> str | None:
    """The token of the last write, or ``None`` when no current release wrote
    last and the stored graph must be reloaded."""
    rows = execute(
        conn,
        "MATCH (e:Entity {storage_id: $id}) RETURN e.properties AS token",
        {"id": _GENERATION_ID},
    )
    return rows[0]["token"] if rows else None


def write_payload(
    conn, payload: dict[str, Any], previous: dict[str, Any] | None = None
) -> None:
    """Make the stored graph equal ``payload``.

    ``previous`` is what this transaction read, so only the records that
    differ from it are written. Without it every record is replaced.
    """
    from potpie_context_engine.core.graph_journal import encode_journal

    # The caller owns one native transaction. Even full replacement is invisible
    # until its receipt, graph revision and journal commit together.
    if previous is None:
        for table in _TABLE_KEYS:
            execute(conn, f"MATCH (n:{table}) DETACH DELETE n")
        previous = {
            "rows": [],
            "labels": [],
            "entity_properties": [],
            "graph_revisions": {},
            "mutation_receipts": [],
            "graph_journal": encode_journal({}),
        }
    old, new = _records(previous), _records(payload)

    def delete(table: str, key: str) -> None:
        execute(
            conn,
            f"MATCH (n:{table} {{{_TABLE_KEYS[table]}: $key}}) DETACH DELETE n",
            {"key": key},
        )

    def create(table: str, params: dict[str, Any]) -> None:
        assignments = ", ".join(f"{name}: ${name}" for name in params)
        execute(conn, f"CREATE (:{table} {{{assignments}}})", params)

    # Claims go first: deleting one also removes its endpoint relationships.
    for table in ("Claim", "GraphRevision", "ExecutionReceipt", "JournalEntry"):
        for key, record in old[table].items():
            if new[table].get(key) != record:
                delete(table, key)
    for key in old["Entity"].keys() - new["Entity"].keys():
        delete("Entity", key)
    for key, params in new["Entity"].items():
        if key not in old["Entity"]:
            create("Entity", params)
        elif old["Entity"][key] != params:
            # Updated in place: unchanged claims keep their relationships to it.
            changes = ", ".join(
                f"e.{name} = ${name}" for name in params if name != "storage_id"
            )
            execute(
                conn,
                f"MATCH (e:Entity {{storage_id: $storage_id}}) SET {changes}",
                params,
            )
    for key, (params, endpoints) in new["Claim"].items():
        if old["Claim"].get(key) == (params, endpoints):
            continue
        create("Claim", params)
        for rel, entity in zip(("CLAIM_SUBJECT", "CLAIM_OBJECT"), endpoints):
            execute(
                conn,
                f"MATCH (c:Claim {{storage_id: $claim}}), (e:Entity {{storage_id: $entity}}) CREATE (c)-[:{rel}]->(e)",
                {"claim": key, "entity": entity},
            )
    for table in ("GraphRevision", "ExecutionReceipt", "JournalEntry"):
        for key, params in new[table].items():
            if old[table].get(key) != params:
                create(table, params)
    execute(
        conn,
        "MERGE (e:Entity {storage_id: $id}) SET e.pot_id = '', e.entity_key = '', "
        "e.labels = [], e.properties = $token, e.labels_present = false, "
        "e.properties_present = false",
        {"id": _GENERATION_ID, "token": uuid4().hex},
    )


def _records(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Each table's rows for ``payload``, keyed by primary key."""
    from potpie_context_engine.core.graph_journal import decode_journal, encode_journal

    labels = {(p, k): v for p, k, v in payload["labels"]}
    props = {(p, k): v for p, k, v in payload["entity_properties"]}
    keys = set(labels) | set(props)
    keys.update(
        (r["pot_id"], key)
        for r in payload["rows"]
        for key in (r["subject_key"], r["object_key"])
    )
    entities = {
        identity(pot_id, key): {
            "storage_id": identity(pot_id, key),
            "pot_id": pot_id,
            "entity_key": key,
            "labels": list(labels.get((pot_id, key), [])),
            "properties": encode(props.get((pot_id, key), {})),
            "labels_present": (pot_id, key) in labels,
            "properties_present": (pot_id, key) in props,
        }
        for pot_id, key in sorted(keys)
    }
    claims = {}
    for ordinal, row in enumerate(payload["rows"]):
        params = {name: row.get(name) for name in CLAIM_COLUMNS}
        # Ordinal storage identity retains duplicate/missing legacy record IDs;
        # canonical record identity is stored separately and validated by core.
        params["storage_id"] = identity(row["pot_id"], row.get("record_id"), ordinal)
        params["row_order"] = ordinal
        params["metadata"] = encode(
            {
                # Sorted, so an unchanged claim read back compares equal.
                "present": sorted(row),
                "extra": {k: v for k, v in row.items() if k not in CLAIM_COLUMNS},
            }
        )
        for name in ("fact_embedding", "source_refs"):
            if isinstance(params[name], tuple):
                params[name] = list(params[name])
        claims[params["storage_id"]] = (
            params,
            (
                identity(row["pot_id"], row["subject_key"]),
                identity(row["pot_id"], row["object_key"]),
            ),
        )
    revisions = {
        pot_id: {"pot_id": pot_id, "version": version}
        for pot_id, version in payload["graph_revisions"].items()
    }
    receipts = {
        identity(r["pot_id"], r["mutation_id"]): {
            "storage_id": identity(r["pot_id"], r["mutation_id"]),
            "pot_id": r["pot_id"],
            "mutation_id": r["mutation_id"],
            "payload": encode(r),
        }
        for r in payload["mutation_receipts"]
    }
    journal = {}
    for category, pots in decode_journal(payload["graph_journal"]).items():
        for pot_id, value in pots.items():
            entries = (
                enumerate(value) if isinstance(value, list) and value else [(-1, value)]
            )
            for ordinal, entry in entries:
                journal[identity(category, pot_id, ordinal)] = {
                    "storage_id": identity(category, pot_id, ordinal),
                    "category": category,
                    "pot_id": pot_id,
                    "ordinal": ordinal,
                    "payload": encode(encode_journal(entry)),
                }
    return {
        "Entity": entities,
        "Claim": claims,
        "GraphRevision": revisions,
        "ExecutionReceipt": receipts,
        "JournalEntry": journal,
    }
