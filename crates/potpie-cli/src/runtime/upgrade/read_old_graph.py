"""Write what an old Potpie graph holds as one JSON document (UPG-3).

`potpie setup` runs this with the Python environment of the release that wrote
the graph, on a copy of its files:

    python -I - falkordb-lite <file> <graph name> <output>
    python -I - falkordb-server <url> <graph name> <output>
    python -I - ladybug <file> <output>

It uses the database packages only, and nothing of Potpie, whose modules moved
between releases. The document has the shape of `graph.json`, with everything
that is stored: also ended and retired records.
"""

import base64
import json
import os
import sys
import zlib
from datetime import datetime
from urllib.parse import unquote

PAGE = 1000
KNOWN_LABELS = {"Entity", "PotpieRevision", "PotpieMutationReceipt"}
LADYBUG_TABLES = {
    "GraphMetadata",
    "Entity",
    "Claim",
    "CLAIM_SUBJECT",
    "CLAIM_OBJECT",
    "GraphRevision",
    "ExecutionReceipt",
    "JournalEntry",
}


def plain(value):
    """A stored value as JSON has it. Other types stop the upgrade."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {str(key): plain(one) for key, one in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(one) for one in value]
    if isinstance(value, datetime):
        return value.isoformat()
    raise TypeError(f"a value of type {type(value).__name__} cannot be kept")


def unpacked(text):
    if text.startswith("z1:"):
        return zlib.decompress(base64.b85decode(text[3:])).decode()
    return text


def decoded(props):
    """Undo how a snapshot import stored values that FalkorDB cannot hold."""
    props = plain(props)
    props.pop("__potpie_snapshot_claim_fields_v2", None)
    markers = json.loads(props.pop("__potpie_snapshot_properties_v2", None) or "{}")
    for key, stored in markers.items():
        if stored is None:
            props.setdefault(key, None)
        elif props.get(key) == stored:
            props[key] = json.loads(stored)
    return props


def pages(graph, match, fields):
    """Every row of a match, in the order of the internal IDs."""
    after = -1
    while True:
        query = (
            f"MATCH {match} WHERE id(x) > $after "
            f"WITH x ORDER BY id(x) LIMIT {PAGE} RETURN id(x), {fields}"
        )
        rows = graph.ro_query(query, {"after": after}).result_set
        if not rows:
            return
        yield from (row[1:] for row in rows)
        after = rows[-1][0]


def read_falkordb_graph(graph, graph_name, wanted, out):
    """Add the records of one graph. `wanted` says which pots count. A record
    of another pot, which no pot of the release showed, is kept as it is."""

    def stray(kind, props, labels=None):
        record = {"graph": graph_name, "kind": kind, "properties": plain(props)}
        if labels is not None:
            record["labels"] = list(labels)
        out["strays"].append(record)

    for labels, props in pages(graph, "(x:Entity)", "labels(x), properties(x)"):
        if not wanted(props.get("group_id")):
            stray("entity", props, labels)
            continue
        pot, key = props.pop("group_id", None), props.pop("entity_key", None)
        out["labels"].append([pot, key, [one for one in labels if one != "Entity"]])
        out["entity_properties"].append([pot, key, decoded(props)])
    for (props,) in pages(graph, "()-[x:RELATES_TO]->()", "properties(x)"):
        if not wanted(props.get("group_id")):
            stray("claim", props)
            continue
        pot = props.pop("group_id", None)
        row = decoded(props)
        row.pop("exact_text_tokens", None)
        row["predicate"] = row.pop("name", None)
        out["rows"].append({"pot_id": pot, "native": True, **row})
    for (props,) in pages(graph, "(x:PotpieRevision)", "properties(x)"):
        pot = props.get("pot_id")
        if not wanted(pot):
            stray("revision", props)
            continue
        if pot in out["graph_revisions"]:
            out["partial"].append(f"a second revision node of the pot {pot}")
        out["graph_revisions"][pot] = max(
            props.get("version"), out["graph_revisions"].get(pot, 0)
        )
        if props.get("journal"):
            out["journals"].append(pot)
    for (props,) in pages(graph, "(x:PotpieMutationReceipt)", "properties(x)"):
        pot = props.get("pot_id")
        if not wanted(pot):
            stray("receipt", props)
            continue
        out["mutation_receipts"].append(
            {
                "pot_id": pot,
                "mutation_id": props.get("mutation_id"),
                "batch_fingerprint": props.get("fingerprint"),
                "counts": [
                    props.get(name)
                    for name in ("entities", "edges", "deletes", "invalidations")
                ],
                "result": json.loads(unpacked(props.get("payload") or "{}")),
                # Everything else that the receipt had, which the new one cannot hold.
                "properties": {
                    key: value
                    for key, value in plain(props).items()
                    if key != "payload"
                },
            }
        )
    # No release makes others, but somebody else can have.
    for query, known in (
        ("MATCH (x) RETURN labels(x), count(x)", KNOWN_LABELS),
        ("MATCH ()-[x]->() RETURN [type(x)], count(x)", {"RELATES_TO"}),
    ):
        for kinds, count in graph.ro_query(query).result_set:
            if not known & set(kinds):
                what = ":".join(kinds) or "no label"
                out["partial"].append(
                    f"{count} records of an unknown kind ({what}) in the graph {graph_name}"
                )


def read_falkordb(database, client, base):
    out = {
        "schema_version": 1,
        "rows": [],
        "labels": [],
        "entity_properties": [],
        "graph_revisions": {},
        "mutation_receipts": [],
        "journals": [],
        "strays": [],
        "others": [],
        "partial": [],
    }
    names = {
        one.decode() if isinstance(one, bytes) else one
        for one in client.execute_command("GRAPH.LIST")
    }
    own = {
        unquote(name[len(base) + 1 :]): name
        for name in names
        if name.startswith(f"{base}:")
    }
    for pot, name in sorted(own.items()):
        read_falkordb_graph(
            database.select_graph(name), name, lambda one, pot=pot: one == pot, out
        )
    if base in names:
        # A pot that has its own graph left this one. What is still here of it
        # is what it had then.
        moved = {
            one.decode() if isinstance(one, bytes) else one
            for one in client.smembers(f"{base}.adopted")
        } | set(own)
        read_falkordb_graph(
            database.select_graph(base),
            base,
            lambda one: isinstance(one, str) and one not in moved,
            out,
        )
    # Another name in the settings makes another graph in the same database.
    for name in sorted(names - {base} - set(own.values())):
        count = database.select_graph(name).ro_query("MATCH (x) RETURN count(x)")
        if count.result_set[0][0]:
            out["others"].append(name)
    return out


def read_falkordb_lite(path, base):
    from redislite.falkordb_client import FalkorDB

    # The copy has an append-only log if the release kept one, and that log is
    # then newer than the file.
    config = {}
    if os.path.isdir(os.path.join(os.path.dirname(path), "appendonlydir")):
        config = {"appendonly": "yes"}
    database = FalkorDB(path, serverconfig=config)
    try:
        return read_falkordb(database, database.client, base)
    finally:
        database.client.shutdown(nosave=True)


def read_falkordb_server(url, base):
    from falkordb import FalkorDB

    database = FalkorDB.from_url(url)
    return read_falkordb(database, database.connection, base)


def read_ladybug(path):
    import ladybug

    connection = ladybug.Connection(ladybug.Database(path, read_only=True))

    def rows(query):
        result = connection.execute(query)
        names = result.get_column_names()
        return [dict(zip(names, row)) for row in result.get_all()]

    version = rows("MATCH (m:GraphMetadata) RETURN m.key AS key, m.version AS version")
    if version != [{"key": "schema", "version": 1}]:
        raise ValueError(f"unknown Ladybug schema: {version}")
    tables = {one["name"] for one in rows("CALL show_tables() RETURN name")}
    entities = [one["e"] for one in rows("MATCH (e:Entity) RETURN e")]
    claims = [one["c"] for one in rows("MATCH (c:Claim) RETURN c ORDER BY c.row_order")]
    out_rows = []
    for claim in claims:
        meta = json.loads(claim["metadata"])
        row = {name: plain(claim.get(name)) for name in meta["present"]}
        out_rows.append({**row, **meta["extra"]})
    revisions = rows("MATCH (r:GraphRevision) RETURN r.pot_id AS pot, r.version AS at")
    receipts = rows("MATCH (r:ExecutionReceipt) RETURN r.payload AS payload")
    journal = rows("MATCH (j:JournalEntry) RETURN DISTINCT j.pot_id AS pot")
    return {
        "schema_version": 1,
        "rows": out_rows,
        "labels": [
            [one["pot_id"], one["entity_key"], one["labels"]]
            for one in entities
            if one["labels_present"]
        ],
        "entity_properties": [
            [one["pot_id"], one["entity_key"], json.loads(one["properties"])]
            for one in entities
            if one["properties_present"]
        ],
        "graph_revisions": {one["pot"]: one["at"] for one in revisions},
        "mutation_receipts": [json.loads(one["payload"]) for one in receipts],
        "journals": [one["pot"] for one in journal],
        "partial": [
            f"the table {name} of the Ladybug graph, which no release makes"
            for name in sorted(tables - LADYBUG_TABLES)
        ],
    }


READERS = {
    "falkordb-lite": read_falkordb_lite,
    "falkordb-server": read_falkordb_server,
    "ladybug": read_ladybug,
}


def main():
    kind, *arguments, output = sys.argv[1:]
    document = READERS[kind](*arguments)
    with open(output, "w", encoding="utf-8") as stream:
        json.dump(document, stream, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())


main()
