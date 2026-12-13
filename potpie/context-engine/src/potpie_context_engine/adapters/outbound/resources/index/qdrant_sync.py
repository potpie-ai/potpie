"""Durable SQLite bookkeeping for the Qdrant vector projection.

SQLite remains authoritative. Point identities survive retries; deleting a window
atomically records its remote tombstone. Network writes run under the same SQLite
writer transaction as their acknowledgements, preventing an older writer from
resurrecting a point after another process has removed it. Retired identities
remain recorded after deletion acknowledgement: a timed-out remote request can
finish late, so query validation must continue to recognize and reject it.
"""

from __future__ import annotations

import hashlib
import math
import sqlite3
import uuid
from array import array
from collections import defaultdict
from contextlib import contextmanager
from typing import Any, Iterator, Sequence

from .qdrant_store import QdrantError
from .sqlite_fts import read_rows, write_rows

EMBEDDED = "embedded"
"""The destination of embedded Qdrant Edge; a service is named by its URL."""

_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS qdrant_windows(
        window_id INTEGER PRIMARY KEY REFERENCES windows(id) ON DELETE CASCADE,
        token TEXT NOT NULL, skipped_collection TEXT)""",
    """CREATE TABLE IF NOT EXISTS qdrant_points(
        window_id INTEGER NOT NULL REFERENCES windows(id) ON DELETE CASCADE,
        collection TEXT NOT NULL, point_id TEXT NOT NULL UNIQUE,
        pot_id TEXT NOT NULL, embedding BLOB NOT NULL, synced INTEGER NOT NULL DEFAULT 0,
        PRIMARY KEY(window_id, collection))""",
    """CREATE INDEX IF NOT EXISTS qdrant_pending
        ON qdrant_points(collection, pot_id) WHERE synced=0""",
    # Every search counts a pot's points and tombstones to bound its paging.
    # Unindexed, that count reads every stored vector in the database.
    """CREATE INDEX IF NOT EXISTS qdrant_points_state
        ON qdrant_points(collection, pot_id, synced)""",
    """CREATE TABLE IF NOT EXISTS qdrant_deletes(
        point_id TEXT PRIMARY KEY, collection TEXT NOT NULL, pot_id TEXT NOT NULL,
        completed INTEGER NOT NULL DEFAULT 0)""",
    """CREATE INDEX IF NOT EXISTS qdrant_deletes_pot
        ON qdrant_deletes(collection, pot_id)""",
    # The store each collection was published to. A tombstone can only be
    # acknowledged by the store that holds its vector.
    """CREATE TABLE IF NOT EXISTS qdrant_collections(
        collection TEXT PRIMARY KEY, destination TEXT NOT NULL)""",
    """CREATE TRIGGER IF NOT EXISTS qdrant_window_insert AFTER INSERT ON windows
        BEGIN INSERT INTO qdrant_windows(window_id,token)
        VALUES(NEW.id,lower(hex(randomblob(16)))); END""",
    """CREATE TRIGGER IF NOT EXISTS qdrant_point_delete AFTER DELETE ON qdrant_points
        BEGIN INSERT OR IGNORE INTO qdrant_deletes(point_id,collection,pot_id)
        VALUES(OLD.point_id,OLD.collection,OLD.pot_id); END""",
    """CREATE TRIGGER IF NOT EXISTS qdrant_vector_change
        AFTER UPDATE OF embedding,embedder,dimensions ON windows
        WHEN OLD.embedding IS NOT NEW.embedding OR OLD.embedder IS NOT NEW.embedder
            OR OLD.dimensions IS NOT NEW.dimensions
        BEGIN DELETE FROM qdrant_points WHERE window_id=OLD.id; END""",
    """CREATE TRIGGER IF NOT EXISTS qdrant_skipped_vector_change
        AFTER UPDATE OF embedding,embedder,dimensions ON windows
        WHEN OLD.embedding IS NOT NEW.embedding OR OLD.embedder IS NOT NEW.embedder
            OR OLD.dimensions IS NOT NEW.dimensions
        BEGIN UPDATE qdrant_windows SET skipped_collection=NULL
            WHERE window_id=NEW.id; END""",
)


@contextmanager
def write_transaction(conn: sqlite3.Connection) -> Iterator[None]:
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield
        conn.commit()
    except BaseException:
        conn.rollback()
        raise


def initialize(conn: sqlite3.Connection) -> str:
    """Install triggers before model reconciliation can invalidate old vectors."""
    with write_transaction(conn):
        for sql in _SCHEMA:
            conn.execute(sql)
        if "skipped_collection" not in {
            row[1] for row in conn.execute("PRAGMA table_info(qdrant_windows)")
        }:
            raise sqlite3.DatabaseError("unsupported Qdrant window schema")
        if "completed" not in {
            row[1] for row in conn.execute("PRAGMA table_info(qdrant_deletes)")
        }:
            raise sqlite3.DatabaseError("unsupported Qdrant deletion schema")
        # After the column checks, so an old schema reports itself as one.
        conn.execute(
            "CREATE INDEX IF NOT EXISTS qdrant_windows_skipped "
            "ON qdrant_windows(skipped_collection) "
            "WHERE skipped_collection IS NOT NULL"
        )
        conn.execute(
            "INSERT OR IGNORE INTO qdrant_windows(window_id,token) "
            "SELECT id,lower(hex(randomblob(16))) FROM windows"
        )
        conn.execute(
            "INSERT OR IGNORE INTO meta(key,value) VALUES('qdrant_namespace',?)",
            (uuid.uuid4().hex,),
        )
        namespace = conn.execute(
            "SELECT value FROM meta WHERE key='qdrant_namespace'"
        ).fetchone()[0]
    return str(namespace)


def collection_name(
    namespace: str, model: str, dimensions: int, destination: str
) -> str:
    """Name the collection, and the key its publication state is tracked under.

    ``destination`` is part of the identity because ``qdrant_points.synced``
    records what one store confirmed. Switching between embedded Qdrant and a
    service, or between services, must not count points the other store
    received; a separate key makes each destination republish what it lacks
    from cached embeddings.
    """
    digest = hashlib.sha256(
        f"{model}\0{dimensions}\0{destination}".encode()
    ).hexdigest()[:16]
    return f"potpie_resources_{namespace}_{digest}"


def _owned_by(destination: str) -> tuple[str, list[Any]]:
    """Restrict ``qdrant_deletes`` to collections held by ``destination``.

    Collections recorded before destinations were tracked could only live in a
    service, so any service destination takes them.
    """
    clause = (
        "collection IN (SELECT collection FROM qdrant_collections WHERE destination=?)"
    )
    if destination != EMBEDDED:
        clause += " OR collection NOT IN (SELECT collection FROM qdrant_collections)"
    return f"({clause})", [destination]


def pack_vector(values: Sequence[float]) -> bytes:
    """Keep the existing SQLite float32 representation for offline recovery."""
    try:
        return array("f", values).tobytes()
    except TypeError:
        # Not plain numbers (or not a sequence ``array`` reads): convert each.
        return array("f", [float(value) for value in values]).tobytes()


def unpack_vector(blob: bytes, dimensions: int) -> list[float]:
    vector = array("f")
    try:
        vector.frombytes(blob)
    except (ValueError, TypeError):
        raise QdrantError("stored embedding has an invalid float32 encoding") from None
    # One infinity or NaN makes the sum non-finite, and float32 values cannot
    # overflow a double sum, so this tests every element in one C loop.
    if len(vector) != dimensions or not math.isfinite(sum(vector)):
        raise QdrantError("stored embedding has invalid dimensions or values")
    return list(vector)


def model_matches(conn: sqlite3.Connection, model: str, dimensions: int) -> bool:
    metadata = dict(
        conn.execute(
            "SELECT key,value FROM meta WHERE key IN ('embedder','dimensions')"
        )
    )
    return metadata == {"embedder": model, "dimensions": str(dimensions)}


def prepare_points(
    conn: sqlite3.Connection,
    *,
    collection: str,
    destination: str,
    model: str,
    dimensions: int,
    pot_id: str | None,
    size: int,
    after_id: int = 0,
) -> int:
    """Commit stable retry identities before a remote operation can start.

    Only windows above ``after_id`` are examined. Returns the id to pass next
    time: every window up to it either has a point now or did not need one, so
    a caller that remembers it does not rescan the whole table per batch. A
    window at or below it that gains a vector later must lower it again.
    """
    scope = " AND w.pot_id=?" if pot_id else ""
    params: list[Any] = [collection, model, dimensions, collection, after_id]
    if pot_id:
        params.append(pot_id)
    params.append(size)
    with write_transaction(conn):
        if not model_matches(conn, model, dimensions):
            raise QdrantError("resource embedder changed; reopen the index")
        conn.execute(
            "INSERT OR IGNORE INTO qdrant_collections(collection,destination) "
            "VALUES(?,?)",
            (collection, destination),
        )
        # The ids in one step and their points in another; the vectors never
        # leave SQLite. See ``write_rows`` for what a step per window cost.
        windows = sorted(
            int(row["id"])
            for row in read_rows(
                conn,
                "SELECT w.id FROM windows w "
                "JOIN qdrant_windows i ON i.window_id=w.id "
                "LEFT JOIN qdrant_points p ON p.window_id=w.id AND p.collection=? "
                "WHERE p.point_id IS NULL AND w.embedding IS NOT NULL "
                "AND w.embedder=? AND w.dimensions=? AND i.skipped_collection IS NOT ? "
                "AND w.id>?" + scope + " ORDER BY w.id LIMIT ?",
                params,
                ("id",),
            )
        )
        write_rows(
            conn,
            "WITH fresh(window_id,collection,point_id) AS (VALUES {rows}) "
            "INSERT INTO qdrant_points(window_id,collection,point_id,pot_id,embedding) "
            "SELECT w.id,fresh.collection,fresh.point_id,w.pot_id,w.embedding "
            "FROM fresh JOIN windows w ON w.id=fresh.window_id",
            [(window, collection, str(uuid.uuid4())) for window in windows],
        )
        if len(windows) == size:
            return windows[-1]
        # The scan ran off the end of the table: everything is covered.
        return int(
            conn.execute("SELECT COALESCE(MAX(id),0) FROM windows").fetchone()[0]
        )


def publish(
    conn: sqlite3.Connection,
    transport: Any,
    *,
    collection: str,
    namespace: str,
    model: str,
    dimensions: int,
    pot_id: str | None,
    size: int,
) -> int:
    scope = " AND p.pot_id=?" if pot_id else ""
    params: list[Any] = [collection]
    if pot_id:
        params.append(pot_id)
    params.append(size)
    with write_transaction(conn):
        if not model_matches(conn, model, dimensions):
            raise QdrantError("resource embedder changed; reopen the index")
        rows = read_rows(
            conn,
            # The partial index holds only unpublished points; any other index
            # would visit every published one to find them.
            "SELECT p.point_id,p.window_id,hex(p.embedding),w.pot_id,w.doc "
            "FROM qdrant_points p INDEXED BY qdrant_pending "
            "JOIN windows w ON w.id=p.window_id "
            "WHERE p.collection=? AND p.synced=0" + scope + " ORDER BY w.id LIMIT ?",
            params,
            ("point_id", "window_id", "embedding", "pot_id", "doc"),
        )
        rows.sort(key=lambda row: row["window_id"])
        points = []
        skipped = []
        for row in rows:
            try:
                vector = unpack_vector(bytes.fromhex(row["embedding"]), dimensions)
            except QdrantError:
                vector = []
            # A corrupt cache entry or undefined cosine must not block valid
            # rows. State 2 is terminal and cannot hydrate a semantic hit.
            if not any(vector):
                skipped.append(row)
                continue
            points.append(
                {
                    "id": row["point_id"],
                    "vector": vector,
                    "payload": {
                        "namespace": namespace,
                        "pot_id": row["pot_id"],
                        "doc": row["doc"],
                    },
                }
            )
        if points:
            transport.upsert(collection, points)
        write_rows(
            conn,
            "UPDATE qdrant_points SET synced=1 WHERE point_id IN (VALUES {rows})",
            [(point["id"],) for point in points],
        )
        conn.executemany(
            "UPDATE qdrant_points SET synced=2 WHERE point_id=?",
            [(row["point_id"],) for row in skipped],
        )
        conn.executemany(
            "UPDATE qdrant_windows SET skipped_collection=? WHERE window_id=?",
            [(collection, row["window_id"]) for row in skipped],
        )
    return len(rows)


def delete_pending(
    conn: sqlite3.Connection,
    transport: Any,
    *,
    destination: str,
    pot_id: str | None,
    size: int,
) -> int:
    """Delete tombstones held by ``destination``; others wait for their store.

    ``transport`` must be ``destination``'s store: a store without the
    collection reports success, so sending another store's tombstone here
    would acknowledge a deletion that never happened.
    """
    owned, params = _owned_by(destination)
    scope = " AND pot_id=?" if pot_id else ""
    if pot_id:
        params.append(pot_id)
    params.append(size)
    with write_transaction(conn):
        rows = conn.execute(
            "SELECT * FROM qdrant_deletes WHERE completed=0 AND "
            + owned
            + scope
            + " ORDER BY rowid LIMIT ?",
            params,
        ).fetchall()
        collections: dict[str, list[str]] = defaultdict(list)
        for row in rows:
            collections[row["collection"]].append(row["point_id"])
        for collection, point_ids in collections.items():
            transport.delete(collection, point_ids)
            write_rows(
                conn,
                "UPDATE qdrant_deletes SET completed=1 "
                "WHERE point_id IN (VALUES {rows})",
                [(point_id,) for point_id in point_ids],
            )
    return len(rows)


def pending_window_count(
    conn: sqlite3.Connection,
    *,
    collection: str,
    pot_id: str | None,
    doc: str | None = None,
) -> int:
    if doc is None:
        return _pending_windows(conn, collection=collection, pot_id=pot_id)
    scope = " AND w.pot_id=?" if pot_id else ""
    params: list[Any] = [collection, collection]
    if pot_id:
        params.append(pot_id)
    scope += " AND w.doc=?"
    params.append(doc)
    return int(
        conn.execute(
            "SELECT COUNT(*) FROM windows w JOIN qdrant_windows i ON i.window_id=w.id "
            "LEFT JOIN qdrant_points p "
            "ON p.window_id=w.id AND p.collection=? "
            "WHERE i.skipped_collection IS NOT ? "
            "AND (w.embedding IS NULL OR p.point_id IS NULL OR p.synced=0)" + scope,
            params,
        ).fetchone()[0]
    )


def _pending_windows(
    conn: sqlite3.Connection, *, collection: str, pot_id: str | None
) -> int:
    """Windows of a pot, or of every pot, still waiting on the drain.

    The drain asks after every pass, so this counts index entries instead of
    joining three tables row by row. That is sound because a point never
    outlives its window or its window's vector: a window is settled when it
    has a point the store answered for (``synced`` 1 or 2) or is skipped for
    this collection.
    """
    scope = " AND pot_id=?" if pot_id else ""
    pot = [pot_id] if pot_id else []
    windows = conn.execute(
        "SELECT COUNT(*) FROM windows WHERE 1" + scope, pot
    ).fetchone()[0]
    settled = conn.execute(
        "SELECT COUNT(*) FROM qdrant_points WHERE collection=?"
        + scope
        + " AND synced IN (1,2)",
        [collection, *pot],
    ).fetchone()[0]
    # Skipped windows are few; each is checked against its own point.
    skipped_unsettled = conn.execute(
        "SELECT COUNT(*) FROM qdrant_windows i JOIN windows w ON w.id=i.window_id "
        "WHERE i.skipped_collection=?"
        + (" AND w.pot_id=?" if pot_id else "")
        + " AND NOT EXISTS(SELECT 1 FROM qdrant_points p WHERE p.window_id=w.id "
        "AND p.collection=? AND p.synced IN (1,2))",
        [collection, *pot, collection],
    ).fetchone()[0]
    return int(windows - settled - skipped_unsettled)


def reachable_window_count(
    conn: sqlite3.Connection, *, collection: str, pot_id: str | None
) -> int:
    """Pending windows a drain pass reaches without scanning behind its mark.

    Those are the windows awaiting a vector and the points awaiting
    publication, each counted from a partial index that lists nothing else.
    A pending window beyond this count has a vector and no point.
    """
    unembedded = conn.execute(
        "SELECT COUNT(*) FROM windows w "
        f"INDEXED BY {'windows_pending' if pot_id else 'windows_pending_id'} "
        "JOIN qdrant_windows i ON i.window_id=w.id "
        "WHERE w.embedding IS NULL AND i.skipped_collection IS NOT ?"
        + (" AND w.pot_id=?" if pot_id else ""),
        [collection, *([pot_id] if pot_id else [])],
    ).fetchone()[0]
    unpublished = conn.execute(
        "SELECT COUNT(*) FROM qdrant_points INDEXED BY qdrant_pending "
        "WHERE collection=? AND synced=0" + (" AND pot_id=?" if pot_id else ""),
        [collection, *([pot_id] if pot_id else [])],
    ).fetchone()[0]
    return int(unembedded + unpublished)


def pending_delete_count(
    conn: sqlite3.Connection, *, destination: str, pot_id: str | None
) -> int:
    """Deletions ``destination`` can process; other stores' wait uncounted."""
    owned, params = _owned_by(destination)
    if pot_id:
        params.append(pot_id)
    return int(
        conn.execute(
            "SELECT COUNT(*) FROM qdrant_deletes WHERE completed=0 AND "
            + owned
            + (" AND pot_id=?" if pot_id else ""),
            params,
        ).fetchone()[0]
    )


def pending_count(
    conn: sqlite3.Connection,
    *,
    collection: str,
    destination: str,
    pot_id: str | None,
) -> int:
    windows = pending_window_count(conn, collection=collection, pot_id=pot_id)
    return windows + pending_delete_count(conn, destination=destination, pot_id=pot_id)
