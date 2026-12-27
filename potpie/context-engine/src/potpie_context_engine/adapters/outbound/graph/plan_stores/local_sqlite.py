"""Local SQLite graph-plan store.

Persists proposed plans under the Potpie home so they survive separate CLI
invocations. Each plan is one row keyed by pot and plan ID, and a permanent
idempotency reservation is unique per pot, so every operation reads or writes
only the rows it names. Hosted installs can swap in another transactional
store behind the same port.

The first open imports the former ``graph_plans.json`` store, if present, in
one transaction, then renames it to ``graph_plans.json.migrated``.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from io import StringIO
import json
import os
import sqlite3
from pathlib import Path
from typing import Any

from potpie_context_engine.adapters.outbound.graph._local_json_atomic import (
    locked_json_store,
    strict_json_load,
)
from potpie_context_engine.adapters.outbound.local_paths import default_home
from potpie_context_engine.core.graph_plans import GraphMutationPlanRecord
from potpie_context_engine.core.mutation_execution import MutationPersistenceError
from potpie_context_engine.core.mutation_execution import (
    request_fingerprint as _request_fingerprint,
)

_SCHEMA_VERSION = 1
_SCHEMA = """
CREATE TABLE IF NOT EXISTS plans (
    pot TEXT NOT NULL,
    plan_id TEXT NOT NULL,
    idempotency_key TEXT NOT NULL,
    reserves INTEGER NOT NULL,
    mutation_id TEXT,
    created_ts REAL NOT NULL,
    committed_ts REAL,
    record TEXT NOT NULL,
    PRIMARY KEY (pot, plan_id)
);
CREATE UNIQUE INDEX IF NOT EXISTS plans_reservation
    ON plans(pot, idempotency_key) WHERE reserves = 1 AND idempotency_key <> '';
CREATE INDEX IF NOT EXISTS plans_mutation ON plans(pot, mutation_id);
"""
_UPSERT = """
INSERT INTO plans VALUES (?,?,?,?,?,?,?,?)
ON CONFLICT(pot, plan_id) DO UPDATE SET
    idempotency_key=excluded.idempotency_key, reserves=excluded.reserves,
    mutation_id=excluded.mutation_id, created_ts=excluded.created_ts,
    committed_ts=excluded.committed_ts, record=excluded.record
"""


@dataclass(slots=True)
class LocalSqliteGraphPlanStore:
    home: Path = field(default_factory=default_home)
    _observed_state: bool = field(default=False, init=False, repr=False)

    @property
    def _path(self) -> Path:
        return self.home / "graph_plans.sqlite"

    @property
    def _legacy_path(self) -> Path:
        return self.home / "graph_plans.json"

    def save(self, record: GraphMutationPlanRecord) -> None:
        with self._transaction(write=True) as conn:
            _upsert(conn, record)

    def reserve_idempotency(
        self,
        *,
        record: GraphMutationPlanRecord,
        idempotency_key: str,
        request_fingerprint: str,
    ) -> tuple[GraphMutationPlanRecord, bool]:
        with self._transaction(write=True) as conn:
            existing = _reservation(conn, record.pot_id, idempotency_key)
            if existing is None:
                _upsert(conn, record)
                return record, True
        if _request_fingerprint(existing.original_payload) != request_fingerprint:
            raise ValueError(
                f"idempotency_key {idempotency_key!r} is already bound to "
                f"plan {existing.plan_id!r} with different content"
            )
        return existing, False

    def get_reservation(
        self, *, pot_id: str, idempotency_key: str
    ) -> GraphMutationPlanRecord | None:
        """Return the plan holding a permanent idempotency reservation."""
        with self._transaction(write=False) as conn:
            return _reservation(conn, pot_id, idempotency_key)

    def get(self, *, pot_id: str, plan_id: str) -> GraphMutationPlanRecord | None:
        with self._transaction(write=False) as conn:
            return _get(conn, pot_id, plan_id)

    def compare_and_set(
        self,
        *,
        expected: GraphMutationPlanRecord,
        replacement: GraphMutationPlanRecord,
    ) -> bool:
        key = (expected.pot_id, expected.plan_id)
        if key != (replacement.pot_id, replacement.plan_id):
            raise ValueError("plan compare-and-set cannot change plan identity")
        with self._transaction(write=True) as conn:
            if _get(conn, *key) != expected:
                return False
            _upsert(conn, replacement)
            return True

    def list(
        self,
        *,
        pot_id: str,
        plan_id: str | None = None,
        mutation_id: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        limit: int | None = None,
        older_than: tuple[datetime, str] | None = None,
    ) -> tuple[GraphMutationPlanRecord, ...]:
        query = "SELECT pot, plan_id, record FROM plans WHERE pot=?"
        params: list[Any] = [pot_id]
        if plan_id:
            query += " AND plan_id=?"
            params.append(plan_id)
        if mutation_id:
            query += " AND mutation_id=?"
            params.append(mutation_id)
        if since or until:
            # A plan is in the window when it was created or committed in it.
            windows = []
            for column in ("created_ts", "committed_ts"):
                bounds = [f"{column} IS NOT NULL"]
                if since is not None:
                    bounds.append(f"{column} >= ?")
                    params.append(_timestamp(since))
                if until is not None:
                    bounds.append(f"{column} <= ?")
                    params.append(_timestamp(until))
                windows.append("(" + " AND ".join(bounds) + ")")
            query += " AND (" + " OR ".join(windows) + ")"
        if older_than is not None:
            query += (
                " AND (COALESCE(committed_ts, created_ts) < ?"
                " OR (COALESCE(committed_ts, created_ts) = ? AND plan_id < ?))"
            )
            at = _timestamp(older_than[0])
            params.extend((at, at, older_than[1]))
        # Newest first; ties by plan ID, so a scan can resume between them.
        query += " ORDER BY COALESCE(committed_ts, created_ts) DESC, plan_id DESC"
        if limit is not None and limit >= 0:
            query += " LIMIT ?"
            params.append(limit)
        with self._transaction(write=False) as conn:
            rows = conn.execute(query, params).fetchall()
            return tuple(_decode(row) for row in rows)

    @contextmanager
    def _transaction(self, *, write: bool) -> Iterator[sqlite3.Connection]:
        if self._observed_state and not self._path.exists():
            raise MutationPersistenceError("previously observed plan store is missing")
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            if not self._observed_state:
                _make_private(self._path)
            conn = sqlite3.connect(self._path, timeout=30, isolation_level=None)
        except (OSError, sqlite3.Error) as exc:
            raise MutationPersistenceError(
                f"graph plan store unreadable: {self._path}: {exc}"
            ) from exc
        try:
            # Per connection, not stored in the file; a SQLite build whose
            # default is lower would otherwise fsync less after the first open.
            conn.execute("PRAGMA synchronous=FULL")
            if not self._observed_state:
                self._open(conn)
            conn.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield conn
            conn.execute("COMMIT")
        except sqlite3.Error as exc:
            raise MutationPersistenceError(
                f"graph plan store unreadable: {self._path}: {exc}"
            ) from exc
        finally:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            conn.close()
        self._observed_state = True

    def _open(self, conn: sqlite3.Connection) -> None:
        """Create the schema and import the JSON store, once per store file."""
        # Outlives the database's contents, so an emptied store is refused
        # instead of starting over and reusing permanent idempotency keys.
        marker = self._path.with_name(f"{self._path.name}.initialized")
        if conn.execute("PRAGMA user_version").fetchone()[0] == _SCHEMA_VERSION:
            marker.touch(mode=0o600)
            return
        # The JSON store's lock serializes first opens across processes, since
        # SQLite fails rather than waits when two switch to WAL at once, and it
        # keeps a process on the previous build from writing the JSON store
        # while it is imported.
        with locked_json_store(self._legacy_path):
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            if version == _SCHEMA_VERSION:
                marker.touch(mode=0o600)
                return
            if version != 0:
                raise MutationPersistenceError(
                    f"unsupported graph plan store schema {version}: {self._path}"
                )
            archive = self._legacy_path.with_name("graph_plans.json.migrated")
            for evidence in (archive, marker):
                if evidence.exists():
                    # An archive may predate later plans, so it is not imported.
                    raise MutationPersistenceError(
                        f"graph plan store is empty, but {evidence.name} shows "
                        f"it held plans: restore {self._path} from a backup, or "
                        f"move {evidence.name} aside to start an empty store"
                    )
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("BEGIN IMMEDIATE")
            # executescript would commit the open transaction first.
            for statement in _SCHEMA.split(";"):
                if statement.strip():
                    conn.execute(statement)
            for record in _read_legacy(self._legacy_path):
                _upsert(conn, record)
            conn.execute(f"PRAGMA user_version={_SCHEMA_VERSION}")
            conn.execute("COMMIT")
            marker.touch(mode=0o600)
            if self._legacy_path.exists():
                self._legacy_path.replace(
                    self._legacy_path.with_name("graph_plans.json.migrated")
                )


def _timestamp(value: datetime) -> float:
    """An offset-free bound means UTC, as the CLI parses it, not the host zone."""
    return (value if value.tzinfo else value.replace(tzinfo=timezone.utc)).timestamp()


def _make_private(path: Path) -> None:
    """Keep the store owner-only, as the JSON store's files were.

    SQLite creates the WAL and shared-memory files with the database's mode.
    """
    os.close(os.open(path, os.O_RDWR | os.O_CREAT, 0o600))
    for name in (path, Path(f"{path}-wal"), Path(f"{path}-shm")):
        try:
            name.chmod(0o600)
        except FileNotFoundError:
            pass


def _upsert(conn: sqlite3.Connection, record: GraphMutationPlanRecord) -> None:
    key = str(record.original_payload.get("idempotency_key") or "").strip()
    try:
        conn.execute(
            _UPSERT,
            (
                record.pot_id,
                record.plan_id,
                key,
                int(record.reserves_idempotency),
                record.mutation_id,
                record.created_at.timestamp(),
                record.committed_at.timestamp() if record.committed_at else None,
                json.dumps(record.to_dict(), separators=(",", ":"), allow_nan=False),
            ),
        )
    except sqlite3.IntegrityError as exc:
        raise MutationPersistenceError(
            f"idempotency_key {key!r} already has a permanent reservation"
        ) from exc


def _reservation(
    conn: sqlite3.Connection, pot_id: str, idempotency_key: str
) -> GraphMutationPlanRecord | None:
    row = conn.execute(
        "SELECT pot, plan_id, record FROM plans WHERE pot=? AND idempotency_key=? "
        "AND reserves=1 AND idempotency_key<>''",
        (pot_id, idempotency_key),
    ).fetchone()
    return _decode(row) if row else None


def _get(
    conn: sqlite3.Connection, pot_id: str, plan_id: str
) -> GraphMutationPlanRecord | None:
    row = conn.execute(
        "SELECT pot, plan_id, record FROM plans WHERE pot=? AND plan_id=?",
        (pot_id, plan_id),
    ).fetchone()
    return _decode(row) if row else None


def _decode(row: tuple[str, str, str]) -> GraphMutationPlanRecord:
    pot_id, plan_id, raw = row
    try:
        # Strict, as the JSON store read: a duplicated key is corruption.
        record = GraphMutationPlanRecord.from_dict(strict_json_load(StringIO(raw)))
        if (record.pot_id, record.plan_id) != (pot_id, plan_id):
            raise ValueError("plan storage identity mismatch")
        return record
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        raise MutationPersistenceError(
            f"graph plan store holds an invalid plan {plan_id!r}: {exc}"
        ) from exc


def _read_legacy(path: Path) -> list[GraphMutationPlanRecord]:
    """Validate the whole JSON store the way it was read before the import."""
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    except (OSError, UnicodeError) as exc:
        raise MutationPersistenceError(f"graph plan store unreadable: {path}") from exc
    try:
        data = strict_json_load(StringIO(raw))
        # Releases up to 2.0.1 wrote schema 1 without naming it.
        if (
            not isinstance(data, dict)
            or type(data.get("schema_version", 1)) is not int
            or data.get("schema_version", 1) != 1
        ):
            raise ValueError("unsupported graph plan store schema")
        if not isinstance(data.get("plans"), dict):
            raise ValueError("graph plan store requires a plans object")
        records = []
        for pot_id, plans in data["plans"].items():
            if not isinstance(pot_id, str) or not pot_id or not isinstance(plans, dict):
                raise ValueError("invalid pot plan collection")
            for plan_id, payload in plans.items():
                record = GraphMutationPlanRecord.from_dict(payload)
                if (record.pot_id, record.plan_id) != (pot_id, plan_id):
                    raise ValueError("plan storage identity mismatch")
                records.append(record)
        return records
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        raise MutationPersistenceError(
            f"graph plan store is invalid: {path}: {exc}"
        ) from exc


__all__ = ["LocalSqliteGraphPlanStore"]
