"""Preflight and upgrade a populated ledger using its existing table owner."""

import json
import os

from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo

from event_ledger.registry import provision_registrations
from event_ledger.managed import database_schema
from event_ledger.service import configured_stores
from event_ledger.store import grant_runtime_tables


def snapshot(db):
    counts = db.execute(
        "SELECT (SELECT count(*) FROM ledger_delivery), (SELECT count(*) FROM ledger_event)"
    ).fetchone()
    cursors = {
        tuple(row[:3]): row[3:]
        for row in db.execute(
            "SELECT pot,account_id,source_id,position,active FROM ledger_binding"
        )
    }
    return counts, cursors


def run(*, apply):
    schema = database_schema()
    role = os.environ["LEDGER_RUNTIME_ROLE"]
    target = conninfo_to_dict(os.environ["DATABASE_URL"])
    if (target.get("host"), target.get("port", "5432"), target.get("dbname")) != (
        os.environ["PGHOST"],
        os.environ["PGPORT"],
        os.environ["PGDATABASE"],
    ):
        raise ValueError("migration DSN targets a different database")
    dsn = make_conninfo(
        os.environ["DATABASE_URL"],
        sslmode="verify-full",
        sslrootcert=os.environ["PGSSLROOTCERT"],
        options=f"-c search_path={schema}",
    )
    stores = configured_stores(dsn)
    with stores[0].connect() as db:
        db.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        current_schema, allowed = db.execute(
            """SELECT current_schema(), current_user <> %s
               AND has_schema_privilege(current_user, current_schema(), 'CREATE')
               AND has_schema_privilege(%s, current_schema(), 'USAGE')
               AND NOT has_schema_privilege(%s, current_schema(), 'CREATE')
               AND (SELECT ssl FROM pg_stat_ssl WHERE pid=pg_backend_pid())""",
            (role, role, role),
        ).fetchone()
        if current_schema != schema or not allowed:
            raise RuntimeError("unexpected schema, TLS or runtime/migration privileges")
        # Casts to regclass also require the original ledger tables to exist.
        owns_tables = db.execute(
            """SELECT bool_and(pg_has_role(current_user, relowner, 'USAGE'))
               FROM pg_class WHERE oid IN ('ledger_binding'::regclass,
               'ledger_event'::regclass,'ledger_delivery'::regclass,
               to_regclass('ledger_provider_quota'),to_regclass('ledger_capture_log'),
               to_regclass('ledger_reader_grant'))"""
        ).fetchone()[0]
        if not owns_tables:
            raise RuntimeError("migration login must own the existing ledger tables")
        counts, cursors = snapshot(db)
        if not cursors.get(stores[0].key, (0, False))[1]:
            raise RuntimeError(
                "first configured source must match an active legacy binding"
            )
    print(
        json.dumps(
            {"bindings": len(cursors), "receipts": counts[0], "events": counts[1]}
        )
    )
    if not apply:
        return
    stores[0].migrate(other_keys=[s.key for s in stores[1:]])
    with stores[0].connect() as db:
        after, current = snapshot(db)
        if counts != after or any(current.get(k) != v for k, v in cursors.items()):
            raise RuntimeError(
                "ledger counts or existing cursors changed during migration"
            )
        sealed = db.execute(
            """SELECT convalidated FROM pg_constraint WHERE conrelid='ledger_event'::regclass
               AND conname='ledger_event_sealed'"""
        ).fetchone()
        if sealed != (True,):
            raise RuntimeError("ledger encryption constraint is unverified")
        grant_runtime_tables(db, sql.Identifier(role))
    provision_registrations(stores)
