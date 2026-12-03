"""Provision the isolated PostgreSQL schema for a staging Event Ledger.

Run inside a one-off task. Credentials arrive from Secrets Manager as environment
variables. The receiver and collector use the restricted login created here.
"""

import json
import os
import re
import tempfile
from pathlib import Path

import psycopg
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict
from potpie_context_engine.ledger_service.store import DDL


def provision(schema, database, host, admin, migration_dsn, runtime_dsn, ca_file, port):
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,40}", schema):
        raise ValueError("invalid staging schema name")
    owner = schema + "_migrate"
    runtime = schema + "_runtime"
    marker = f"Potpie Event Ledger staging {database}/{schema}"
    logins = {}
    for role, dsn in [(owner, migration_dsn), (runtime, runtime_dsn)]:
        values = conninfo_to_dict(dsn)
        if (
            values.get("user"),
            values.get("host"),
            values.get("dbname"),
            values.get("sslmode"),
            values.get("port", "5432"),
        ) != (role, host, database, "verify-full", str(port)):
            raise ValueError("credential does not belong to this staging database")
        logins[role] = values["password"]

    ident = sql.Identifier
    with psycopg.connect(
        host=host,
        port=port,
        dbname=database,
        user=admin["username"],
        password=admin["password"],
        sslmode="verify-full",
        sslrootcert=ca_file,
        connect_timeout=10,
    ) as db:
        db.execute("SET LOCAL lock_timeout = '60s'")
        db.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (marker,))
        for role, password in logins.items():
            existing = db.execute(
                "SELECT shobj_description(oid,'pg_authid'), rolsuper, rolcreaterole, "
                "rolcreatedb, rolreplication, rolbypassrls FROM pg_roles WHERE rolname=%s",
                (role,),
            ).fetchone()
            if existing is None:
                verifier = db.pgconn.encrypt_password(
                    password.encode(), role.encode(), b"scram-sha-256"
                ).decode()
                db.execute(
                    sql.SQL("CREATE ROLE {} LOGIN PASSWORD {}").format(
                        ident(role), sql.Literal(verifier)
                    )
                )
                db.execute(
                    sql.SQL("COMMENT ON ROLE {} IS {}").format(
                        ident(role), sql.Literal(marker)
                    )
                )
            elif existing[0] != marker or any(existing[1:]):
                raise RuntimeError(
                    "existing database role belongs to a different deployment"
                )
            db.execute(
                sql.SQL("ALTER ROLE {} IN DATABASE {} SET search_path TO {}").format(
                    ident(role), ident(database), ident(schema)
                )
            )
        existing = db.execute(
            "SELECT obj_description(oid,'pg_namespace') FROM pg_namespace WHERE nspname=%s",
            (schema,),
        ).fetchone()
        if existing is None:
            db.execute(sql.SQL("CREATE SCHEMA {}").format(ident(schema)))
            db.execute(
                sql.SQL("COMMENT ON SCHEMA {} IS {}").format(
                    ident(schema), sql.Literal(marker)
                )
            )
        elif existing[0] != marker:
            raise RuntimeError("existing schema belongs to a different deployment")
        db.execute(
            sql.SQL("GRANT CREATE, USAGE ON SCHEMA {} TO {}").format(
                ident(schema), ident(owner)
            )
        )
        db.execute(
            sql.SQL("GRANT USAGE ON SCHEMA {} TO {}").format(
                ident(schema), ident(runtime)
            )
        )

    with psycopg.connect(migration_dsn, sslrootcert=ca_file, connect_timeout=10) as db:
        if db.execute("SELECT current_schema()").fetchone()[0] != schema:
            raise RuntimeError(
                "migration search path does not select the staging schema"
            )
        db.execute("SET LOCAL lock_timeout = '60s'")
        db.execute("SELECT pg_advisory_xact_lock(40531562077233)")
        db.execute(DDL)
        for privileges, tables in [
            (
                "SELECT",
                "ledger_binding,ledger_delivery,ledger_event,ledger_scan,ledger_provider_quota",
            ),
            ("INSERT", "ledger_delivery,ledger_event,ledger_provider_quota"),
            ("UPDATE", "ledger_binding,ledger_scan,ledger_provider_quota"),
        ]:
            db.execute(
                sql.SQL("GRANT {} ON {} TO {}").format(
                    sql.SQL(privileges),
                    sql.SQL(",").join(map(ident, tables.split(","))),
                    ident(runtime),
                )
            )
    with psycopg.connect(runtime_dsn, sslrootcert=ca_file, connect_timeout=10) as db:
        current, can_create = db.execute(
            "SELECT current_schema(), has_schema_privilege(current_user,%s,'CREATE')",
            (schema,),
        ).fetchone()
        if current != schema or can_create:
            raise RuntimeError("unexpected runtime privileges")
        db.execute("SELECT position FROM ledger_binding LIMIT 1")
    print("Staging schema, five ledger tables and restricted runtime access verified.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        ca = Path(folder) / "rds.pem"
        ca.write_text(os.environ["LEDGER_DB_CA_PEM"])
        provision(
            os.environ["LEDGER_SCHEMA"],
            os.environ["LEDGER_DATABASE_NAME"],
            os.environ["LEDGER_DATABASE_HOST"],
            json.loads(os.environ["LEDGER_ADMIN_JSON"]),
            os.environ["LEDGER_MIGRATION_DSN"],
            os.environ["LEDGER_RUNTIME_DSN"],
            str(ca),
            int(os.environ.get("LEDGER_DATABASE_PORT", "5432")),
        )
