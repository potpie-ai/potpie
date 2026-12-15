"""Scoped operator actions. Run with the migration login, outside the service roles."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from psycopg import sql

from event_ledger.managed import database_dsn
from event_ledger.registry import configured_registry, registration_id, stop_capture
from event_ledger.store import Binding, Store


def admin_dsn():
    if arn := os.getenv("DATABASE_ADMIN_SECRET_ARN"):
        return database_dsn(arn)
    return os.environ["DATABASE_URL"]


def run(args):
    key = registration_id(args.feed, args.account, args.source)
    if args.action in {"stop-capture", "capture-status"}:
        registry = configured_registry()
        if args.action == "stop-capture":
            stop_capture(registry, key)
        print(json.dumps({"capture_enabled": registry.enabled(key)}))
        return
    store = Store(admin_dsn(), Binding(args.feed, args.account, args.source))
    with store.connect() as db:
        row = db.execute(
            "SELECT active,position,erased_at FROM ledger_binding WHERE (pot,account_id,source_id)=(%s,%s,%s) FOR UPDATE",
            store.key,
        ).fetchone()
        if not row:
            raise ValueError("unknown binding")
        if args.action == "erase":
            stop_capture(configured_registry(), key)
            # Keep a disabled binding as a fence against already-queued and retried deliveries.
            db.execute(
                "UPDATE ledger_binding SET active=false, erased_at=COALESCE(erased_at,now()), recovery_state=NULL, grant_version=grant_version+1 WHERE (pot,account_id,source_id)=(%s,%s,%s)",
                store.key,
            )
            for table in ("ledger_reader_grant", "ledger_delivery", "ledger_event"):
                db.execute(
                    sql.SQL(
                        "DELETE FROM {} WHERE (pot,account_id,source_id)=(%s,%s,%s)"
                    ).format(sql.Identifier(table)),
                    store.key,
                )
        elif args.action == "resume":
            if row[2] is not None:
                raise ValueError("an erased stream cannot be resumed")
            if row[0]:
                raise ValueError("stream is already enabled")
            # A new authorization requires fresh grants. GitHub then checks repository access live.
            db.execute(
                "DELETE FROM ledger_reader_grant WHERE (pot,account_id,source_id)=(%s,%s,%s)",
                store.key,
            )
            db.execute(
                """UPDATE ledger_binding SET active=true, capture_paused=%s, accept_from=clock_timestamp(),
                        grant_version=grant_version+1, recovery_state=NULL
                        WHERE (pot,account_id,source_id)=(%s,%s,%s)""",
                (args.account.startswith("github:"), *store.key),
            )
        elif args.action == "expire":
            # Only prune a contiguous prefix. Unknown capture dates protect legacy rows.
            if args.days < 1:
                raise ValueError("retention must be at least one day")
            floor = db.execute(
                """SELECT COALESCE(min(position)-1,%s) FROM ledger_event
                                  WHERE (pot,account_id,source_id)=(%s,%s,%s)
                                  AND (captured_at IS NULL OR captured_at>=now()-make_interval(days=>%s))""",
                (row[1], *store.key, args.days),
            ).fetchone()[0]
            db.execute(
                """DELETE FROM ledger_event WHERE (pot,account_id,source_id)=(%s,%s,%s)
                          AND position<=%s""",
                (*store.key, floor),
            )
            db.execute(
                "UPDATE ledger_binding SET retained_after=GREATEST(retained_after,%s) WHERE (pot,account_id,source_id)=(%s,%s,%s)",
                (floor, *store.key),
            )
        elif args.action == "revoke":
            db.execute(
                "DELETE FROM ledger_reader_grant WHERE (pot,account_id,source_id,reader_id)=(%s,%s,%s,%s)",
                (*store.key, args.reader),
            )
        else:
            if not row[0]:
                raise ValueError("binding is disabled")
            token = args.token_file.read_bytes().rstrip(b"\r\n")
            if not 32 <= len(token) <= 1024 or any(b < 33 or b > 126 for b in token):
                raise ValueError("expected a random URL-safe bearer token")
            db.execute(
                """INSERT INTO ledger_reader_grant(pot,account_id,source_id,reader_id,token_sha256)
                          VALUES (%s,%s,%s,%s,%s) ON CONFLICT (pot,account_id,source_id,reader_id)
                          DO UPDATE SET token_sha256=EXCLUDED.token_sha256""",
                (*store.key, args.reader, hashlib.sha256(token).digest()),
            )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for name in (
        "issue",
        "revoke",
        "resume",
        "expire",
        "erase",
        "stop-capture",
        "capture-status",
    ):
        command = actions.add_parser(name)
        for field in ("feed", "account", "source"):
            command.add_argument("--" + field, required=True)
        if name == "expire":
            command.add_argument("--days", required=True, type=int)
        elif name == "resume":
            command.add_argument(
                "--confirm-reauthorized", required=True, action="store_true"
            )
        elif name in {"issue", "revoke"}:
            command.add_argument("--reader", required=True)
        elif name == "erase":
            command.add_argument(
                "--confirm-erase",
                required=True,
                action="store_true",
                help="permanently erase this stream from the primary database",
            )
        if name == "issue":
            command.add_argument("--token-file", required=True, type=Path)
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
