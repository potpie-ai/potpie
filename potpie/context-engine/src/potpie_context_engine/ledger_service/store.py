"""Durable delivery receipts and a per-binding replay sequence in PostgreSQL."""

from dataclasses import dataclass

import psycopg
from psycopg.types.json import Jsonb


@dataclass(frozen=True)
class Binding:
    pot: str
    account: str
    source: str


DDL = """
CREATE TABLE IF NOT EXISTS ledger_binding (
    pot text NOT NULL, account_id text NOT NULL, source_id text NOT NULL,
    position bigint NOT NULL DEFAULT 0, active boolean NOT NULL DEFAULT true,
    PRIMARY KEY (pot, account_id, source_id)
);
CREATE TABLE IF NOT EXISTS ledger_delivery (
    pot text NOT NULL, account_id text NOT NULL, source_id text NOT NULL,
    delivery text NOT NULL, received_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (pot, account_id, source_id, delivery),
    FOREIGN KEY (pot, account_id, source_id) REFERENCES ledger_binding
);
CREATE TABLE IF NOT EXISTS ledger_event (
    pot text NOT NULL, account_id text NOT NULL, source_id text NOT NULL,
    position bigint NOT NULL, event_id text NOT NULL, event jsonb NOT NULL,
    PRIMARY KEY (pot, account_id, source_id, position),
    UNIQUE (pot, account_id, source_id, event_id),
    FOREIGN KEY (pot, account_id, source_id) REFERENCES ledger_binding
);
"""


class Store:
    def __init__(self, dsn: str, binding: Binding):
        self.dsn = dsn
        self.key = (binding.pot, binding.account, binding.source)

    def _connect(self):
        return psycopg.connect(
            self.dsn,
            connect_timeout=3,
            options="-c statement_timeout=5000 -c lock_timeout=3000",
        )

    def migrate(self):
        with self._connect() as db:
            db.execute("SELECT pg_advisory_xact_lock(40531562077233)")
            db.execute(DDL)
            db.execute(
                "INSERT INTO ledger_binding (pot,account_id,source_id) VALUES (%s,%s,%s) ON CONFLICT DO NOTHING",
                self.key,
            )

    def status(self):
        with self._connect() as db:
            row = db.execute(
                "SELECT active FROM ledger_binding WHERE (pot,account_id,source_id)=(%s,%s,%s)",
                self.key,
            ).fetchone()
            if row is None:
                raise RuntimeError("binding has not been provisioned")
            return row[0]

    def revoke(self):
        with self._connect() as db:
            db.execute(
                "UPDATE ledger_binding SET active=false WHERE (pot,account_id,source_id)=(%s,%s,%s)",
                self.key,
            )

    def capture(self, delivery, event):
        with self._connect() as db:
            row = db.execute(
                "SELECT active, position FROM ledger_binding WHERE (pot,account_id,source_id)=(%s,%s,%s) FOR UPDATE",
                self.key,
            ).fetchone()
            if row is None:
                raise RuntimeError("binding has not been provisioned")
            if not row[0]:
                return
            receipt = db.execute(
                "INSERT INTO ledger_delivery (pot,account_id,source_id,delivery) VALUES (%s,%s,%s,%s) ON CONFLICT DO NOTHING RETURNING delivery",
                (*self.key, delivery),
            ).fetchone()
            if receipt is None:
                return
            position = row[1] + 1
            saved = db.execute(
                "INSERT INTO ledger_event VALUES (%s,%s,%s,%s,%s,%s) ON CONFLICT (pot,account_id,source_id,event_id) DO NOTHING RETURNING position",
                (*self.key, position, event["event_id"], Jsonb(event)),
            ).fetchone()
            if saved:
                db.execute(
                    "UPDATE ledger_binding SET position=%s WHERE (pot,account_id,source_id)=(%s,%s,%s)",
                    (position, *self.key),
                )

    def page(self, after: int, limit: int):
        with self._connect() as db:
            row = db.execute(
                "SELECT active,position FROM ledger_binding WHERE (pot,account_id,source_id)=(%s,%s,%s) FOR SHARE",
                self.key,
            ).fetchone()
            if row is None or not row[0]:
                raise PermissionError("inactive binding")
            if after > row[1]:
                raise ValueError("cursor outside feed")
            rows = db.execute(
                "SELECT position,event FROM ledger_event WHERE (pot,account_id,source_id)=(%s,%s,%s) AND position>%s ORDER BY position LIMIT %s",
                (*self.key, after, limit + 1),
            ).fetchall()
            page = rows[:limit]
            return {
                "events": [record for _, record in page],
                "next_cursor": str(page[-1][0] if page else after),
                "has_more": len(rows) > limit,
            }
