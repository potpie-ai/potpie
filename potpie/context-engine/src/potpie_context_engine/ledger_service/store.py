"""Durable delivery receipts and a per-binding replay sequence in PostgreSQL."""

from dataclasses import dataclass
from datetime import datetime
from uuid import UUID, uuid4

import psycopg
from psycopg.types.json import Jsonb
from psycopg.rows import dict_row


@dataclass(frozen=True)
class Binding:
    pot: str
    account: str
    source: str


@dataclass(frozen=True)
class ScanJob:
    kind: str
    page: int
    history_from: datetime
    watermark: datetime
    started: datetime
    failures: int
    token: UUID
    version: int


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
ALTER TABLE ledger_delivery ADD COLUMN IF NOT EXISTS event_id text;
ALTER TABLE ledger_event ADD COLUMN IF NOT EXISTS captured_via text NOT NULL DEFAULT 'webhook'
    CHECK (captured_via IN ('webhook','follow','inventory'));
ALTER TABLE ledger_event ADD COLUMN IF NOT EXISTS captured_at timestamptz;
ALTER TABLE ledger_event ALTER COLUMN captured_at SET DEFAULT now();
ALTER TABLE ledger_binding ADD COLUMN IF NOT EXISTS grant_version bigint NOT NULL DEFAULT 1;
CREATE TABLE IF NOT EXISTS ledger_scan (
    pot text NOT NULL, account_id text NOT NULL, source_id text NOT NULL,
    kind text NOT NULL CHECK (kind IN ('follow','inventory')),
    history_from timestamptz NOT NULL, watermark timestamptz NOT NULL DEFAULT now(),
    page_no integer NOT NULL DEFAULT 1, cycle_start timestamptz,
    run_after timestamptz NOT NULL DEFAULT now(),
    lease_id uuid, lease_until timestamptz,
    failures integer NOT NULL DEFAULT 0, last_error text, last_success_at timestamptz,
    PRIMARY KEY (pot, account_id, source_id, kind),
    FOREIGN KEY (pot, account_id, source_id) REFERENCES ledger_binding ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS ledger_provider_quota (
    account_id text PRIMARY KEY, retry_at timestamptz NOT NULL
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

    def migrate(self, history_from: datetime | None = None):
        if history_from is not None and history_from.utcoffset() is None:
            raise ValueError("history start must include a timezone")
        with self._connect() as db:
            db.execute("SELECT pg_advisory_xact_lock(40531562077233)")
            db.execute(DDL)
            db.execute(
                "INSERT INTO ledger_binding (pot,account_id,source_id) VALUES (%s,%s,%s) ON CONFLICT DO NOTHING",
                self.key,
            )

            if history_from is not None:
                grant = db.execute(
                    """SELECT active FROM ledger_binding
                       WHERE (pot,account_id,source_id)=(%s,%s,%s) FOR UPDATE""",
                    self.key,
                ).fetchone()
                if not grant[0]:
                    return
                db.execute(
                    """INSERT INTO ledger_scan (pot,account_id,source_id,kind,history_from)
                       SELECT %s,%s,%s,mode,%s FROM unnest(ARRAY['follow','inventory']) AS mode
                       ON CONFLICT (pot,account_id,source_id,kind) DO UPDATE
                       SET history_from=excluded.history_from, watermark=now(), page_no=1,
                           cycle_start=NULL, lease_id=NULL, lease_until=NULL, run_after=now(),
                           failures=0, last_error=NULL, last_success_at=NULL
                       WHERE ledger_scan.history_from IS DISTINCT FROM excluded.history_from""",
                    (*self.key, history_from),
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
                "UPDATE ledger_binding SET active=false, grant_version=grant_version+1 WHERE (pot,account_id,source_id)=(%s,%s,%s) AND active",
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
                """INSERT INTO ledger_delivery (pot,account_id,source_id,delivery,event_id)
                   VALUES (%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING RETURNING delivery""",
                (*self.key, delivery, event["event_id"]),
            ).fetchone()
            if receipt is None:
                return
            self._append(db, row[1], [event], "webhook")

    def _append(self, db, position, events, origin):
        # The caller holds the binding lock until all new positions are visible.
        unique = {event["event_id"]: event for event in events}
        if not unique:
            return
        inserted = db.execute(
            """INSERT INTO ledger_event (pot,account_id,source_id,position,event_id,event,captured_via)
               SELECT %s,%s,%s, %s + row_number() OVER (ORDER BY ord), item->>'event_id', item,%s
               FROM jsonb_array_elements(%s) WITH ORDINALITY AS batch(item, ord)
               WHERE NOT EXISTS (SELECT 1 FROM ledger_event
                 WHERE (pot,account_id,source_id)=(%s,%s,%s) AND event_id=item->>'event_id')""",
            (*self.key, position, origin, Jsonb(list(unique.values())), *self.key),
        ).rowcount
        if inserted:
            db.execute(
                """UPDATE ledger_binding SET position=%s
                   WHERE (pot,account_id,source_id)=(%s,%s,%s)""",
                (position + inserted, *self.key),
            )

    def claim_scan(self) -> ScanJob | None:
        with self._connect() as db:
            grant = db.execute(
                """SELECT grant_version FROM ledger_binding
                   WHERE (pot,account_id,source_id)=(%s,%s,%s) AND active FOR SHARE""",
                self.key,
            ).fetchone()
            if not grant:
                return None
            row = db.execute(
                """WITH due AS (
                     SELECT kind FROM ledger_scan
                     WHERE (pot,account_id,source_id)=(%s,%s,%s) AND run_after<=now()
                       AND (lease_until IS NULL OR lease_until<=now())
                       AND NOT EXISTS (SELECT 1 FROM ledger_provider_quota
                         WHERE account_id=%s AND retry_at>now())
                     ORDER BY run_after,kind LIMIT 1 FOR UPDATE SKIP LOCKED
                   )
                   UPDATE ledger_scan s SET lease_id=%s, lease_until=now()+interval '2 minutes',
                     cycle_start=COALESCE(cycle_start,now())
                   FROM due WHERE (s.pot,s.account_id,s.source_id)=(%s,%s,%s) AND s.kind=due.kind
                   RETURNING s.kind,page_no,history_from,watermark,cycle_start,failures,lease_id""",
                (*self.key, self.key[1], uuid4(), *self.key),
            ).fetchone()
            return ScanJob(*row, grant[0]) if row else None

    def _owned_position(self, db, job):
        grant = db.execute(
            """SELECT position FROM ledger_binding WHERE (pot,account_id,source_id)=(%s,%s,%s)
               AND active AND grant_version=%s FOR UPDATE""",
            (*self.key, job.version),
        ).fetchone()
        if not grant:
            return None
        lease = db.execute(
            """SELECT 1 FROM ledger_scan WHERE (pot,account_id,source_id,kind)=(%s,%s,%s,%s)
               AND lease_id=%s AND lease_until>clock_timestamp() FOR UPDATE""",
            (*self.key, job.kind, job.token),
        ).fetchone()
        return grant[0] if lease else None

    def finish_scan(self, job: ScanJob, events: list[dict], *, more: bool) -> bool:
        with self._connect() as db:
            position = self._owned_position(db, job)
            if position is None:
                return False
            self._append(db, position, events, job.kind)
            if more:
                db.execute(
                    """UPDATE ledger_scan SET page_no=page_no+1, lease_id=NULL, lease_until=NULL,
                       failures=0,last_error=NULL,run_after=now()
                       WHERE (pot,account_id,source_id,kind)=(%s,%s,%s,%s)""",
                    (*self.key, job.kind),
                )
            else:
                interval = 300 if job.kind == "follow" else 86400
                db.execute(
                    """UPDATE ledger_scan SET watermark=cycle_start, last_success_at=now(),
                       page_no=1, cycle_start=NULL, lease_id=NULL, lease_until=NULL, failures=0,
                       last_error=NULL, run_after=now()+ %s * interval '1 second' * (1+random()*0.1)
                       WHERE (pot,account_id,source_id,kind)=(%s,%s,%s,%s)""",
                    (interval, *self.key, job.kind),
                )
            return True

    def fail_scan(
        self,
        job: ScanJob,
        reason: str,
        retry_at: datetime,
        *,
        shared=False,
        withdrawn=False,
    ) -> bool:
        with self._connect() as db:
            if self._owned_position(db, job) is None:
                return False
            db.execute(
                """UPDATE ledger_scan SET run_after=%s, last_error=%s, failures=failures+1,
                   lease_until=NULL, lease_id=NULL WHERE (pot,account_id,source_id,kind)=(%s,%s,%s,%s)""",
                (retry_at, reason, *self.key, job.kind),
            )
            if shared:
                db.execute(
                    """INSERT INTO ledger_provider_quota VALUES (%s,%s)
                       ON CONFLICT (account_id) DO UPDATE
                       SET retry_at=GREATEST(ledger_provider_quota.retry_at,excluded.retry_at)""",
                    (self.key[1], retry_at),
                )
            if withdrawn:
                db.execute(
                    """UPDATE ledger_binding SET active=false, grant_version=grant_version+1
                       WHERE (pot,account_id,source_id)=(%s,%s,%s)""",
                    self.key,
                )
            return True

    def captured_position(self):
        with self._connect() as db:
            row = db.execute(
                """SELECT position FROM ledger_binding
                   WHERE (pot,account_id,source_id)=(%s,%s,%s) AND active""",
                self.key,
            ).fetchone()
            if row is None:
                raise PermissionError("inactive binding")
            return row[0]

    def scan_status(self):
        with self._connect() as db, db.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """SELECT s.kind,s.history_from,s.watermark,s.page_no,s.last_success_at,s.last_error,
                   GREATEST(s.run_after,q.retry_at) AS next_run_at
                   FROM ledger_scan s JOIN ledger_binding b USING (pot,account_id,source_id)
                   LEFT JOIN ledger_provider_quota q USING (account_id)
                   WHERE (s.pot,s.account_id,s.source_id)=(%s,%s,%s) AND b.active ORDER BY s.kind""",
                self.key,
            )
            return cur.fetchall()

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
