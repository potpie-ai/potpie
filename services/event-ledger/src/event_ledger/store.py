"""Durable delivery receipts and a per-binding replay sequence in PostgreSQL."""

from event_ledger.bindings import Binding as Binding

import psycopg
from psycopg_pool import ConnectionPool
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict
from event_ledger.envelope import (
    AccessCheck,
    AccessCheckResult,
    AccessCheckStart,
    CursorExpired,
    Envelope,
    ReplayGap,
    redact_revocation,
)
from event_ledger.payloads import payload_keys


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
ALTER TABLE ledger_binding ADD COLUMN IF NOT EXISTS erased_at timestamptz;
ALTER TABLE ledger_binding ADD COLUMN IF NOT EXISTS accept_from timestamptz;
ALTER TABLE ledger_binding ADD COLUMN IF NOT EXISTS retained_after bigint NOT NULL DEFAULT 0;
ALTER TABLE ledger_binding ADD COLUMN IF NOT EXISTS capture_paused boolean NOT NULL DEFAULT false;
ALTER TABLE ledger_delivery ADD COLUMN IF NOT EXISTS disposition text NOT NULL DEFAULT 'captured';
ALTER TABLE ledger_delivery ADD COLUMN IF NOT EXISTS access_check_version bigint;
ALTER TABLE ledger_binding ADD COLUMN IF NOT EXISTS grant_version bigint NOT NULL DEFAULT 1;
-- Resumable GitHub recovery holds only provider delivery IDs, statuses and a page cursor.
ALTER TABLE ledger_binding ADD COLUMN IF NOT EXISTS recovery_state jsonb;
CREATE TABLE IF NOT EXISTS ledger_provider_quota (
    account_id text PRIMARY KEY, retry_at timestamptz NOT NULL
);
CREATE TABLE IF NOT EXISTS ledger_reader_grant (
    pot text NOT NULL, account_id text NOT NULL, source_id text NOT NULL,
    reader_id text NOT NULL, token_sha256 bytea NOT NULL UNIQUE CHECK(octet_length(token_sha256)=32),
    PRIMARY KEY(pot,account_id,source_id,reader_id),
    FOREIGN KEY(pot,account_id,source_id) REFERENCES ledger_binding
);
ALTER TABLE ledger_event ALTER COLUMN event DROP NOT NULL;
ALTER TABLE ledger_event ADD COLUMN IF NOT EXISTS payload_key_id text;
ALTER TABLE ledger_event ADD COLUMN IF NOT EXISTS payload_ciphertext bytea;
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid='ledger_event'::regclass
                   AND conname='ledger_event_sealed') THEN
        ALTER TABLE ledger_event ADD CONSTRAINT ledger_event_sealed
            CHECK (event IS NULL AND payload_key_id IS NOT NULL AND payload_ciphertext IS NOT NULL)
            NOT VALID;
    END IF;
END $$;
CREATE INDEX IF NOT EXISTS ledger_event_legacy ON ledger_event (pot,account_id,source_id,position)
    WHERE event IS NOT NULL;
-- V1 receipts already have a primary-key lookup. Only historical alternate IDs need another index.
CREATE INDEX IF NOT EXISTS ledger_delivery_alternate_event
    ON ledger_delivery (pot,account_id,source_id,event_id,received_at) WHERE delivery <> event_id;
CREATE OR REPLACE VIEW ledger_capture_log AS
    SELECT e.pot AS feed_id,e.account_id,e.source_id,e.position,e.event_id,
           LEAST(d.received_at, (
               SELECT min(a.received_at) FROM ledger_delivery a
               WHERE a.pot=e.pot AND a.account_id=e.account_id AND a.source_id=e.source_id
                 AND a.event_id=e.event_id AND a.delivery<>a.event_id
           )) AS received_at, e.captured_at,e.captured_via
    FROM ledger_event e LEFT JOIN ledger_delivery d
      ON d.pot=e.pot AND d.account_id=e.account_id AND d.source_id=e.source_id
     AND d.delivery=e.event_id AND d.event_id=e.event_id;
"""


def grant_runtime_tables(db, role: sql.Identifier):
    db.execute(sql.SQL("GRANT SELECT,UPDATE ON ledger_binding TO {}").format(role))
    db.execute(
        sql.SQL("GRANT SELECT,INSERT ON ledger_delivery,ledger_event TO {}").format(
            role
        )
    )
    db.execute(
        sql.SQL(
            "GRANT UPDATE (disposition, received_at) ON ledger_delivery TO {}"
        ).format(role)
    )
    db.execute(
        sql.SQL("GRANT SELECT,INSERT,UPDATE ON ledger_provider_quota TO {}").format(
            role
        )
    )
    db.execute(
        sql.SQL("GRANT SELECT ON ledger_capture_log,ledger_reader_grant TO {}").format(
            role
        )
    )


def connection_options(dsn):
    options = conninfo_to_dict(dsn).get("options", "")
    return {
        "connect_timeout": 3,
        "options": (
            options + " -c statement_timeout=5000 -c lock_timeout=3000"
        ).strip(),
    }


def connection_pool(dsn):
    # One bounded pool per service process. Idle API instances need no database connection.
    return ConnectionPool(
        dsn,
        min_size=0,
        open=True,
        max_size=4,
        timeout=3,
        kwargs=connection_options(dsn),
        check=ConnectionPool.check_connection,
    )


class Store:
    def __init__(self, dsn: str, binding: Binding, *, pool=None):
        self.dsn = dsn
        self.key = (binding.feed_id, binding.account, binding.source)
        self.pool = pool

    def connect(self):
        if self.pool is not None:
            return self.pool.connection()
        return psycopg.connect(self.dsn, **connection_options(self.dsn))

    def migrate(self, *, managed_grant=None, runtime_role=None, other_keys=()):
        keys = payload_keys()
        with self.connect() as db:
            db.execute("SET LOCAL statement_timeout = 0")
            db.execute("SELECT pg_advisory_xact_lock(40531562077233)")
            if managed_grant:
                schema, role = map(sql.Identifier, managed_grant)
                db.execute(sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(schema))
                db.execute(sql.SQL("SET LOCAL search_path TO {}").format(schema))
            db.execute(DDL)
            with db.cursor() as cursor:
                cursor.executemany(
                    "INSERT INTO ledger_binding (pot,account_id,source_id) VALUES (%s,%s,%s) ON CONFLICT DO NOTHING",
                    [self.key, *other_keys],
                )
            if runtime_role:
                if db.execute(
                    "SELECT current_user = %s OR has_schema_privilege(%s,current_schema(),'CREATE') OR NOT has_schema_privilege(%s,current_schema(),'USAGE')",
                    (runtime_role, runtime_role, runtime_role),
                ).fetchone()[0]:
                    raise ValueError("expected a restricted runtime login")
                grant_runtime_tables(db, sql.Identifier(runtime_role))
            if managed_grant:
                db.execute(
                    sql.SQL("GRANT USAGE ON SCHEMA {} TO {}").format(schema, role)
                )
                grant_runtime_tables(db, role)
        self._seal_history(keys)

    def _seal_history(self, keys):
        # Commit each historical record independently. A retry resumes from the partial index.
        with self.connect() as db:
            while True:
                with db.transaction():
                    old = db.execute(
                        """SELECT pot,account_id,source_id,position,event_id,event FROM ledger_event
                           WHERE event IS NOT NULL LIMIT 1 FOR UPDATE"""
                    ).fetchone()
                    if old is None:
                        db.execute("SET LOCAL statement_timeout = 0")
                        db.execute(
                            "ALTER TABLE ledger_event VALIDATE CONSTRAINT ledger_event_sealed"
                        )
                        return
                    *identity, record = old
                    key_id, sealed = keys.seal(record, identity)
                    db.execute(
                        """UPDATE ledger_event SET event=NULL,payload_key_id=%s,payload_ciphertext=%s
                           WHERE (pot,account_id,source_id,position,event_id)=(%s,%s,%s,%s,%s)""",
                        (key_id, sealed, *identity),
                    )

    def reader_binding(self, token_hash):
        with self.connect() as db:
            row = db.execute(
                "SELECT pot, account_id, source_id FROM ledger_reader_grant WHERE token_sha256=%s",
                (token_hash,),
            ).fetchone()
            return Binding(*row) if row else None

    def status(self):
        with self.connect() as db:
            row = db.execute(
                "SELECT active FROM ledger_binding WHERE (pot,account_id,source_id)=(%s,%s,%s)",
                self.key,
            ).fetchone()
            if row is None:
                raise RuntimeError("binding has not been provisioned")
            return row[0]

    def apply_access_check(
        self, check: AccessCheck | AccessCheckStart | AccessCheckResult
    ):
        if (check.feed_id, check.account_id, check.source_id) != self.key:
            raise ValueError("access check belongs to another binding")
        with self.connect() as db:
            row = db.execute(
                """SELECT active,grant_version,erased_at,accept_from FROM ledger_binding
                                WHERE (pot,account_id,source_id)=(%s,%s,%s) FOR UPDATE""",
                self.key,
            ).fetchone()
            if row is None:
                raise ValueError("unprovisioned feed")
            active, version, erased_at, accept_from = row
            if erased_at is not None:
                return
            if isinstance(check, AccessCheckStart):
                # Earlier queued pauses have been applied here. An operator may also
                # have reauthorized the stream while this marker was still in transit.
                start_version = (
                    version if active and accept_from == check.accept_from else None
                )
                db.execute(
                    """INSERT INTO ledger_delivery
                       (pot,account_id,source_id,delivery,disposition,access_check_version)
                       VALUES (%s,%s,%s,%s,'recovery_check_start',%s) ON CONFLICT DO NOTHING""",
                    (*self.key, check.event_id, start_version),
                )
                return
            # Commit the receipt and access decision together, including stale decisions.
            receipt = db.execute(
                """INSERT INTO ledger_delivery(pot,account_id,source_id,delivery,disposition)
                                    VALUES (%s,%s,%s,%s,'recovery_check') ON CONFLICT DO NOTHING RETURNING 1""",
                (*self.key, check.event_id),
            ).fetchone()
            if not receipt or not active:
                return
            if isinstance(check, AccessCheckResult):
                start = db.execute(
                    """SELECT access_check_version FROM ledger_delivery
                       WHERE (pot,account_id,source_id,delivery)=(%s,%s,%s,%s)""",
                    (*self.key, check.start_receipt_id),
                ).fetchone()
                if start is None:
                    # Roll back the result receipt and leave the FIFO head for repair.
                    raise ValueError("missing start receipt for GitHub access check")
                expected_version = start[0]
            else:
                expected_version = check.grant_version
            if version == expected_version:
                # Provider webhook / operator changes invalidate outstanding checks. Consecutive
                # recovery observations in that same authorization epoch follow FIFO order.
                db.execute(
                    """UPDATE ledger_binding SET capture_paused=%s
                              WHERE (pot,account_id,source_id)=(%s,%s,%s) AND capture_paused<>%s""",
                    (not check.allowed, *self.key, not check.allowed),
                )

    def append_delivery(self, envelope: Envelope):
        if (envelope.feed_id, envelope.account_id, envelope.source_id) != self.key:
            raise ValueError("queue envelope belongs to another binding")
        with self.connect() as db:
            row = db.execute(
                "SELECT active,position,capture_paused,accept_from,erased_at FROM ledger_binding WHERE (pot,account_id,source_id)=(%s,%s,%s) FOR UPDATE",
                self.key,
            ).fetchone()
            if row is None:
                raise ValueError("unprovisioned feed")
            active, previous_position, paused, accept_from, erased_at = row
            if erased_at is not None:
                return
            revoke = envelope.access == "revoke"
            disposition = "captured"
            if not active:
                disposition = "binding_disabled"
            elif accept_from is not None and envelope.received_at < accept_from:
                disposition = "prior_authorization"
            elif paused and not revoke:
                disposition = "capture_paused"
            # Namespace v1 receipts so a redelivery of a legacy normalized row can preserve the raw body.
            key = envelope.event_id
            # A fresh callback may complete a receipt skipped during a temporary pause.
            # Keep the latest skipped timestamp so replaying its queued copy cannot do so.
            receipt = db.execute(
                """INSERT INTO ledger_delivery (pot,account_id,source_id,delivery,event_id,received_at,disposition)
                   VALUES (%s,%s,%s,%s,%s,%s,%s)
                   ON CONFLICT (pot,account_id,source_id,delivery) DO UPDATE
                   SET disposition=EXCLUDED.disposition, received_at=EXCLUDED.received_at
                   WHERE ledger_delivery.disposition='capture_paused'
                     AND EXCLUDED.disposition IN ('capture_paused','captured')
                     AND EXCLUDED.received_at > ledger_delivery.received_at
                     AND (%s::timestamptz IS NULL OR ledger_delivery.received_at >= %s)
                   RETURNING 1""",
                (
                    *self.key,
                    key,
                    key,
                    envelope.received_at,
                    disposition,
                    accept_from,
                    accept_from,
                ),
            ).fetchone()
            if not receipt or disposition != "captured":
                return
            position = previous_position + 1
            key_id, sealed = payload_keys().seal(
                envelope.feed_record(), (*self.key, position, key)
            )
            written = db.execute(
                """INSERT INTO ledger_event (pot,account_id,source_id,position,event_id,payload_key_id,payload_ciphertext)
                   VALUES (%s,%s,%s,%s,%s,%s,%s)
                   ON CONFLICT (pot,account_id,source_id,event_id) DO NOTHING""",
                (*self.key, position, key, key_id, sealed),
            )
            if written.rowcount == 0:
                # A retained event can outlive its receipt. Only a new event advances replay.
                return
            github_pause = revoke and envelope.provider == "github"
            db.execute(
                """UPDATE ledger_binding SET position=%s, active=NOT %s, capture_paused=%s,
                   grant_version=grant_version+%s WHERE (pot,account_id,source_id)=(%s,%s,%s)""",
                (
                    position,
                    revoke and not github_pause,
                    github_pause,
                    int(revoke),
                    *self.key,
                ),
            )

    def captured_position(self):
        with self.connect() as db:
            row = db.execute(
                """SELECT position FROM ledger_binding
                   WHERE (pot,account_id,source_id)=(%s,%s,%s) AND active""",
                self.key,
            ).fetchone()
            if row is None:
                raise PermissionError("inactive binding")
            return row[0]

    def page(self, after: int, limit: int):
        with self.connect() as db:
            db.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            row = db.execute(
                "SELECT active,position,retained_after FROM ledger_binding WHERE (pot,account_id,source_id)=(%s,%s,%s)",
                self.key,
            ).fetchone()
            if row is None or not row[0]:
                raise PermissionError("inactive binding")
            if after < row[2]:
                raise CursorExpired(row[2])
            if after > row[1]:
                raise ValueError("cursor outside feed")
            # Select sizes before transferring bodies. A single oversized delivery must still move the cursor.
            rows = db.execute(
                """WITH candidates AS MATERIALIZED (
                     SELECT position, octet_length(payload_ciphertext) AS bytes FROM ledger_event
                     WHERE (pot,account_id,source_id)=(%s,%s,%s) AND position>%s
                     ORDER BY position LIMIT %s
                   ), budget AS (
                     SELECT position, row_number() OVER w AS n, sum(bytes) OVER w AS total
                     FROM candidates WINDOW w AS (ORDER BY position)
                   )
                   SELECT e.position,e.event_id,e.payload_key_id,e.payload_ciphertext
                   FROM budget b JOIN ledger_event e USING(position)
                   WHERE (e.pot,e.account_id,e.source_id)=(%s,%s,%s) AND (b.n=1 OR b.total<=2097152)
                   ORDER BY e.position""",
                (*self.key, after, limit, *self.key),
            ).fetchall()
            cursor = rows[-1][0] if rows else after
            high_water = row[1]
            if (
                (not rows and after < high_water)
                or (
                    cursor < high_water
                    and not db.execute(
                        "SELECT 1 FROM ledger_event WHERE (pot,account_id,source_id,position)=(%s,%s,%s,%s)",
                        (*self.key, cursor + 1),
                    ).fetchone()
                )
                or cursor > high_water
                or any(
                    record[0] != expected
                    for expected, record in enumerate(rows, start=after + 1)
                )
            ):
                raise ReplayGap("missing committed event position")
        return {
            "events": [
                redact_revocation(
                    payload_keys().open(key_id, sealed, (*self.key, position, event_id))
                )
                for position, event_id, key_id, sealed in rows
            ],
            "next_cursor": str(cursor),
            "has_more": cursor < high_water,
        }
