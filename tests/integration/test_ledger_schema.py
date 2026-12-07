"""Migration, receipt identity and commit-order regressions against disposable PostgreSQL."""

# ruff: noqa: S101
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
import os
from threading import Event
import time
from uuid import uuid4

import pytest

pytestmark = pytest.mark.skipif(
    not os.getenv("POTPIE_TEST_LEDGER_DSN"), reason="requires disposable PostgreSQL"
)


@pytest.fixture
def store(ledger_keyring):
    import psycopg
    from psycopg import sql
    from psycopg.conninfo import make_conninfo
    from event_ledger.store import Binding, Store

    dsn = os.environ["POTPIE_TEST_LEDGER_DSN"]
    schema = "receipts_" + uuid4().hex
    with psycopg.connect(dsn, autocommit=True) as db:
        db.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        try:
            target = Store(
                make_conninfo(dsn, options=f"-c search_path={schema}"),
                Binding("feed", "account", "source"),
            )
            target.migrate()
            yield target
        finally:
            db.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


def webhook(store, delivery):
    from event_ledger.envelope import Envelope

    feed, account, source = store.key
    return Envelope(
        feed_id=feed,
        account_id=account,
        source_id=source,
        provider="example",
        delivery_id=delivery,
        event_type="change",
        raw_payload="{}",
    )


def test_upgrade_attributes_first_linked_receipt_per_event(store):
    from event_ledger.store import Binding, Store

    other = Store(store.dsn, Binding("another-feed", *store.key[1:]))
    other.migrate()
    linked, unlinked, unknown = (
        webhook(store, label) for label in ("linked", "scan", "old")
    )
    for event in (linked, unlinked, unknown):
        store.append_delivery(event)
    start = datetime(2025, 1, 1, tzinfo=UTC)
    with store.connect() as db:
        # Reproduce the prior view on populated tables. The original pilot stored delivery GUIDs.
        db.execute("""CREATE OR REPLACE VIEW ledger_capture_log AS
            SELECT e.pot AS feed_id,e.account_id,e.source_id,e.position,e.event_id,
                   d.received_at,e.captured_at,e.captured_via
            FROM ledger_event e LEFT JOIN ledger_delivery d
            ON (e.pot,e.account_id,e.source_id,e.event_id)=(d.pot,d.account_id,d.source_id,d.delivery)""")
        db.execute("DELETE FROM ledger_delivery")
        with db.cursor() as cur:
            cur.executemany(
                """INSERT INTO ledger_delivery
                (pot,account_id,source_id,delivery,event_id,received_at)
                VALUES (%s,%s,%s,%s,%s,%s)""",
                [
                    (
                        *store.key,
                        "webhook-guid",
                        linked.event_id,
                        start + timedelta(hours=1),
                    ),
                    (*store.key, unlinked.event_id, linked.event_id, start),
                    (*store.key, unknown.event_id, None, start),
                    (
                        *other.key,
                        "foreign-guid",
                        linked.event_id,
                        start - timedelta(days=1),
                    ),
                ],
            )
        query = "SELECT event_id, received_at FROM ledger_capture_log WHERE feed_id=%s ORDER BY position"
        assert db.execute(query, (store.key[0],)).fetchall() == [
            (linked.event_id, None),
            (unlinked.event_id, start),
            (unknown.event_id, start),
        ]
    store.migrate()
    store.migrate()
    with store.connect() as db:
        assert db.execute(query, (store.key[0],)).fetchall() == [
            (linked.event_id, start),
            (unlinked.event_id, None),
            (unknown.event_id, None),
        ]
        # If the primary-key receipt also exists, the oldest explicitly linked receipt wins.
        db.execute(
            """INSERT INTO ledger_delivery(pot,account_id,source_id,delivery,event_id,received_at)
                   VALUES (%s,%s,%s,%s,%s,%s)""",
            (*store.key, linked.event_id, linked.event_id, start + timedelta(days=1)),
        )
        assert db.execute(query, (store.key[0],)).fetchone() == (linked.event_id, start)


def test_redelivery_after_missing_receipt_preserves_event_and_cursor(store):
    event = webhook(store, "repeat")
    store.append_delivery(event)
    with store.connect() as db:
        original = db.execute(
            "SELECT position, payload_ciphertext, captured_at FROM ledger_event"
        ).fetchone()
        db.execute("DELETE FROM ledger_delivery")
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(store.append_delivery, [event] * 8))
    with store.connect() as db:
        assert db.execute(
            "SELECT position, payload_ciphertext, captured_at FROM ledger_event"
        ).fetchall() == [original]
        assert db.execute("SELECT count(*) FROM ledger_delivery").fetchone() == (1,)
    assert store.captured_position() == 1
    assert store.page(1, 10)["events"] == []
    store.append_delivery(webhook(store, "next"))
    assert store.page(1, 10)["next_cursor"] == "2"


@pytest.mark.parametrize("rollback", [False, True], ids=["commit", "rollback"])
def test_concurrent_writer_cannot_publish_past_uncommitted_position(
    store, monkeypatch, rollback
):
    from psycopg.conninfo import make_conninfo
    from event_ledger.payloads import payload_keys
    from event_ledger.store import Binding, Store

    first, second = webhook(store, "first"), webhook(store, "second")
    tag = "writer_" + uuid4().hex
    follower = Store(
        make_conninfo(store.dsn, application_name=tag), Binding(*store.key)
    )
    locked, release = Event(), Event()
    keys = payload_keys()
    seal = keys.seal

    def hold_first(record, identity):
        if identity[-1] == first.event_id:
            locked.set()
            assert release.wait(8)
            if rollback:
                raise RuntimeError("forced writer rollback")
        return seal(record, identity)

    monkeypatch.setattr(keys, "seal", hold_first)
    with ThreadPoolExecutor(max_workers=2) as pool, store.connect() as observer:
        observer.autocommit = True
        a = pool.submit(store.append_delivery, first)
        try:
            assert locked.wait(4)
            b = pool.submit(follower.append_delivery, second)
            deadline = time.monotonic() + 2.5
            while not observer.execute(
                "SELECT EXISTS (SELECT 1 FROM pg_stat_activity WHERE application_name=%s AND wait_event_type='Lock')",
                (tag,),
            ).fetchone()[0]:
                assert time.monotonic() < deadline, (
                    "second writer never waited on the binding"
                )
                time.sleep(0.015)
            assert observer.execute(
                "SELECT position FROM ledger_binding"
            ).fetchall() == [(0,)]
            assert observer.execute("SELECT count(*) FROM ledger_event").fetchone() == (
                0,
            )
        finally:
            release.set()
        if rollback:
            with pytest.raises(RuntimeError, match="forced writer rollback"):
                a.result()
        else:
            a.result()
        b.result()
    expected = [second] if rollback else [first, second]
    page = store.page(0, 10)
    assert [e["event_id"] for e in page["events"]] == [e.event_id for e in expected]
    assert page["next_cursor"] == str(len(expected)) and not page["has_more"]
    with store.connect() as db:
        assert db.execute("SELECT count(*) FROM ledger_delivery").fetchone() == (
            len(expected),
        )


@pytest.mark.parametrize(
    ("missing", "after"), [(1, 0), (2, 0), (3, 2)], ids=["prefix", "middle", "tail"]
)
def test_replay_gap_preserves_consumer_cursor_until_repair(
    store, tmp_path, missing, after
):
    from contextlib import closing
    import secrets

    from fastapi.testclient import TestClient
    import httpx2

    from event_ledger.app import build_app
    from event_ledger.store import Binding
    from potpie.runtime.ledger_follow import (
        journal_cursor,
        open_journal,
        publish_page,
        sync_page,
    )

    items = [webhook(store, str(i)) for i in range(1, 4)]
    for item in items:
        store.append_delivery(item)
    reader = secrets.token_urlsafe(32)
    feed, _, source = store.key
    app = build_app(Binding(*store.key), store, reader)
    with (
        TestClient(app, headers={"Authorization": "Bearer " + reader}) as client,
        closing(open_journal(tmp_path / "journal.sqlite3")) as local,
    ):
        if after:
            page = store.page(0, after)
            publish_page(
                local, page, "0", source, pytest.fail, pytest.fail, feed_id=feed
            )
        with store.connect() as db:
            row = db.execute(
                """DELETE FROM ledger_event WHERE position=%s
                RETURNING pot,account_id,source_id,position,event_id,payload_key_id,payload_ciphertext,captured_at""",
                (missing,),
            ).fetchone()
        with pytest.raises(httpx2.HTTPStatusError) as failure:
            sync_page(local, client, feed, source, pytest.fail, pytest.fail)
        assert failure.value.response.status_code == 503
        assert set(failure.value.response.json()) == {"detail"}
        assert journal_cursor(local) == str(after)
        assert local.execute("SELECT count(*) FROM inbox").fetchone()[0] == after
        with store.connect() as db:
            db.execute(
                """INSERT INTO ledger_event
                (pot,account_id,source_id,position,event_id,payload_key_id,payload_ciphertext,captured_at)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s)""",
                row,
            )
        assert sync_page(local, client, feed, source, pytest.fail, pytest.fail) == (
            0,
            False,
        )
        assert journal_cursor(local) == "3"
        assert local.execute("SELECT count(*) FROM inbox").fetchone() == (3,)


def test_older_revocations_drop_provider_content_on_write_and_replay(store):
    import json

    from event_ledger.payloads import payload_keys
    from event_ledger.transport import unpack

    # An earlier receiver could have queued the signed body before access was revoked.
    marker = webhook(store, "removed")
    wire = {
        **marker.model_dump(mode="json"),
        "access": "revoke",
        "raw_payload": '{"text":"restricted"}',
    }
    store.append_delivery(unpack(json.dumps(wire)))
    keys = payload_keys()
    identity = (*store.key, 1, marker.event_id)
    with store.connect() as db:
        key_id, ciphertext = db.execute(
            "SELECT payload_key_id,payload_ciphertext FROM ledger_event"
        ).fetchone()
        record = keys.open(key_id, ciphertext, identity)
        assert (record["access"], record["raw_payload"]) == ("revoke", "{}")
        assert db.execute("SELECT active FROM ledger_binding").fetchone() == (False,)

        # Model an already-encrypted historical row on a subsequently reauthorized feed.
        old_key, old_ciphertext = keys.seal(
            {**wire, "event_id": marker.event_id}, identity
        )
        db.execute(
            "UPDATE ledger_event SET payload_key_id=%s,payload_ciphertext=%s",
            (old_key, old_ciphertext),
        )
        db.execute("UPDATE ledger_binding SET active=true")
    assert store.page(0, 1)["events"] == [record]


def test_existing_schema_owner_preflight_and_replay(monkeypatch, ledger_keyring):
    import secrets

    import psycopg
    from psycopg import sql
    from psycopg.conninfo import conninfo_to_dict, make_conninfo
    from event_ledger.existing_schema import run
    from event_ledger.store import Binding, Store

    dsn = os.environ["POTPIE_TEST_LEDGER_DSN"]
    target = conninfo_to_dict(dsn)
    if not os.environ.get("PGSSLROOTCERT") or target.get("sslmode") != "verify-full":
        pytest.skip("requires the integration job's verified TLS PostgreSQL server")
    schema = "upgrade_" + uuid4().hex
    owner, reader = schema + "_owner", schema + "_reader"
    password = secrets.token_urlsafe(24)
    binding = Binding("original", "github:1", "github:2")
    with psycopg.connect(dsn, autocommit=True) as admin:
        for role in (owner, reader):
            admin.execute(
                sql.SQL("CREATE ROLE {} LOGIN PASSWORD {}").format(
                    sql.Identifier(role), sql.Literal(password)
                )
            )
        try:
            admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
            for role, permissions in ((owner, "CREATE, USAGE"), (reader, "USAGE")):
                admin.execute(
                    sql.SQL("GRANT {} ON SCHEMA {} TO {}").format(
                        sql.SQL(permissions),
                        sql.Identifier(schema),
                        sql.Identifier(role),
                    )
                )
            schema_dsn = make_conninfo(
                dsn, password=password, options=f"-c search_path={schema}"
            )
            owner_dsn = make_conninfo(schema_dsn, user=owner)
            store = Store(owner_dsn, binding)
            store.migrate()
            with store.connect() as db:
                db.execute(
                    "ALTER TABLE ledger_event DROP CONSTRAINT ledger_event_sealed"
                )
                db.execute(
                    "INSERT INTO ledger_event(pot,account_id,source_id,position,event_id,event) VALUES (%s,%s,%s,1,'one','{}')",
                    store.key,
                )
                db.execute("UPDATE ledger_binding SET position=1")
                db.execute("DROP TABLE ledger_reader_grant")
            for name, value in {
                "DATABASE_URL": owner_dsn,
                "PGHOST": target["host"],
                "PGPORT": target.get("port", "5432"),
                "PGDATABASE": target["dbname"],
                "LEDGER_DB_SCHEMA": schema,
                "LEDGER_RUNTIME_ROLE": reader,
                "LEDGER_PROVIDERS": "github",
                "LEDGER_FEED_ID": "wrong-feed",
                "LEDGER_ACCOUNT_ID": binding.account,
                "LEDGER_SOURCE_ID": binding.source,
            }.items():
                monkeypatch.setenv(name, value)
            with pytest.raises(RuntimeError, match="active legacy binding"):
                run(apply=True)
            monkeypatch.setenv("LEDGER_FEED_ID", binding.feed_id)
            run(apply=False)
            with store.connect() as db:
                assert db.execute(
                    "SELECT event IS NOT NULL, to_regclass('ledger_reader_grant') FROM ledger_event"
                ).fetchone() == (True, None)
            run(apply=True)
            run(apply=True)
            # Exercise the standalone migration path with the same existing schema and separate logins.
            with store.connect() as db:
                db.execute(
                    sql.SQL("REVOKE SELECT ON ledger_reader_grant FROM {}").format(
                        sql.Identifier(reader)
                    )
                )
            store.migrate(runtime_role=reader)
            runtime = Store(make_conninfo(schema_dsn, user=reader), binding)
            with runtime.connect() as db:
                assert db.execute(
                    "SELECT count(*) FROM ledger_reader_grant"
                ).fetchone() == (0,)
            assert runtime.page(0, 10) == {
                "events": [{}],
                "next_cursor": "1",
                "has_more": False,
            }
            with runtime.connect() as db:
                assert db.execute(
                    "SELECT count(*) FROM ledger_event WHERE event IS NULL AND payload_ciphertext IS NOT NULL"
                ).fetchone() == (1,)
                assert db.execute(
                    "SELECT has_table_privilege(current_user,'ledger_reader_grant','INSERT')"
                ).fetchone() == (False,)
        finally:
            admin.execute(
                sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(
                    sql.Identifier(schema)
                )
            )
            admin.execute(
                sql.SQL("DROP ROLE {}, {}").format(
                    sql.Identifier(owner), sql.Identifier(reader)
                )
            )


def test_reinstall_replays_every_event_even_with_a_plausible_old_cursor(
    store, tmp_path
):
    from contextlib import closing
    import secrets
    from fastapi.testclient import TestClient
    from event_ledger.app import build_app
    from event_ledger.store import Binding, Store
    from potpie.runtime.ledger_follow import open_journal, sync_page

    feed, _, source = store.key
    token = secrets.token_urlsafe(32)
    second = Store(store.dsn, Binding(feed, "reinstalled", source))
    second.migrate()
    with closing(open_journal(tmp_path / "journal")) as local:
        for current, ids in [(store, [1, 2, 3]), (second, [4, 5, 6, 7])]:
            for number in ids:
                current.append_delivery(webhook(current, str(number)))
            app = build_app(Binding(*current.key), current, token)
            with TestClient(app, headers={"Authorization": "Bearer " + token}) as http:
                for _ in range(2):
                    assert sync_page(
                        local, http, feed, source, pytest.fail, pytest.fail
                    ) == (0, False)
            assert local.execute("SELECT cursor FROM progress").fetchone() == (
                str(len(ids)),
            )
            assert [
                r[0]
                for r in local.execute(
                    "SELECT json_extract(envelope,'$.delivery_id') FROM inbox ORDER BY rowid"
                )
            ] == list(map(str, ids))


def test_recovery_restarts_at_throttled_page_and_revokes_a_missing_installation(
    store, monkeypatch
):
    from event_ledger import recovery
    from event_ledger.store import Binding, Store
    import httpx

    binding = Binding("feed", "github:10", "github:99")
    current = Store(store.dsn, binding)
    current.migrate()
    monkeypatch.setattr(
        recovery, "app_headers", lambda *_: {"Authorization": "Bearer fixture"}
    )
    phase = "throttle"
    history = []

    def provider(req):
        path = req.url.path
        if path == "/app/installations/10":
            return (
                httpx.Response(404)
                if phase == "uninstalled"
                else httpx.Response(200, json={"suspended_at": None})
            )
        if path.endswith("/access_tokens"):
            return httpx.Response(201, json={"token": "installation-token"})
        if path == "/installation/repositories":
            assert req.headers["Authorization"] == "Bearer installation-token"
            return httpx.Response(
                200, json={"repositories": [{"id": 99, "private": False}]}
            )
        history.append((req.method, req.url.query))
        if req.method == "POST":
            assert req.url.path.endswith("/73/attempts")
            return httpx.Response(202)
        if "cursor" in req.url.params:
            return (
                httpx.Response(429, headers={"Retry-After": "6000"})
                if phase == "throttle"
                else httpx.Response(200, json=[])
            )
        return httpx.Response(
            200,
            headers={
                "Link": '<https://api.github.com/app/hook/deliveries?cursor=next>; rel="next"'
            },
            json=[
                {
                    "guid": "retry",
                    "id": 73,
                    "status_code": 503,
                    "installation_id": 10,
                    "repository_id": 99,
                    "delivered_at": (
                        datetime.now(UTC) - timedelta(hours=71)
                    ).isoformat(),
                }
            ],
        )

    with (
        current.connect() as db,
        httpx.Client(
            base_url="https://api.github.com", transport=httpx.MockTransport(provider)
        ) as http,
    ):
        db.autocommit = True

        def run():
            recovery.recover_binding(http, db, current.key, "github-app:17", "17", None)

        run()
        state = db.execute(
            "SELECT recovery_state FROM ledger_binding WHERE account_id='github:10'"
        ).fetchone()[0]
        assert state["attempts"]["retry"][1] == 73 and state["url"].endswith(
            "cursor=next"
        )
        run()
        assert (
            len(history) == 2
        )  # The persisted cooldown prevents another provider call.
        db.execute("UPDATE ledger_provider_quota SET retry_at=now()")
        phase = "resume"
        run()
        assert history == [
            ("GET", b"per_page=100"),
            ("GET", b"cursor=next"),
            ("GET", b"cursor=next"),
            ("POST", b""),
        ]
        assert db.execute(
            "SELECT recovery_state FROM ledger_binding WHERE account_id='github:10'"
        ).fetchone() == (None,)
        phase = "uninstalled"
        run()
        with pytest.raises(PermissionError):
            current.page(0, 10)
        assert store.status()  # Other bindings remain authorized.
