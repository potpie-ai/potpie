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
                assert not db.execute(
                    "SELECT has_column_privilege(current_user,'ledger_delivery','delivery','UPDATE')"
                ).fetchone()[0]
            runtime.append_delivery(webhook(runtime, "restricted-writer"))
            assert runtime.captured_position() == 2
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
                if current is second:
                    old = local.execute("SELECT value FROM stream_instance").fetchone()[
                        0
                    ]
                    conflict = http.get(
                        f"/v1/feeds/{feed}/streams/{source}/events",
                        params={"after": "3", "after_instance": old},
                    )
                    assert conflict.status_code == 409
                    assert conflict.json()["detail"]["code"] == "stream_changed"
                    assert "events" not in conflict.json()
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

        pending = []

        def run(send=current.apply_access_check):
            recovery.recover_binding(
                http, db, current.key, "github-app:17", "17", None, send
            )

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
        (outstanding,) = db.execute(
            "SELECT recovery_state FROM ledger_binding WHERE account_id='github:10'"
        ).fetchone()
        # GitHub accepted the POST but this provider double never sends its callback.
        assert (
            outstanding["url"] is None
            and outstanding["awaiting_writer"]["retry"][1] == 73
        )
        phase = "uninstalled"
        run(pending.append)
        assert current.page(0, 10)["next_cursor"] == "0"
        assert not db.execute(
            "SELECT capture_paused FROM ledger_binding WHERE account_id='github:10'"
        ).fetchone()[0]
        for check in pending:
            current.apply_access_check(check)
        pending.clear()
        assert db.execute(
            "SELECT capture_paused FROM ledger_binding WHERE account_id='github:10'"
        ).fetchone() == (True,)
        phase = "restored"
        run()
        assert db.execute(
            "SELECT active, capture_paused FROM ledger_binding WHERE account_id='github:10'"
        ).fetchone() == (True, False)
        assert store.status()  # Other bindings remain authorized.


def test_shared_receiver_grants_queue_readiness_and_scoped_erasure(
    store, monkeypatch, tmp_path
):
    import hashlib
    import hmac
    import json
    import secrets
    from fastapi.testclient import TestClient
    from event_ledger import admin, service
    from event_ledger.store import Binding, Store
    from event_ledger.transport import QueueTransport

    bindings = [
        Binding("team", "github:1", "github:10"),
        Binding("team", "github:1", "github:11"),
        Binding("team", "github:2", "github:10"),
    ]
    key = secrets.token_hex(32)
    queued = []

    class Queue:
        available = True

        def get_queue_attributes(self, *, QueueUrl, AttributeNames):
            assert (QueueUrl, AttributeNames) == (
                "fixture",
                ["FifoQueue", "RedrivePolicy"],
            )
            if not self.available:
                raise TimeoutError
            return {"Attributes": {"FifoQueue": "true"}}

        def send_message(
            self, *, QueueUrl, MessageBody, MessageGroupId, MessageDeduplicationId
        ):
            queued.append(json.loads(MessageBody))

    queue = Queue()
    monkeypatch.setattr(
        service.QueueTransport, "from_env", lambda: QueueTransport(queue, "fixture")
    )
    monkeypatch.setattr(service, "runtime_dsn", lambda: store.dsn)
    monkeypatch.setenv("DATABASE_URL", store.dsn)
    monkeypatch.delenv("DATABASE_ADMIN_SECRET_ARN", raising=False)
    monkeypatch.delenv("LEDGER_READER_AUTH", raising=False)
    monkeypatch.setenv("LEDGER_PROVIDERS", "github")
    monkeypatch.setenv("GITHUB_WEBHOOK_SECRET", key)
    monkeypatch.setenv(
        "GITHUB_BINDINGS",
        json.dumps(
            [
                {"feed_id": b.feed_id, "account_id": b.account, "source_id": b.source}
                for b in bindings
            ]
        ),
    )
    tokens = []
    for index, binding in enumerate(bindings):
        Store(store.dsn, binding).migrate()
        token = secrets.token_urlsafe(32)
        token_file = tmp_path / str(index)
        token_file.write_text(token)
        admin.main(
            [
                "issue",
                "--feed",
                binding.feed_id,
                "--account",
                binding.account,
                "--source",
                binding.source,
                "--reader",
                "a",
                "--token-file",
                str(token_file),
            ]
        )
        tokens.append(token)

    from event_ledger.registry import provision_registrations

    provision_registrations([Store(store.dsn, b) for b in bindings])

    with TestClient(service.create_app()) as client:

        def post(installation, repository, kind="push", **fields):
            body = json.dumps(
                {
                    "installation": {"id": installation},
                    "repository": {"id": repository, "private": False},
                    **fields,
                }
            ).encode()
            return client.post(
                "/webhooks/github",
                content=body,
                headers={
                    "x-hub-signature-256": "sha256="
                    + hmac.new(key.encode(), body, hashlib.sha256).hexdigest(),
                    "x-github-event": kind,
                    "x-github-delivery": str(uuid4()),
                },
            )

        assert client.get("/healthz").status_code == 200
        queue.available = False
        assert (
            client.get("/healthz").status_code == 503
            and client.get("/livez").status_code == 200
        )
        queue.available = True
        assert client.get("/healthz").status_code == 200
        for account, repo in ((1, 10), (1, 11), (2, 10), (2, 11)):
            assert post(account, repo).status_code == 204
        assert [(e["account_id"], e["source_id"]) for e in queued] == [
            (b.account, b.source) for b in bindings
        ]
        from event_ledger.envelope import Envelope

        for row, binding in zip(queued, bindings, strict=True):
            Store(store.dsn, binding).append_delivery(Envelope.model_validate(row))

        def events(index, token):
            return client.get(
                f"/v1/feeds/team/streams/{bindings[index].source}/events",
                headers={"Authorization": "Bearer " + token},
            )

        for index, tok in enumerate(tokens):
            assert (
                events(index, tok).json()["events"][0]["account_id"]
                == bindings[index].account
            )
        assert events(1, tokens[0]).status_code == 403
        assert post(1, 10, "installation", action="suspend").status_code == 204
        assert [
            (e["account_id"], e["source_id"], e["raw_payload"]) for e in queued[3:]
        ] == [(b.account, b.source, "{}") for b in bindings[:2]]
        flags = ["--feed", "team", "--account", "github:1", "--source", "github:10"]
        replacement = secrets.token_urlsafe(32)
        path = tmp_path / "replacement"
        path.write_text(replacement)
        admin.main(["issue", *flags, "--reader", "a", "--token-file", str(path)])
        assert (
            events(0, tokens[0]).status_code == 401
            and events(0, replacement).status_code == 200
        )
        admin.main(["revoke", *flags, "--reader", "a"])
        assert events(0, replacement).status_code == 401
        with store.connect() as db:
            db.execute(
                "UPDATE ledger_binding SET active=false WHERE pot='team' AND account_id='github:1' AND source_id='github:10'"
            )
        admin.main(["resume", *flags, "--confirm-reauthorized"])
        with store.connect() as db:
            assert db.execute(
                "SELECT active,capture_paused FROM ledger_binding WHERE pot='team' AND account_id='github:1' AND source_id='github:10'"
            ).fetchone() == (True, True)
        late = {**queued[0], "delivery_id": "arrived-after-reauthorization"}
        Store(store.dsn, bindings[0]).append_delivery(Envelope.model_validate(late))
        with store.connect() as db:
            assert db.execute(
                "SELECT count(*) FROM ledger_delivery WHERE disposition='prior_authorization'"
            ).fetchone() == (1,)
        with monkeypatch.context() as wrong:
            wrong.setenv("LEDGER_REGISTRY_NAMESPACE", "wrong-registry")
            with pytest.raises(FileNotFoundError):
                admin.main(["erase", *flags, "--confirm-erase"])
        assert Store(store.dsn, bindings[0]).status()
        admin.main(["erase", *flags, "--confirm-erase"])
        before = len(queued)
        assert post(1, 10).status_code == 204 and len(queued) == before
        assert post(1, 11).status_code == 204 and len(queued) == before + 1
        erased = Store(store.dsn, bindings[0])
        erased.migrate()
        erased.append_delivery(Envelope.model_validate(queued[0]))
        assert not erased.status()
        with pytest.raises(ValueError, match="erased"):
            admin.main(["resume", *flags, "--confirm-reauthorized"])
        assert events(2, tokens[2]).json()["next_cursor"] == "1"
        with erased.connect() as db:
            assert db.execute(
                "SELECT count(*) FROM ledger_event WHERE (pot,account_id,source_id)=(%s,%s,%s)",
                erased.key,
            ).fetchone() == (0,)


def test_reader_snapshot_does_not_block_behind_writer_and_pool_is_reused(store):
    from event_ledger.store import Binding, Store, connection_pool

    store.append_delivery(webhook(store, "committed"))
    with connection_pool(store.dsn) as pool:
        reader = Store(store.dsn, Binding(*store.key), pool=pool)
        with reader.connect() as db:
            pid = db.execute("SELECT pg_backend_pid()").fetchone()
        with store.connect() as writer:
            writer.execute("SELECT position FROM ledger_binding FOR UPDATE")
            assert reader.page(0, 1)["next_cursor"] == "1"
        with reader.connect() as db:
            assert db.execute("SELECT pg_backend_pid()").fetchone() == pid


def test_expired_cursor_requires_consent_and_deduplicates_late_retries(
    store, tmp_path, monkeypatch
):
    from contextlib import closing
    import secrets
    from fastapi.testclient import TestClient
    from event_ledger import admin
    from event_ledger.store import Binding
    from event_ledger.app import build_app
    from potpie.runtime.ledger_follow import open_journal, sync_page, journal_cursor
    import httpx2

    monkeypatch.setenv("DATABASE_URL", store.dsn)
    monkeypatch.delenv("DATABASE_ADMIN_SECRET_ARN", raising=False)
    first, second = (webhook(store, s) for s in ["old", "retained"])
    store.append_delivery(first)
    store.append_delivery(second)
    with store.connect() as db:
        db.execute(
            "UPDATE ledger_event SET captured_at=now()-interval '2 days' WHERE position=1"
        )
    admin.main(
        [
            "expire",
            "--feed",
            store.key[0],
            "--account",
            store.key[1],
            "--source",
            store.key[2],
            "--days",
            "1",
        ]
    )
    store.append_delivery(first)
    token = secrets.token_urlsafe(32)
    with (
        TestClient(
            build_app(Binding(*store.key), store, token),
            headers={"Authorization": "Bearer " + token},
        ) as http,
        closing(open_journal(tmp_path / "local")) as local,
    ):
        with pytest.raises(httpx2.HTTPStatusError) as err:
            sync_page(local, http, store.key[0], store.key[2], pytest.fail, pytest.fail)
        assert err.value.response.status_code == 410 and journal_cursor(local) == "0"
        assert err.value.response.json()["detail"]["earliest_cursor"] == "1"
        assert sync_page(
            local,
            http,
            store.key[0],
            store.key[2],
            pytest.fail,
            pytest.fail,
            accept_expired=True,
        ) == (0, False)
        assert journal_cursor(local) == "2"
        assert local.execute("SELECT event_id FROM inbox").fetchall() == [
            (second.event_id,)
        ]


def test_fifo_access_checks_preserve_accepted_events_and_do_not_revive_stale_grants(
    store, monkeypatch
):
    import json
    from event_ledger import writer
    from event_ledger.envelope import AccessCheck, Envelope
    from event_ledger.store import Binding, Store
    from event_ledger.transport import QueueTransport

    binding = Binding("one", "github:17", "github:99")
    target = Store(store.dsn, binding)
    target.migrate()
    pending = []

    class Queue:
        def send_message(self, **kwargs):
            pending.append((kwargs["MessageBody"], kwargs["MessageGroupId"]))

    queue = QueueTransport(Queue(), "ingress.fifo")
    monkeypatch.setattr(writer, "runtime_dsn", lambda: store.dsn)
    route = dict(
        feed_id=binding.feed_id, account_id=binding.account, source_id=binding.source
    )
    merge = Envelope(
        **route,
        provider="github",
        delivery_id="merge",
        event_type="pull_request",
        raw_payload='{"test":"public"}',
    )
    pause = AccessCheck(**route, allowed=False, grant_version=1)
    resume = AccessCheck(**route, allowed=True, grant_version=1)
    held = merge.model_copy(update={"delivery_id": "while-paused"})
    after = merge.model_copy(update={"delivery_id": "after-resume"})
    revoke = merge.model_copy(
        update={
            "delivery_id": "remove",
            "event_type": "installation",
            "access": "revoke",
            "raw_payload": "{}",
        }
    )
    # All these requests arrive while the writer is offline, including both recovery observations.
    for item in [
        merge,
        pause,
        held,
        resume,
        after,
        revoke,
        resume.model_copy(update={"check_id": uuid4()}),
    ]:
        queue.send(item)
    assert target.captured_position() == 0
    for body, group in pending:
        writer.write_message(body, group)
        writer.write_message(body, group)
    rows = target.page(0, 10)["events"]
    assert [e["delivery_id"] for e in rows] == ["merge", "after-resume", "remove"]
    assert target.captured_position() == 3
    with target.connect() as db:
        assert db.execute(
            "SELECT capture_paused FROM ledger_binding WHERE pot='one'"
        ).fetchone() == (True,)
        assert db.execute(
            "SELECT disposition FROM ledger_delivery WHERE delivery=%s",
            (json.dumps(["github", "while-paused"], separators=(",", ":")),),
        ).fetchone() == ("capture_paused",)
        assert db.execute(
            "SELECT count(*) FROM ledger_delivery WHERE pot='one' AND disposition='recovery_check'"
        ).fetchone() == (3,)


@pytest.fixture
def signed_fifo(store, monkeypatch):
    import hashlib
    import hmac
    import json
    import boto3
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from event_ledger import writer
    from event_ledger.receiver import github_routes
    from event_ledger.store import Binding, Store
    from event_ledger.transport import QueueTransport

    if not os.getenv("POTPIE_TEST_SQS_ENDPOINT"):
        pytest.skip("requires a disposable SQS emulator")
    sqs = boto3.client(
        "sqs",
        endpoint_url=os.environ["POTPIE_TEST_SQS_ENDPOINT"],
        region_name="us-east-1",
        aws_access_key_id="testing",
        aws_secret_access_key="testing",  # noqa: S106 -- local emulator
    )
    url = sqs.create_queue(
        QueueName="ordered-" + uuid4().hex + ".fifo",
        Attributes={"FifoQueue": "true", "SqsManagedSseEnabled": "true"},
    )["QueueUrl"]
    try:
        transport = QueueTransport(sqs, url)
        transport.check()
        b = Binding("signed", "github:17", "github:99")
        target = Store(store.dsn, b)
        target.migrate()
        monkeypatch.setattr(writer, "runtime_dsn", lambda: store.dsn)
        secret = uuid4().hex
        app = FastAPI()
        app.include_router(github_routes(b, secret, transport.send))
        with TestClient(app) as client:

            def post(kind, body, delivery_id=None):
                raw = json.dumps(
                    {
                        "installation": {"id": 17},
                        "repository": {"id": 99, "private": False},
                        **body,
                    }
                ).encode()
                delivery_id = delivery_id or str(uuid4())
                response = client.post(
                    "/webhooks/github",
                    content=raw,
                    headers={
                        "x-github-event": kind,
                        "x-github-delivery": delivery_id,
                        "x-hub-signature-256": "sha256="
                        + hmac.new(secret.encode(), raw, hashlib.sha256).hexdigest(),
                    },
                )
                assert response.status_code == 204
                return delivery_id

            yield transport, target, post
    finally:
        sqs.delete_queue(QueueUrl=url)


def test_signed_merge_precedes_queued_pause_after_dispatcher_outage(
    signed_fifo, monkeypatch
):
    from threading import Event
    from time import monotonic
    from event_ledger import dispatcher
    from event_ledger.envelope import AccessCheck

    transport, target, post = signed_fifo
    sqs, url = transport.sqs, transport.url
    post("pull_request", {"action": "closed", "pull_request": {"merged": True}})
    transport.send(
        AccessCheck(
            feed_id=target.key[0],
            account_id=target.key[1],
            source_id=target.key[2],
            grant_version=1,
            allowed=False,
        )
    )
    post("push", {})
    assert target.captured_position() == 0
    batch = []

    class Consumer:
        def receive_message(self, **kwargs):
            reply = sqs.receive_message(**{**kwargs, "WaitTimeSeconds": 1})
            batch.extend(reply.get("Messages", []))
            return reply

        delete_message = sqs.delete_message

    def unavailable(*_):
        raise TimeoutError

    with monkeypatch.context() as patch:
        patch.setattr(dispatcher, "write_message", unavailable)
        dispatcher.dispatch_batch(Consumer(), url, Event())
    assert batch and target.captured_position() == 0
    for m in batch:
        sqs.change_message_visibility(
            QueueUrl=url, ReceiptHandle=m["ReceiptHandle"], VisibilityTimeout=0
        )
    deadline = monotonic() + 10
    with target.connect() as db:
        db.autocommit = True
        while not db.execute(
            "SELECT count(*) FROM ledger_delivery WHERE pot='signed' AND disposition='capture_paused'"
        ).fetchone()[0]:
            assert monotonic() < deadline
            dispatcher.dispatch_batch(Consumer(), url, Event())
    assert [e["event_type"] for e in target.page(0, 10)["events"]] == ["pull_request"]
    assert target.captured_position() == 1


@pytest.mark.parametrize(
    "pause_during_check", [False, True], ids=["fresh-resume", "stale-resume"]
)
def test_signed_pause_and_recovery_before_writer_restart(
    signed_fifo, monkeypatch, pause_during_check
):
    import json
    from threading import Event
    from time import monotonic
    import httpx
    from fastapi.testclient import TestClient
    from event_ledger import dispatcher, recovery
    from event_ledger.app import build_app
    from event_ledger.store import Binding

    monkeypatch.setattr(recovery, "ACCESS_RECEIPT_WAIT_SECONDS", 0)
    transport, target, post = signed_fifo

    def pause():
        post(
            "repository",
            {"action": "privatized", "repository": {"id": 99, "private": True}},
        )

    if not pause_during_check:
        pause()

    def provider(request):
        if request.url.path == "/app/installations/17":
            if pause_during_check:
                pause()
            return httpx.Response(200, json={"suspended_at": None})
        if request.url.path == "/app/installations/17/access_tokens":
            return httpx.Response(201, json={"token": "fixture"})
        if request.url.path == "/installation/repositories":
            return httpx.Response(
                200, json={"repositories": [{"id": 99, "private": False}]}
            )
        assert request.url.path == recovery.DELIVERIES and request.method == "GET"
        return httpx.Response(200, json=[])

    monkeypatch.setattr(recovery, "app_headers", lambda *_: {})
    with (
        target.connect() as db,
        httpx.Client(
            base_url="https://api.github.com", transport=httpx.MockTransport(provider)
        ) as http,
    ):
        db.autocommit = True
        recovery.recover_binding(
            http, db, target.key, "github-app:17", "17", None, transport.send
        )
        merge = post(
            "pull_request", {"action": "closed", "pull_request": {"merged": True}}
        )
        assert target.captured_position() == 0
        # Resume the real dispatcher only after the signed merge has returned 204.
        deadline = monotonic() + 10
        while not (
            receipt := db.execute(
                "SELECT disposition FROM ledger_delivery WHERE (pot,account_id,source_id,delivery)=(%s,%s,%s,%s)",
                (*target.key, json.dumps(["github", merge], separators=(",", ":"))),
            ).fetchone()
        ):
            assert monotonic() < deadline
            dispatcher.dispatch_batch(transport.sqs, transport.url, Event())
        assert receipt == ("capture_paused" if pause_during_check else "captured",)
        assert db.execute(
            "SELECT capture_paused FROM ledger_binding WHERE pot='signed'"
        ).fetchone() == (pause_during_check,)
    reader = uuid4().hex
    feed = build_app(Binding(*target.key), target, reader)
    with TestClient(feed, headers={"Authorization": "Bearer " + reader}) as client:
        path = "/v1/feeds/signed/streams/github:99/events"
        replay = client.get(path)
        assert replay.status_code == 200
        page = replay.json()
        events = page["events"]
        assert (
            client.get(path, params={"after": page["next_cursor"]}).json()["events"]
            == []
        )
    assert events[0]["access"] == "revoke" and events[0]["raw_payload"] == "{}"
    assert [e["delivery_id"] for e in events[1:]] == (
        [] if pause_during_check else [merge]
    )


@pytest.mark.parametrize("pause_at", ["access", "history"])
def test_failed_public_merge_redelivered_only_after_committed_resume(
    signed_fifo, monkeypatch, pause_at
):
    import httpx
    from event_ledger import dispatcher, recovery
    from event_ledger.envelope import AccessCheckResult

    transport, target, post = signed_fifo
    guid = str(uuid4())
    attempts = []
    # Each window stands for six hours between scheduled runs. Model SQS keeping
    # deduplication IDs after deletion even on emulators that forget them early.
    window = 0
    queued = {}
    send_message = transport.sqs.send_message
    receive_message = transport.sqs.receive_message

    def send_in_window(**message):
        identity = (window, message["MessageDeduplicationId"])
        if identity not in queued:
            queued[identity] = send_message(
                **{**message, "MessageDeduplicationId": f"{window}-{identity[1]}"}
            )
        return queued[identity]

    monkeypatch.setattr(transport.sqs, "send_message", send_in_window)
    monkeypatch.setattr(
        transport.sqs,
        "receive_message",
        lambda **params: receive_message(**{**params, "WaitTimeSeconds": 0}),
    )

    def queue_pause():
        post(
            "repository",
            {"action": "privatized", "repository": {"id": 99, "private": True}},
        )

    def drain():
        dispatcher.dispatch_batch(transport.sqs, transport.url, Event())

    def send(control):
        transport.send(control)
        # Drain all messages up to the result, including the intervening signed pause.
        if isinstance(control, AccessCheckResult):
            deadline = time.monotonic() + 10
            with target.connect() as check:
                check.autocommit = True
                while not check.execute(
                    "SELECT 1 FROM ledger_delivery WHERE (pot,account_id,source_id,delivery)=(%s,%s,%s,%s)",
                    (*target.key, control.event_id),
                ).fetchone():
                    assert time.monotonic() < deadline
                    drain()

    def provider(request):
        if request.url.path == "/app/installations/17":
            if pause_at == "access":
                queue_pause()
            return httpx.Response(200, json={"suspended_at": None})
        if request.url.path.endswith("/access_tokens"):
            return httpx.Response(201, json={"token": "fixture"})
        if request.url.path == "/installation/repositories":
            return httpx.Response(
                200, json={"repositories": [{"id": 99, "private": False}]}
            )
        if request.url.path == recovery.DELIVERIES:
            if pause_at == "history":
                queue_pause()
            return httpx.Response(
                200,
                json=[
                    {
                        "id": 44,
                        "guid": guid,
                        "installation_id": 17,
                        "repository_id": 99,
                        "event": "pull_request",
                        "status_code": 204 if attempts else 502,
                        "delivered_at": datetime.now(UTC).isoformat(),
                    }
                ],
            )
        assert request.method == "POST" and request.url.path.endswith("/44/attempts")
        attempts.append(
            post(
                "pull_request",
                {"action": "closed", "pull_request": {"merged": True}},
                guid,
            )
        )
        drain()
        return httpx.Response(202)

    monkeypatch.setattr(recovery, "app_headers", lambda *_: {})
    with (
        target.connect() as db,
        httpx.Client(
            base_url="https://api.github.com", transport=httpx.MockTransport(provider)
        ) as http,
    ):
        db.autocommit = True

        def run():
            recovery.recover_binding(
                http, db, target.key, "github-app:17", "17", None, send
            )

        run()
        late_pause = pause_at == "history"
        if late_pause:
            state, disposition = db.execute(
                """SELECT b.recovery_state,d.disposition FROM ledger_binding b
                   JOIN ledger_delivery d USING (pot,account_id,source_id)
                   WHERE (pot,account_id,source_id)=(%s,%s,%s) AND d.delivery=%s""",
                (*target.key, f'["github","{guid}"]'),
            ).fetchone()
            assert (
                disposition == "capture_paused"
                and state["awaiting_writer"][guid][1] == 44
            )
        assert len(attempts) == int(late_pause)
        assert target.page(1, 10)["events"] == []
        pause_at = None
        run()
        if late_pause:
            # GitHub reports HTTP 204, but the writer skipped the original while paused.
            assert attempts == [guid, guid]
            assert target.page(1, 10)["events"] == []
            window += 1
            run()
        run()
        assert attempts == [guid] * (3 if late_pause else 1)
        assert db.execute(
            "SELECT recovery_state FROM ledger_binding WHERE pot='signed'"
        ).fetchone() == (None,)
        assert [e["delivery_id"] for e in target.page(1, 10)["events"]] == [guid]


def test_skipped_receipt_requires_fresh_delivery_in_same_authorization(
    store, monkeypatch
):
    from event_ledger import admin
    from event_ledger.envelope import AccessCheck
    from event_ledger.store import Binding, Store

    target = Store(store.dsn, Binding("team", "github:17", "github:99"))
    target.migrate()
    route = dict(zip(("feed_id", "account_id", "source_id"), target.key, strict=True))

    def access(allowed, version=1):
        target.apply_access_check(
            AccessCheck(**route, allowed=allowed, grant_version=version)
        )

    def event(guid):
        return webhook(target, guid).model_copy(update={"provider": "github"})

    access(False)
    first, second = event("same"), event("same")
    fenced = event("before-reauthorization")
    for item in (first, second, fenced):
        target.append_delivery(item)
    access(True)
    for item in (first, second):
        target.append_delivery(item)
    assert target.captured_position() == 0
    fresh = event("same")
    for item in (fresh, fresh, second):
        target.append_delivery(item)
    assert target.captured_position() == 1
    with target.connect() as db:
        db.execute("UPDATE ledger_binding SET active=false WHERE pot='team'")
    monkeypatch.setenv("DATABASE_URL", target.dsn)
    monkeypatch.delenv("DATABASE_ADMIN_SECRET_ARN", raising=False)
    admin.main(
        [
            "resume",
            "--feed",
            "team",
            "--account",
            "github:17",
            "--source",
            "github:99",
            "--confirm-reauthorized",
        ]
    )
    access(True, version=2)
    target.append_delivery(event(fenced.delivery_id))
    target.append_delivery(event("newly-authorized"))
    assert [item["delivery_id"] for item in target.page(0, 10)["events"]] == [
        "same",
        "newly-authorized",
    ]


def test_access_check_receipts_survive_retries_and_fence_reauthorization(
    store, monkeypatch
):
    from event_ledger import admin
    from event_ledger.envelope import AccessCheckStart, AccessCheckResult
    from event_ledger.store import Binding, Store

    binding = Binding("team", "github:17", "github:99")
    target = Store(store.dsn, binding)
    target.migrate()
    route = dict(
        feed_id=binding.feed_id, account_id=binding.account, source_id=binding.source
    )

    def check_pair(accept_from):
        check_id = uuid4()
        return (
            AccessCheckStart(**route, check_id=check_id, accept_from=accept_from),
            AccessCheckResult(**route, check_id=check_id, allowed=True),
        )

    started, queued = check_pair(None), check_pair(None)
    with pytest.raises(ValueError, match="missing start receipt"):
        target.apply_access_check(started[1])
    with target.connect() as db:
        assert db.execute(
            "SELECT count(*) FROM ledger_delivery WHERE pot='team'"
        ).fetchone() == (0,)

    target.apply_access_check(started[0])
    with target.connect() as db:
        db.execute("UPDATE ledger_binding SET active=false WHERE pot='team'")
    monkeypatch.setenv("DATABASE_URL", target.dsn)
    monkeypatch.delenv("DATABASE_ADMIN_SECRET_ARN", raising=False)
    admin.main(
        [
            "resume",
            "--feed",
            binding.feed_id,
            "--account",
            binding.account,
            "--source",
            binding.source,
            "--confirm-reauthorized",
        ]
    )

    for start, result in (started, queued):
        target.apply_access_check(start)
        target.apply_access_check(result)
        target.apply_access_check(result)
    with target.connect() as db:
        paused, accept_from = db.execute(
            "SELECT capture_paused,accept_from FROM ledger_binding WHERE pot='team'"
        ).fetchone()
        assert paused and accept_from is not None
        assert db.execute(
            "SELECT count(*) FROM ledger_delivery WHERE pot='team'"
        ).fetchone() == (4,)
    for command in check_pair(accept_from):
        target.apply_access_check(command)
    with target.connect() as db:
        assert db.execute(
            "SELECT capture_paused FROM ledger_binding WHERE pot='team'"
        ).fetchone() == (False,)
    assert target.captured_position() == 0
