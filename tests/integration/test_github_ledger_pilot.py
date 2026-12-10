"""Authenticated queue acceptance, raw replay, at-least-once processing and access changes."""

# ruff: noqa: S101
import hashlib
import hmac
import json
import os
import secrets
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

pytestmark = [
    pytest.mark.skipif(
        not os.getenv("POTPIE_TEST_LEDGER_DSN"), reason="requires disposable PostgreSQL"
    ),
    pytest.mark.usefixtures("ledger_keyring"),
]


@pytest.mark.parametrize(
    ("kind", "revocation"),
    [
        ("installation", {"action": "suspend"}),
        (
            "repository",
            {"action": "privatized", "repository": {"id": 99, "private": True}},
        ),
    ],
)
def test_queued_receipts_scoped_replay_and_revocation(
    monkeypatch, caplog, kind, revocation
):
    import psycopg
    from event_ledger import writer
    from event_ledger.app import build_app
    from event_ledger.receiver import github_routes
    from event_ledger.store import Binding, Store
    from event_ledger.transport import QueueTransport

    binding = Binding("pilot-" + uuid4().hex, "github:10", "github:99")
    store = Store(os.environ["POTPIE_TEST_LEDGER_DSN"], binding)
    store.migrate()
    secret, reader = secrets.token_hex(32), secrets.token_hex(32)
    records = []

    class Queue:
        available = True

        def send_message(self, **kwargs):
            if not self.available:
                raise TimeoutError
            records.append(
                {
                    "messageId": str(uuid4()),
                    "body": kwargs["MessageBody"],
                    "attributes": {"MessageGroupId": kwargs["MessageGroupId"]},
                }
            )

    queue = Queue()
    app = build_app(binding, store, reader)
    app.include_router(
        github_routes(binding, secret, QueueTransport(queue, "test").send)
    )
    client = TestClient(app)
    headers = {"Authorization": "Bearer " + reader}
    path = f"/v1/feeds/{binding.feed_id}/streams/{binding.source}/events"
    monkeypatch.setattr(writer, "runtime_dsn", lambda: store.dsn)

    def post(kind, body, delivery=None, sign=secret):
        raw = json.dumps(body, indent=2).encode()
        return client.post(
            "/webhooks/github",
            content=raw,
            headers={
                "X-GitHub-Event": kind,
                "X-GitHub-Delivery": str(delivery or uuid4()),
                "X-Hub-Signature-256": "sha256="
                + hmac.new(sign.encode(), raw, hashlib.sha256).hexdigest(),
            },
        )

    body = {
        "installation": {"id": 10},
        "repository": {"id": 99, "private": False},
        "custom": {"raw": "preserved"},
    }
    try:
        assert client.get("/v1/feeds").status_code == 401
        assert client.get("/v1/feeds", headers=headers).json()["feeds"] == [
            {"feed_id": binding.feed_id, "source_id": binding.source}
        ]
        assert (
            client.get(
                path.replace(binding.feed_id, "other"), headers=headers
            ).status_code
            == 403
        )
        assert post("push", body, sign="wrong").status_code == 401
        assert post("push", dict(body, installation={"id": 12})).status_code == 204
        assert (
            post(
                "issues", dict(body, repository={"id": 123, "private": False})
            ).status_code
            == 204
        )
        oversized = dict(body, contents=secrets.token_urlsafe(1_100_000))
        assert post("push", oversized).status_code == 413
        assert "ledger_payload_too_large_for_queue" in caplog.text
        assert records == []
        queue.available = False
        assert post("issues", body).status_code == 503
        queue.available = True
        did = uuid4()
        assert (
            post("push", body, did).status_code
            == post("push", body, did).status_code
            == 204
        )
        assert post("issues", body).status_code == 204
        assert store.captured_position() == 0
        bad = {
            "messageId": "bad",
            "body": "{}",
            "attributes": {"MessageGroupId": "another-group"},
        }
        assert writer.handler({"Records": [records[0], bad, records[2]]}, None) == {
            "batchItemFailures": [{"itemIdentifier": "bad"}]
        }
        with ThreadPoolExecutor(max_workers=4) as pool:
            assert all(
                v == {"batchItemFailures": []}
                for v in pool.map(
                    lambda r: writer.handler({"Records": [r]}, None), records * 2
                )
            )
        page = client.get(path, params={"limit": 1}, headers=headers).json()
        assert page["has_more"] and page["next_cursor"] == "1"
        event = page["events"][0]
        assert event["event_type"] == "push" and event["raw_payload"] == json.dumps(
            body, indent=2
        )
        assert secret not in json.dumps(event) and reader not in json.dumps(event)
        tail = client.get(path, params={"after": 1}, headers=headers).json()
        assert [e["event_type"] for e in tail["events"]] == ["issues"]
        assert client.get(path, params={"after": 9}, headers=headers).status_code == 409
        before = len(records)
        assert (
            post(
                "push", {**body, "repository": {"id": 99, "private": True}}
            ).status_code
            == 204
        )
        assert len(records) == before
        private_body = {
            **revocation,
            "installation": {"id": 10},
            "internal": "restricted test content",
        }
        assert post(kind, private_body).status_code == 204
        queued = json.loads(records[-1]["body"])
        assert (queued["access"], queued["raw_payload"]) == ("revoke", "{}")
        assert "restricted test content" not in records[-1]["body"]
        assert writer.handler({"Records": [records[-1]]}, None) == {
            "batchItemFailures": []
        }
        store.migrate()
        assert client.get(path, headers=headers).json()["next_cursor"] == "3"
        assert len(client.get("/v1/feeds", headers=headers).json()["feeds"]) == 1
        late = uuid4()
        assert post("push", body, late).status_code == 204
        writer.write_message(
            records[-1]["body"], records[-1]["attributes"]["MessageGroupId"]
        )
        with store.connect() as db:
            assert db.execute(
                "SELECT disposition FROM ledger_delivery WHERE pot=%s AND delivery=%s",
                (
                    binding.feed_id,
                    json.dumps(["github", str(late)], separators=(",", ":")),
                ),
            ).fetchone() == ("capture_paused",)
        assert store.captured_position() == 3
    finally:
        with psycopg.connect(store.dsn) as db:
            for table in ("ledger_delivery", "ledger_event", "ledger_binding"):
                from psycopg import sql

                db.execute(
                    sql.SQL("DELETE FROM {} WHERE pot=%s").format(
                        sql.Identifier(table)
                    ),
                    (binding.feed_id,),
                )


def test_other_provider_feed_and_bounded_raw_pages():
    import psycopg
    from psycopg import sql
    from event_ledger.app import build_app
    from event_ledger.envelope import Envelope
    from event_ledger.store import Binding, Store

    binding = Binding("team-" + uuid4().hex, "jira:site", "jira:project")
    dsn = os.environ["POTPIE_TEST_LEDGER_DSN"]
    store = Store(dsn, binding)
    store.migrate()
    try:
        for n in range(3):
            event = Envelope(
                feed_id=binding.feed_id,
                account_id=binding.account,
                source_id=binding.source,
                provider="jira",
                event_type="issue.updated",
                delivery_id=str(n),
                raw_payload=json.dumps({"description": "a" * 1_100_000}),
            )
            store.append_delivery(event)
        token = secrets.token_hex(32)
        app = TestClient(build_app(binding, store, token))
        cursor = "0"
        for n in range(3):
            result = app.get(
                f"/v1/feeds/{binding.feed_id}/streams/{binding.source}/events",
                params={"after": cursor, "limit": 100},
                headers={"Authorization": "Bearer " + token},
            ).json()
            assert [e["delivery_id"] for e in result["events"]] == [str(n)]
            assert result["has_more"] == (n < 2)
            cursor = result["next_cursor"]
    finally:
        with psycopg.connect(dsn) as db:
            for table in ("ledger_delivery", "ledger_event", "ledger_binding"):
                db.execute(
                    sql.SQL("DELETE FROM {} WHERE pot=%s").format(
                        sql.Identifier(table)
                    ),
                    (binding.feed_id,),
                )


def test_managed_migration_and_dispatch_retry(monkeypatch):
    import threading
    import psycopg
    from psycopg import sql
    from psycopg.conninfo import conninfo_to_dict
    from event_ledger import dispatcher, managed, writer
    from event_ledger.envelope import Envelope
    from event_ledger.store import Binding, Store

    from event_ledger.__main__ import main
    import sys

    dsn = os.environ["POTPIE_TEST_LEDGER_DSN"]
    params = conninfo_to_dict(dsn)
    schema, role = "ledger_" + uuid4().hex, "worker_" + uuid4().hex
    runtime_password = secrets.token_hex(24)
    binding = Binding("pilot", "github:10", "github:99")
    for key, value in {
        "PGHOST": params["host"],
        "PGPORT": params.get("port", "5432"),
        "PGDATABASE": params["dbname"],
        "LEDGER_DB_SCHEMA": schema,
        "LEDGER_FEED_ID": binding.feed_id,
        "LEDGER_ACCOUNT_ID": binding.account,
        "LEDGER_SOURCE_ID": binding.source,
        "DATABASE_SECRET_ARN": "runtime",
        "DATABASE_ADMIN_SECRET_ARN": "admin",
    }.items():
        monkeypatch.setenv(key, value)
    for key in ("DATABASE_URL", "LEDGER_OVERFLOW_BUCKET", "LEDGER_ENABLE_OVERFLOW"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(
        managed,
        "secret_json",
        lambda name: {
            "runtime": {"username": role, "password": runtime_password},
            "admin": {
                "username": params["user"],
                "password": params.get("password", ""),
            },
        }[name],
    )
    monkeypatch.setattr(sys, "argv", ["event_ledger", "migrate"])
    with psycopg.connect(dsn, autocommit=True) as admin:
        admin.execute(
            sql.SQL("CREATE ROLE {} LOGIN PASSWORD {}").format(
                sql.Identifier(role), sql.Literal(runtime_password)
            )
        )
        try:
            main()
            main()
            writer.runtime_dsn.cache_clear()
            store = Store(writer.runtime_dsn(), binding)
            with store.connect() as db:
                assert db.execute(
                    "SELECT current_schema(), has_schema_privilege(current_user,current_schema(),'CREATE')"
                ).fetchone() == (schema, False)
            event = Envelope(
                feed_id=binding.feed_id,
                account_id=binding.account,
                source_id=binding.source,
                provider="github",
                delivery_id="one",
                event_type="push",
                raw_payload="{}",
            )
            from event_ledger.transport import stream_group

            good = {
                "Attributes": {"MessageGroupId": stream_group(event)},
                "MessageId": "1",
                "ReceiptHandle": "good",
                "Body": event.model_dump_json(),
            }
            bad = {
                "MessageId": "2",
                "ReceiptHandle": "bad",
                "Body": "invalid",
                "Attributes": {"MessageGroupId": "another-group"},
            }

            class Queue:
                def receive_message(self, **kwargs):
                    assert kwargs["WaitTimeSeconds"] == 20
                    return {"Messages": [good, bad]}

                def delete_message(self, *, QueueUrl, ReceiptHandle):
                    assert ReceiptHandle == "good"
                    assert store.captured_position() == 1
                    deleted.append(ReceiptHandle)
                    if len(deleted) == 1:
                        raise TimeoutError

            deleted = []
            queue = Queue()
            for _ in range(2):
                dispatcher.dispatch_batch(queue, "queue", threading.Event())
            assert deleted == ["good", "good"]
            assert store.captured_position() == 1
        finally:
            writer.runtime_dsn.cache_clear()
            admin.execute(
                sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(
                    sql.Identifier(schema)
                )
            )
            admin.execute(sql.SQL("DROP ROLE {}").format(sql.Identifier(role)))


def test_encrypted_history_rotation_and_reader_grants(monkeypatch, ledger_keyring):
    import base64
    import psycopg
    from cryptography.exceptions import InvalidTag
    from psycopg import sql
    from psycopg.conninfo import make_conninfo
    from psycopg.types.json import Jsonb
    from event_ledger.app import build_app
    from event_ledger.envelope import Envelope
    from event_ledger.payloads import payload_keys
    from event_ledger.store import Binding, Store

    dsn = os.environ["POTPIE_TEST_LEDGER_DSN"]
    schema = "privacy_" + uuid4().hex
    with psycopg.connect(dsn, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        try:
            scoped = make_conninfo(dsn, options=f"-c search_path={schema}")
            binding = Binding("team-one", "account", "repo")
            store = Store(scoped, binding)
            other = Store(scoped, Binding("team-two", "account", "repo"))
            for item in (store, other):
                item.migrate()
            legacy = {"title": "Confidential legacy subject"}
            with store.connect() as db:
                # A pre-upgrade row under the original NOT NULL JSONB schema.
                db.execute(
                    "ALTER TABLE ledger_event DROP CONSTRAINT ledger_event_sealed"
                )
                db.execute(
                    "ALTER TABLE ledger_event DROP COLUMN payload_ciphertext, DROP COLUMN payload_key_id, ALTER COLUMN event SET NOT NULL"
                )
                db.execute(
                    "INSERT INTO ledger_event (pot,account_id,source_id,position,event_id,event) VALUES (%s,%s,%s,1,'old',%s)",
                    (*store.key, Jsonb(legacy)),
                )
                db.execute(
                    "UPDATE ledger_binding SET position=1 WHERE pot=%s",
                    (binding.feed_id,),
                )
            store.migrate()
            store.migrate()
            assert store.page(0, 10)["events"] == [legacy]

            ledger_keyring["keys"]["second"] = base64.b64encode(
                secrets.token_bytes(32)
            ).decode()
            ledger_keyring["active"] = "second"
            monkeypatch.setenv("LEDGER_PAYLOAD_KEYRING", json.dumps(ledger_keyring))
            payload_keys.cache_clear()
            event = Envelope(
                feed_id=binding.feed_id,
                account_id=binding.account,
                source_id=binding.source,
                provider="jira",
                delivery_id="ticket-event",
                event_type="issue",
                raw_payload='{"description":"private issue text"}',
            )
            store.append_delivery(event)
            store.append_delivery(event)
            with store.connect() as db:
                rows = db.execute(
                    "SELECT event,payload_key_id,payload_ciphertext FROM ledger_event ORDER BY position"
                ).fetchall()
                assert [r[1] for r in rows] == ["first", "second"]
                assert all(
                    r[0] is None
                    and b"Confidential" not in r[2]
                    and b"private issue text" not in r[2]
                    for r in rows
                )
                assert db.execute(
                    "SELECT position FROM ledger_capture_log WHERE feed_id=%s ORDER BY position",
                    (binding.feed_id,),
                ).fetchall() == [(1,), (2,)]
            with pytest.raises(psycopg.errors.CheckViolation), store.connect() as db:
                db.execute(
                    "UPDATE ledger_event SET event=%s WHERE position=2",
                    (Jsonb(legacy),),
                )
            assert store.page(0, 10)["events"] == [legacy, event.feed_record()]
            monkeypatch.setenv(
                "LEDGER_PAYLOAD_KEYRING", json.dumps({"active": "missing", "keys": {}})
            )
            payload_keys.cache_clear()
            with pytest.raises(ValueError, match="missing active"):
                store.append_delivery(
                    event.model_copy(update={"delivery_id": "test-key-failure"})
                )
            assert store.captured_position() == 2
            with store.connect() as db:
                assert db.execute(
                    "SELECT count(*) FROM ledger_delivery WHERE pot=%s",
                    (binding.feed_id,),
                ).fetchone() == (1,)
            monkeypatch.setenv("LEDGER_PAYLOAD_KEYRING", json.dumps(ledger_keyring))
            payload_keys.cache_clear()
            with pytest.raises(InvalidTag):
                payload_keys().open(
                    "second", rows[1][2], (*other.key, 2, event.event_id)
                )
            with pytest.raises(InvalidTag):
                payload_keys().open(
                    "second",
                    bytes(rows[1][2][:-1]) + bytes([rows[1][2][-1] ^ 1]),
                    (*store.key, 2, event.event_id),
                )

            client = TestClient(build_app(binding, store, None))
            path = "/v1/feeds/team-one/streams/repo/events"

            def issue(reader, target):
                token = secrets.token_urlsafe(32)
                with store.connect() as db:
                    db.execute(
                        "INSERT INTO ledger_reader_grant VALUES (%s,%s,%s,%s,%s)",
                        (*target.key, reader, hashlib.sha256(token.encode()).digest()),
                    )
                return {"Authorization": "Bearer " + token}

            alice, bob, outsider = (
                issue("alice", store),
                issue("bob", store),
                issue("outsider", other),
            )
            assert client.get(path, headers=alice).json()["events"] == [
                legacy,
                event.feed_record(),
            ]
            assert client.get(path, headers=bob).status_code == 200
            assert client.get(path, headers=outsider).status_code == 401
            assert (
                client.get(
                    path.replace("team-one", "team-two"), headers=alice
                ).status_code
                == 403
            )
            with store.connect() as db:
                db.execute("DELETE FROM ledger_reader_grant WHERE reader_id='alice'")
            assert client.get("/v1/feeds", headers=alice).status_code == 401
            assert client.get(path, headers=bob).status_code == 200
        finally:
            admin.execute(
                sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema))
            )
