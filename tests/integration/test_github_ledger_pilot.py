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

pytestmark = pytest.mark.skipif(
    not os.getenv("POTPIE_TEST_LEDGER_DSN"), reason="requires disposable PostgreSQL"
)


def test_queued_receipts_scoped_replay_and_revocation(monkeypatch):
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
            records.append({"messageId": str(uuid4()), "body": kwargs["MessageBody"]})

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
        bad = {"messageId": "bad", "body": "{}"}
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
        assert (
            post(
                "installation", {"action": "suspend", "installation": {"id": 10}}
            ).status_code
            == 204
        )
        assert writer.handler({"Records": [records[-1]]}, None) == {
            "batchItemFailures": []
        }
        store.migrate()
        assert client.get(path, headers=headers).status_code == 403
        assert client.get("/v1/feeds", headers=headers).json() == {"feeds": []}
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
