# ruff: noqa: S101 - pytest uses assertions to verify behavior.
"""Run with POTPIE_TEST_LEDGER_DSN pointing at a disposable PostgreSQL database."""

import hashlib
import hmac
import json
import os
import secrets
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient


@pytest.mark.skipif(
    not os.environ.get("POTPIE_TEST_LEDGER_DSN"),
    reason="requires disposable PostgreSQL",
)
def test_committed_receipts_scoped_replay_and_revocation():
    import psycopg
    from potpie_context_engine.ledger_service.app import build_app
    from potpie_context_engine.ledger_service.store import Binding, Store

    dsn = os.environ["POTPIE_TEST_LEDGER_DSN"]
    binding = Binding("pilot-" + uuid4().hex, "github:10", "github:99")
    store = Store(dsn, binding)
    store.migrate()
    secret, reader = secrets.token_hex(32), secrets.token_hex(32)
    app = TestClient(build_app(binding, store, secret, reader))
    feed = f"/v1/bindings/{binding.pot}/streams/{binding.source}/events"
    headers = {"Authorization": "Bearer " + reader}

    def post(body, delivery=None, kind="pull_request", signing_key=secret):
        raw = json.dumps(body).encode()
        digest = hmac.new(signing_key.encode(), raw, hashlib.sha256).hexdigest()
        return app.post(
            "/webhooks/github",
            content=raw,
            headers={
                "X-Hub-Signature-256": "sha256=" + digest,
                "X-GitHub-Delivery": str(delivery or uuid4()),
                "X-GitHub-Event": kind,
            },
        )

    def merged(pr):
        return {
            "installation": {"id": 10},
            "repository": {"id": 99, "full_name": "example/payments", "private": False},
            "action": "closed",
            "pull_request": {
                "merged": True,
                "id": pr,
                "number": pr,
                "merged_at": "2026-06-01T10:00:00Z",
            },
        }

    try:
        assert app.get("/healthz").status_code == 200
        assert app.get(feed).status_code == 401
        assert (
            app.get(feed.replace(binding.pot, "other"), headers=headers).status_code
            == 403
        )
        assert post(merged(42), signing_key="wrong").status_code == 401
        assert post(dict(merged(42), installation={"id": 11})).status_code == 204
        assert (
            post(dict(merged(42), repository={"id": 100, "private": False})).status_code
            == 204
        )
        assert app.get(feed, headers=headers).json()["events"] == []
        delivery = uuid4()
        for _ in range(2):
            assert post(merged(42), delivery).status_code == 204
        assert post(merged(42)).status_code == 204
        with ThreadPoolExecutor(max_workers=4) as pool:
            assert all(
                r.status_code == 204
                for r in pool.map(lambda n: post(merged(n)), range(43, 49))
            )
        first = app.get(feed, headers=headers, params={"limit": 2}).json()
        rest = app.get(
            feed, headers=headers, params={"after": first["next_cursor"]}
        ).json()
        assert first["has_more"] and not rest["has_more"]
        assert len({e["event_id"] for e in first["events"] + rest["events"]}) == 7
        assert first["events"][0]["payload"]["citation"].endswith("/pull/42")
        with psycopg.connect(dsn) as db:
            assert (
                db.execute(
                    "select count(*) from ledger_delivery where pot=%s", (binding.pot,)
                ).fetchone()[0]
                == 8
            )
        assert (
            post(
                {
                    "action": "removed",
                    "installation": {"id": 10},
                    "repositories_removed": [{"id": 99}],
                },
                kind="installation_repositories",
            ).status_code
            == 204
        )
        store.migrate()
        assert app.get(feed, headers=headers).status_code == 403
    finally:
        with psycopg.connect(dsn) as db:
            for sql in (
                "DELETE FROM ledger_delivery WHERE pot=%s",
                "DELETE FROM ledger_event WHERE pot=%s",
                "DELETE FROM ledger_binding WHERE pot=%s",
            ):
                db.execute(sql, (binding.pot,))
