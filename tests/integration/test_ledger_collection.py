"""Durable provider scanning against a disposable PostgreSQL instance."""

# ruff: noqa: S101 - pytest assertions
import os
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest

pytestmark = pytest.mark.skipif(
    not os.environ.get("POTPIE_TEST_LEDGER_DSN"),
    reason="requires disposable PostgreSQL",
)


@pytest.fixture
def ledger():
    import psycopg
    from potpie_context_engine.ledger_service.store import Binding, Store

    binding = Binding("test-" + uuid4().hex, "github:" + str(uuid4().int), "github:99")
    store = Store(os.environ["POTPIE_TEST_LEDGER_DSN"], binding)
    store.migrate()
    since = datetime.now(UTC) - timedelta(days=30)
    store.migrate(history_from=since)
    try:
        yield store
    finally:
        with psycopg.connect(store.dsn) as db:
            db.execute("DELETE FROM ledger_delivery WHERE pot=%s", (binding.pot,))
            db.execute("DELETE FROM ledger_event WHERE pot=%s", (binding.pot,))
            db.execute("DELETE FROM ledger_binding WHERE pot=%s", (binding.pot,))
            db.execute(
                "DELETE FROM ledger_provider_quota WHERE account_id=%s",
                (binding.account,),
            )


def event(n):
    return {"event_id": f"github:99:pr:{n}:merge", "kind": "pr.merged"}


def test_webhook_and_scan_share_identity_and_crash_safe_checkpoint(ledger):
    import psycopg

    job = ledger.claim_scan()
    other = ledger.claim_scan()
    assert {job.kind, other.kind} == {"follow", "inventory"}
    assert ledger.claim_scan() is None
    ledger.capture("delivery-1", event(1))
    assert ledger.finish_scan(job, [event(1), event(2)], more=True)
    next_page = ledger.claim_scan()
    assert next_page.page == 2 and next_page.started == job.started
    assert not ledger.finish_scan(job, [event(900)], more=False)
    assert ledger.finish_scan(next_page, [event(2), event(3)], more=False)
    ledger.capture("delivery-2", event(3))
    assert [e["event_id"] for e in ledger.page(0, 20)["events"]] == [
        event(n)["event_id"] for n in (1, 2, 3)
    ]
    assert ledger.claim_scan() is None
    with psycopg.connect(ledger.dsn) as db:
        captures = db.execute(
            "SELECT captured_via,captured_at FROM ledger_event WHERE pot=%s ORDER BY position",
            (ledger.key[0],),
        ).fetchall()
        assert [via for via, _ in captures] == ["webhook", job.kind, job.kind]
        assert all(stamp is not None for _, stamp in captures)
        assert db.execute(
            "SELECT event_id FROM ledger_delivery WHERE pot=%s AND delivery=%s",
            (ledger.key[0], "delivery-2"),
        ).fetchone() == (event(3)["event_id"],)
    state = {r["kind"]: r for r in ledger.scan_status()}
    assert state[job.kind]["last_success_at"] and state[job.kind]["page_no"] == 1


def test_lease_expiry_shared_rate_limit_and_revocation(ledger):
    import psycopg

    lost = ledger.claim_scan()
    with psycopg.connect(ledger.dsn) as db:
        db.execute(
            "UPDATE ledger_scan SET lease_until=now() WHERE pot=%s AND kind=%s",
            (ledger.key[0], lost.kind),
        )
    renewed = ledger.claim_scan()
    assert renewed.kind == lost.kind and renewed.token != lost.token
    assert not ledger.finish_scan(lost, [event(1)], more=False)
    until = datetime.now(UTC) + timedelta(hours=1)
    assert ledger.fail_scan(renewed, "rate_limited", until, shared=True)
    assert ledger.claim_scan() is None
    with psycopg.connect(ledger.dsn) as db:
        db.execute(
            "DELETE FROM ledger_provider_quota WHERE account_id=%s", (ledger.key[1],)
        )
    other = ledger.claim_scan()
    assert other.kind != renewed.kind
    ledger.revoke()
    assert not ledger.finish_scan(other, [event(2)], more=False)
    assert ledger.claim_scan() is None
    with pytest.raises(PermissionError):
        ledger.page(0, 20)


@pytest.mark.asyncio
async def test_scoped_api_pages_recover_missing_webhook_and_feed_graph(
    ledger, tmp_path
):
    import httpx
    import jwt
    import psycopg
    from cryptography.hazmat.primitives.asymmetric import rsa
    from fastapi.testclient import TestClient
    from potpie.runtime.ledger_follow import open_journal, sync_page
    from potpie_context_engine.ledger_service.app import build_app
    from potpie_context_engine.ledger_service.collector import collect_once
    from potpie_context_engine.ledger_service.github import GitHubCollector
    from potpie_context_engine.ledger_service.store import Binding

    binding = Binding(*ledger.key)
    private = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    seen_pages = []
    rate_limit = True
    repo = {"id": 99, "private": False, "full_name": "example/payments"}
    now = datetime.now(UTC)

    def pull(n, age):
        when = (now - age).isoformat()
        return {
            "base": {"repo": repo},
            "number": n,
            "id": n,
            "merged_at": when,
            "updated_at": when,
        }

    def github(request):
        nonlocal rate_limit
        if request.url.path.endswith("/access_tokens"):
            import json

            data = json.loads(request.content)
            assert data == {
                "repository_ids": [99],
                "permissions": {"pull_requests": "read"},
            }
            jwt.decode(
                request.headers["authorization"][7:],
                private.public_key(),
                algorithms=["RS256"],
                issuer="17",
            )
            return httpx.Response(
                201,
                json={
                    "token": "scoped-test-token",
                    "expires_at": (now + timedelta(hours=1)).isoformat(),
                },
            )
        assert request.headers["authorization"] == "Bearer scoped-test-token"
        if request.url.path == "/installation/repositories":
            return httpx.Response(200, json={"repositories": [repo], "total_count": 1})
        assert request.url.path == "/repos/example/payments/pulls"
        page = int(request.url.params["page"])
        seen_pages.append(page)
        if rate_limit:
            rate_limit = False
            return httpx.Response(429, headers={"retry-after": "300"})
        if page == 1:
            return httpx.Response(
                200,
                json=[pull(42, timedelta(minutes=1))],
                headers={
                    "link": '<https://api.github.com/repos/example/payments/pulls?page=2>; rel="next"'
                },
            )
        return httpx.Response(
            200, json=[pull(43, timedelta(days=3)), pull(44, timedelta(days=80))]
        )

    async with httpx.AsyncClient(
        base_url="https://api.github.com", transport=httpx.MockTransport(github)
    ) as http:
        provider = GitHubCollector(http, binding, "17", private)
        assert await collect_once(ledger, provider)
        assert not await collect_once(ledger, provider)
        assert any(s["last_error"] == "rate_limited" for s in ledger.scan_status())
        with psycopg.connect(ledger.dsn) as db:
            db.execute(
                "DELETE FROM ledger_provider_quota WHERE account_id=%s",
                (binding.account,),
            )
            db.execute(
                "UPDATE ledger_scan SET run_after=now() WHERE pot=%s", (binding.pot,)
            )
        for _ in range(4):
            assert await collect_once(ledger, provider)
        assert not await collect_once(ledger, provider)
    assert sorted(seen_pages) == [1, 1, 1, 2, 2]
    data = ledger.page(0, 100)["events"]
    assert [e["payload"]["number"] for e in data] == [42, 43]
    ledger.capture("late-webhook", data[0])
    agent_token = uuid4().hex
    client = TestClient(
        build_app(binding, ledger, uuid4().hex, agent_token),
        headers={"Authorization": "Bearer " + agent_token},
    )
    stats = client.get(f"/v1/bindings/{binding.pot}/streams/{binding.source}/status")
    assert stats.status_code == 200 and all(
        s["last_success_at"] for s in stats.json()["scans"]
    )
    journal = open_journal(tmp_path / "work.sqlite3")
    projected = []

    def propose(k, operation):
        projected.append(operation["evidence"][0]["source_ref"])
        return k

    try:
        assert sync_page(
            journal,
            client,
            binding.pot,
            binding.source,
            propose,
            lambda plan: {"verified": True},
        ) == (2, False)
        assert sync_page(
            journal, client, binding.pot, binding.source, propose, lambda plan: {}
        ) == (0, False)
        assert projected == [
            f"https://github.com/example/payments/pull/{n}" for n in (42, 43)
        ]
    finally:
        journal.close()
        client.close()


def test_migration_preserves_progress_and_restarts_only_a_changed_history_window(
    ledger,
):
    job = ledger.claim_scan()
    other = ledger.claim_scan()
    assert ledger.finish_scan(job, [event(1)], more=True)
    page_two = ledger.claim_scan()
    ledger.migrate(history_from=job.history_from)
    assert ledger.claim_scan() is None
    assert ledger.fail_scan(page_two, "provider_unreachable", datetime.now(UTC))
    retry = ledger.claim_scan()
    assert retry.page == 2 and retry.started == job.started and retry.failures == 1

    earlier = job.history_from - timedelta(days=3)
    ledger.migrate(history_from=earlier)
    assert not ledger.finish_scan(retry, [event(2)], more=False)
    assert not ledger.finish_scan(other, [], more=False)
    fresh = ledger.claim_scan()
    assert fresh.page == 1 and fresh.history_from == earlier and fresh.failures == 0
    assert ledger.page(0, 20)["events"] == [event(1)]
    ledger.revoke()
    ledger.migrate(history_from=earlier)
    assert ledger.claim_scan() is None


@pytest.mark.parametrize(
    "replacement,reason,active",
    [
        ({"id": 100, "private": False}, "invalid_provider_data", True),
        ({"id": 99, "private": True}, "access_withdrawn", False),
    ],
)
@pytest.mark.asyncio
async def test_scope_is_rechecked_before_storing_a_provider_page(
    ledger, replacement, reason, active
):
    import httpx
    import psycopg
    from cryptography.hazmat.primitives.asymmetric import rsa
    from potpie_context_engine.ledger_service.collector import collect_once
    from potpie_context_engine.ledger_service.github import GitHubCollector
    from potpie_context_engine.ledger_service.store import Binding

    repo = {"id": 99, "private": False, "full_name": "example/demo"}
    now = datetime.now(UTC)

    def reply(request):
        if request.url.path.endswith("/access_tokens"):
            return httpx.Response(
                201,
                json={
                    "token": "one-repo",
                    "expires_at": (now + timedelta(hours=1)).isoformat(),
                },
            )
        if request.url.path == "/installation/repositories":
            return httpx.Response(200, json={"repositories": [repo], "total_count": 1})

        def pull(n, base):
            return {
                "id": n,
                "number": n,
                "updated_at": now.isoformat(),
                "merged_at": now.isoformat(),
                "base": {"repo": base},
            }

        return httpx.Response(200, json=[pull(1, repo), pull(2, repo | replacement)])

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    async with httpx.AsyncClient(
        base_url="https://api.github.com", transport=httpx.MockTransport(reply)
    ) as http:
        assert await collect_once(
            ledger, GitHubCollector(http, Binding(*ledger.key), "17", key)
        )
    assert ledger.status() is active
    with psycopg.connect(ledger.dsn) as db:
        assert db.execute(
            "SELECT count(*) FROM ledger_event WHERE pot=%s", (ledger.key[0],)
        ).fetchone() == (0,)
        assert db.execute(
            "SELECT page_no FROM ledger_scan WHERE pot=%s AND last_error=%s",
            (ledger.key[0], reason),
        ).fetchone() == (1,)


@pytest.mark.parametrize(
    ("body", "active"),
    [
        (
            {
                "message": "There is at least one repository that does not exist or is not accessible to the parent installation."
            },
            False,
        ),
        (
            {
                "message": "Validation Failed",
                "errors": [{"field": "repository_ids", "code": "missing_resource"}],
            },
            False,
        ),
        (
            {
                "message": "The permissions requested are not granted to this installation."
            },
            True,
        ),
        ({"message": "Validation Failed"}, True),
    ],
)
async def test_scoped_token_rejection_controls_feed_access(ledger, body, active):
    import httpx
    from cryptography.hazmat.primitives.asymmetric import rsa
    from potpie_context_engine.ledger_service.collector import collect_once
    from potpie_context_engine.ledger_service.github import GitHubCollector
    from potpie_context_engine.ledger_service.store import Binding

    def reject(request):
        assert request.url.path.endswith("/access_tokens")
        return httpx.Response(422, json=body)

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    async with httpx.AsyncClient(
        base_url="https://api.github.com", transport=httpx.MockTransport(reject)
    ) as http:
        assert await collect_once(
            ledger, GitHubCollector(http, Binding(*ledger.key), "17", key)
        )
    assert ledger.status() is active
    if active:
        assert ledger.page(0, 20)["events"] == []
        assert "provider_http_422" in {
            scan["last_error"] for scan in ledger.scan_status()
        }
    else:
        with pytest.raises(PermissionError):
            ledger.page(0, 20)


async def test_slow_failure_starts_retry_clock_after_fetch(ledger, monkeypatch):
    import httpx
    from potpie_context_engine.ledger_service import collector

    start = datetime.now(UTC)
    clock = start

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return clock

    class SlowProvider:
        async def fetch_page(self, job):
            nonlocal clock
            clock += timedelta(seconds=45)
            raise httpx.ReadTimeout("late response")

    monkeypatch.setattr(collector, "datetime", Clock)
    assert await collector.collect_once(ledger, SlowProvider())
    scan = next(
        row
        for row in ledger.scan_status()
        if row["last_error"] == "provider_unreachable"
    )
    assert scan["next_run_at"] == clock + timedelta(seconds=30)
