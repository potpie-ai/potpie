# ruff: noqa: S101 - pytest uses assertions to verify behavior.
import httpx
import pytest

from potpie.runtime.ledger_follow import (
    journal_progress,
    open_journal,
    stream_directory,
    sync_page,
)


def event():
    return {
        "event_id": "github:6:pr:7:merge",
        "source_id": "github:6",
        "provider": "github",
        "kind": "pr.merged",
        "occurred_at": "2026-01-01T10:00:00+00:00",
        "payload": {
            "repository": "example/payments",
            "number": 42,
            "pr_id": 7,
            "citation": "https://github.com/example/payments/pull/42",
        },
    }


def test_revocations_from_an_older_ledger_keep_only_metadata_locally(tmp_path):
    from contextlib import closing
    import json

    from potpie_context_engine.ledger_contract.wire import Envelope
    from potpie.runtime.ledger_follow import merge_from_envelope, publish_page

    record = Envelope(
        feed_id="f",
        account_id="a",
        source_id="s",
        provider="github",
        delivery_id="d",
        event_type="pull_request",
        access="revoke",
        raw_payload="{}",
    ).feed_record()
    # An old server could return the original body. An existing journal could also contain it.
    record["raw_payload"] = '{"private":"old contents"}'
    page = {"events": [record], "next_cursor": "1", "has_more": False}
    with closing(open_journal(tmp_path / "local.sqlite3")) as journal:
        assert publish_page(
            journal, page, "0", "s", pytest.fail, pytest.fail, feed_id="f"
        ) == (0, False)
        saved = json.loads(journal.execute("SELECT envelope FROM inbox").fetchone()[0])
        assert saved["raw_payload"] == "{}" and saved["access"] == "revoke"
    assert merge_from_envelope({**record, "raw_payload": "unreadable"}) is None


def test_restart_reuses_saved_plan_and_rechecks_grant(tmp_path):
    permission = True
    positions, proposals, commits = [], [], []

    def serve(request):
        after = request.url.params["after"]
        positions.append(after)
        if not permission:
            return httpx.Response(403)
        return httpx.Response(
            200,
            json={
                "events": [event()] if after == "0" else [],
                "next_cursor": "1",
                "has_more": False,
            },
        )

    def propose(key, op):
        proposals.append(key)
        assert op["evidence"][0]["source_ref"].endswith("/pull/42")
        return "plan-original"

    def commit(plan):
        commits.append(plan)
        if len(commits) == 1:
            raise TimeoutError("lost reply")
        return {"mutation_id": "original-mutation", "verified": True}

    path = tmp_path / "work.sqlite3"
    with httpx.Client(
        base_url="https://test.example", transport=httpx.MockTransport(serve)
    ) as http:
        db = open_journal(path)
        with pytest.raises(TimeoutError):
            sync_page(db, http, "potA", "github:6", propose, commit)
        assert journal_progress(path) == {
            "downloaded_cursor": "1",
            "downloaded": 1,
            "pending": 1,
            "verified": 0,
        }
        db.close()
        db = open_journal(path)
        permission = False
        with pytest.raises(httpx.HTTPStatusError):
            sync_page(db, http, "potA", "github:6", propose, commit)
        permission = True
        assert sync_page(db, http, "potA", "github:6", propose, commit) == (1, False)
        assert sync_page(db, http, "potA", "github:6", propose, commit) == (0, False)
        assert journal_progress(path) == {
            "downloaded_cursor": "1",
            "downloaded": 1,
            "pending": 0,
            "verified": 1,
        }
        assert len(proposals) == 1
        assert commits == ["plan-original", "plan-original"]
        assert positions == ["0", "1", "1", "1"]
        db.close()


def test_rebuilt_journal_can_verify_a_committed_graph_plan():
    from types import SimpleNamespace

    from potpie.runtime.ledger_publish import MergePublisher

    plan = SimpleNamespace(
        ok=True, auto_applicable=False, status="committed", plan_id="original"
    )
    publisher = MergePublisher(
        SimpleNamespace(propose=lambda request: SimpleNamespace(ok=True, value=plan)),
        "potA",
        lambda outcome: outcome,
    )
    assert publisher.propose("same-event", {"op": "append_event"}) == "original"
    for status in ("expired", "conflict", "error"):
        plan.status, plan.ok = status, False
        assert publisher.propose("same-event", {"op": "append_event"}) == "original"
    plan.status = "review_required"
    with pytest.raises(ValueError, match="policy"):
        publisher.propose("same-event", {"op": "append_event"})


def test_unsupported_event_rolls_back_whole_page(tmp_path):
    corrupt = dict(event(), kind="unknown")
    db = open_journal(tmp_path / "journal")
    with httpx.Client(
        base_url="https://test.example",
        transport=httpx.MockTransport(
            lambda _: httpx.Response(
                200,
                json={
                    "events": [event(), corrupt],
                    "next_cursor": "2",
                    "has_more": False,
                },
            )
        ),
    ) as client:
        with pytest.raises(ValueError):
            sync_page(db, client, "p", "github:6", None, None)
    assert db.execute("select cursor from progress").fetchone()[0] == "0"
    assert db.execute("select count(*) from work").fetchone()[0] == 0
    db.close()


def test_journal_scope_and_transport(tmp_path):
    import hashlib
    import json

    scope = ["https://test.example", "p1", "github:6"]
    a = stream_directory(tmp_path, *scope)
    assert a.name == hashlib.sha256(json.dumps(scope).encode()).hexdigest()
    assert a == stream_directory(tmp_path, *scope, feed_id="p1")
    shared = stream_directory(tmp_path, *scope, feed_id="shared")
    assert shared != a
    assert shared != stream_directory(tmp_path, *scope, feed_id="other")
    assert shared != stream_directory(
        tmp_path, scope[0], "p2", scope[2], feed_id="shared"
    )
    assert a != stream_directory(tmp_path, "https://test.example", "p2", "github:6")
    with pytest.raises(ValueError):
        stream_directory(tmp_path, "http://test.example", "p1", "github:6")


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ([], [30] * 8),
        (["--max-idle-seconds", "300"], [30, 60, 120, 240, 300, 300, 30, 30]),
    ],
)
def test_follower_idle_budget_and_reset(tmp_path, monkeypatch, options, expected):
    import random
    import time

    import typer
    from typer.testing import CliRunner

    from potpie.cli.commands import _common, ledger
    from potpie.runtime import ledger_follow
    from potpie_context_engine.adapters.outbound import local_paths

    pages = iter([(0, False)] * 6 + [(1, False), (0, False)])
    waits = []

    def sync(*args, accept_expired=False):
        assert not accept_expired
        page = next(pages, None)
        if page is None:
            raise typer.Exit(0)
        return page

    monkeypatch.setenv("POTPIE_LEDGER_URL", "https://test.example")
    monkeypatch.setenv("POTPIE_LEDGER_TOKEN", "test-reader")
    monkeypatch.setattr(ledger, "get_root_runtime", lambda: None)
    monkeypatch.setattr(ledger, "resolve_pot_id", lambda host, pot: pot)
    monkeypatch.setattr(_common, "get_engine_client", lambda pot: None)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CONTEXT_ENGINE_HOME", "./state")
    assert not local_paths.default_home().is_absolute()
    monkeypatch.setattr(ledger_follow, "sync_page", sync)
    monkeypatch.setattr(random, "uniform", lambda a, b: b)
    monkeypatch.setattr(time, "sleep", waits.append)
    result = CliRunner().invoke(
        ledger.ledger_app, ["follow", "--pot", "p", "--source", "github:6", *options]
    )
    assert result.exit_code == 0, result.exception
    assert waits == expected


@pytest.mark.parametrize(
    ("command", "status", "expected", "exit_code"),
    [
        ("follow", 410, "cursor_expired", 1),
        ("progress", 403, "forbidden", 4),
        ("follow", 401, "unauthorized", 4),
    ],
)
def test_reader_commands_explain_ledger_errors(
    tmp_path, monkeypatch, command, status, expected, exit_code
):
    import json
    from typer.testing import CliRunner
    from potpie.cli.commands import _common, ledger

    client = httpx.Client
    transport = httpx.MockTransport(
        lambda _: httpx.Response(
            status, json={"detail": {"code": "cursor_expired", "earliest_cursor": "42"}}
        )
    )
    monkeypatch.setattr(
        httpx, "Client", lambda **kwargs: client(transport=transport, **kwargs)
    )
    monkeypatch.setenv("POTPIE_LEDGER_URL", "https://example.test")
    monkeypatch.setenv("POTPIE_LEDGER_TOKEN", "fixture")
    monkeypatch.setenv("CONTEXT_ENGINE_HOME", str(tmp_path))
    monkeypatch.setattr(ledger, "get_root_runtime", lambda: None)
    monkeypatch.setattr(ledger, "resolve_pot_id", lambda host, pot: pot)
    monkeypatch.setattr(_common, "get_engine_client", lambda pot: None)
    monkeypatch.setattr(_common, "is_json", lambda: True)
    args = [command, "--pot", "p", "--source", "slack:C"]
    if command == "follow":
        args.append("--once")
    result = CliRunner().invoke(ledger.ledger_app, args)
    assert result.exit_code == exit_code, result.output
    error = json.loads(result.output)
    assert error["code"] == expected
    if status == 410:
        assert error["detail"]["earliest_cursor"] == "42"
        assert "--accept-expired" in error["recommended_next_action"]
    else:
        assert "grant" in error["recommended_next_action"]


def test_slack_deliveries_reset_cli_poll_interval(tmp_path, monkeypatch):
    import random
    import time
    import typer
    from typer.testing import CliRunner
    from potpie_context_engine.ledger_contract.wire import Envelope
    from potpie.cli.commands import _common, ledger

    waits = []

    def page(request):
        cursor = int(request.url.params["after"])
        event = Envelope(
            feed_id="p",
            account_id="slack:T",
            source_id="slack:C",
            delivery_id=str(cursor + 1),
            event_type="message",
            provider="slack",
            raw_payload="{}",
        )
        events = [event.feed_record()] if len(waits) >= 4 else []
        return httpx.Response(
            200,
            json={
                "events": events,
                "has_more": False,
                "next_cursor": str(cursor + len(events)),
            },
        )

    def wait(seconds):
        waits.append(seconds)
        if len(waits) == 10:
            raise typer.Exit(0)

    client = httpx.Client
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda **kwargs: client(transport=httpx.MockTransport(page), **kwargs),
    )
    monkeypatch.setenv("POTPIE_LEDGER_URL", "https://example.test")
    monkeypatch.setenv("POTPIE_LEDGER_TOKEN", "fixture")
    monkeypatch.setenv("CONTEXT_ENGINE_HOME", str(tmp_path))
    monkeypatch.setattr(ledger, "get_root_runtime", lambda: None)
    monkeypatch.setattr(ledger, "resolve_pot_id", lambda host, pot: pot)
    monkeypatch.setattr(_common, "get_engine_client", lambda pot: None)
    monkeypatch.setattr(random, "uniform", lambda lo, hi: hi)
    monkeypatch.setattr(time, "sleep", wait)
    result = CliRunner().invoke(
        ledger.ledger_app,
        ["follow", "--pot", "p", "--source", "slack:C", "--max-idle-seconds", "300"],
    )
    assert result.exit_code == 0, result.exception
    assert waits == [30, 60, 120, 240] + [30] * 6


@pytest.mark.asyncio
async def test_daemon_shutdown_waits_for_current_graph_write(tmp_path, monkeypatch):
    import asyncio
    import threading
    from contextlib import closing
    from potpie.daemon.ledger_sync import DaemonLedgerSync

    cancellation_seen = asyncio.Event()
    shield = asyncio.shield

    async def observe_cancellation(batch):
        try:
            return await shield(batch)
        except asyncio.CancelledError:
            cancellation_seen.set()
            raise

    monkeypatch.setattr(asyncio, "shield", observe_cancellation)

    sync = DaemonLedgerSync(tmp_path, None)
    entered = threading.Event()
    release = threading.Event()
    completed = threading.Event()

    def apply(page, cursor):
        entered.set()
        if not release.wait(5):
            raise TimeoutError("test did not release the commit")
        completed.set()
        return 1, False

    transport = httpx.MockTransport(lambda _: httpx.Response(200, json={}))
    with closing(open_journal(tmp_path / "work.sqlite3")) as db:
        async with httpx.AsyncClient(
            base_url="http://localhost", transport=transport
        ) as http:
            sync.task = asyncio.create_task(sync._follow(http, "/events", db, apply))
            assert await asyncio.to_thread(entered.wait, 3)
            stop = asyncio.create_task(sync.stop())
            try:
                await asyncio.wait_for(cancellation_seen.wait(), 2)
                assert (
                    not completed.is_set() and not sync.task.done() and not stop.done()
                )
            finally:
                release.set()
                await stop
            assert completed.is_set()


@pytest.mark.parametrize("terminal", ["expired", "conflict"])
def test_terminal_plan_replacement_survives_lost_proposal_response(
    tmp_path, monkeypatch, terminal
):
    from contextlib import closing
    from types import SimpleNamespace
    from potpie.runtime import ledger_publish
    from potpie.runtime.ledger_follow import publish_page

    original = event()
    key = original["event_id"]
    later = dict(
        original,
        event_id="github:6:pr:8:merge",
        payload=dict(original["payload"], pr_id=8),
    )
    pages = {"events": [original, later], "next_cursor": "2", "has_more": False}
    empty = {"events": [], "next_cursor": "2", "has_more": False}
    attempts = {}
    proposals = []
    completed = []
    expired = False
    lookup = "inconclusive"
    lose_reply = True

    def propose(request):
        nonlocal lose_reply
        identity = request.mutation["idempotency_key"]
        plan = attempts.setdefault(identity, f"plan-{len(attempts)}")
        if identity != key and identity != later["event_id"] and lose_reply:
            lose_reply = False
            proposals.append(identity)
            raise TimeoutError("lost replacement proposal response")
        proposals.append(identity)
        return SimpleNamespace(
            ok=True,
            value=SimpleNamespace(
                ok=True, auto_applicable=True, plan_id=plan, status="validated"
            ),
        )

    def commit(engine, *, plan_id, **kwargs):
        if plan_id == "plan-0":
            if not expired:
                raise TimeoutError("lost connection before commit")
            return SimpleNamespace(
                ok=False, status=terminal, plan_id=plan_id, pot_id="p"
            )
        completed.append(plan_id)
        return SimpleNamespace(
            ok=True,
            verification=SimpleNamespace(ok=True),
            mutation_id=plan_id,
            status="committed",
        )

    def verify_commit(request):
        return SimpleNamespace(
            ok=True,
            value=SimpleNamespace(status=lookup, plan_id=request.plan_id, pot_id="p"),
        )

    engine = SimpleNamespace(propose=propose, verify_commit=verify_commit)
    publisher = ledger_publish.MergePublisher(engine, "p", lambda outcome: outcome)
    monkeypatch.setattr(ledger_publish, "commit_with_recovery", commit)
    path = tmp_path / "journal"
    with closing(open_journal(path)) as db:
        with pytest.raises(TimeoutError, match="before commit"):
            publish_page(
                db, pages, "0", "github:6", publisher.propose, publisher.verify
            )
    expired = True
    with closing(open_journal(path)) as db:
        with pytest.raises(ValueError, match="requires attention"):
            publish_page(
                db, empty, "2", "github:6", publisher.propose, publisher.verify
            )
        assert proposals == [key]
        lookup = "not_committed"
        with pytest.raises(TimeoutError, match="replacement proposal"):
            publish_page(
                db, empty, "2", "github:6", publisher.propose, publisher.verify
            )
    with closing(open_journal(path)) as db:
        assert publish_page(
            db, empty, "2", "github:6", publisher.propose, publisher.verify
        ) == (2, False)
        assert publish_page(
            db, empty, "2", "github:6", publisher.propose, publisher.verify
        ) == (0, False)
    assert proposals[1] == proposals[2] != key
    assert completed == ["plan-1", "plan-2"]
    assert journal_progress(path)["verified"] == 2


def test_raw_deliveries_survive_restart_without_blocking_unsupported_events(tmp_path):
    import json
    from potpie_context_engine.ledger_contract.wire import Envelope
    from potpie.runtime.ledger_follow import publish_page

    path = tmp_path / "journal"
    db = open_journal(path)
    source = "github:6"

    def record(delivery, kind, body):
        return Envelope(
            feed_id="f",
            account_id="a",
            source_id=source,
            provider="github",
            delivery_id=delivery,
            event_type=kind,
            raw_payload=json.dumps(body),
        ).feed_record()

    repo = {"id": 6, "full_name": "example/payments", "private": False}
    body = {
        "action": "closed",
        "repository": repo,
        "pull_request": {
            "id": 99,
            "number": 9,
            "merged": True,
            "merged_at": "2026-12-01T12:00:00Z",
        },
    }
    events = [
        record("push", "push", {}),
        record("invalid", "pull_request", dict(body, pull_request={"merged": True})),
        record("one", "pull_request", body),
        record("two", "pull_request", body),
    ]
    page = {"events": events, "next_cursor": "4", "has_more": False}
    seen = []

    def propose(key, op):
        seen.append(key)
        return "plan"

    assert publish_page(
        db,
        page,
        "0",
        source,
        propose,
        lambda _: {"verified": True},
        stopping=lambda: True,
        feed_id="f",
    ) == (0, False)
    db.close()
    with open_journal(path) as db:
        assert db.execute("SELECT count(*) FROM inbox WHERE routed=0").fetchone() == (
            4,
        )
        assert publish_page(
            db,
            {"events": [], "next_cursor": "4", "has_more": False},
            "4",
            source,
            propose,
            lambda _: {"verified": True},
            feed_id="f",
        ) == (1, False)
        assert seen == ["github:6:pr:99:merge"]
        assert db.execute("SELECT COUNT(*) FROM inbox").fetchone() == (4,)


@pytest.mark.asyncio
async def test_daemon_increases_empty_poll_interval_and_resets_on_activity(
    tmp_path, monkeypatch
):
    import asyncio
    from potpie.daemon.ledger_sync import DaemonLedgerSync
    from potpie.daemon import ledger_sync
    from contextlib import closing

    sleeps = []

    async def wait(seconds):
        sleeps.append(seconds)
        if len(sleeps) == 6:
            raise asyncio.CancelledError

    monkeypatch.setattr(ledger_sync.asyncio, "sleep", wait)
    monkeypatch.setattr(ledger_sync.random, "uniform", lambda *_: 1)

    def respond(request):
        events = [{"id": "activity"}] if len(sleeps) == 5 else []
        return httpx.Response(
            200, json={"events": events, "has_more": False, "next_cursor": "0"}
        )

    with closing(open_journal(tmp_path / "journal")) as db:
        async with httpx.AsyncClient(
            base_url="https://test.example", transport=httpx.MockTransport(respond)
        ) as http:
            with pytest.raises(asyncio.CancelledError):
                await DaemonLedgerSync(tmp_path, None)._follow(
                    http, "events", db, lambda page, cursor: (0, page["has_more"])
                )
    assert sleeps == [30, 60, 120, 240, 300, 30]


def test_merge_projection_uses_backfill_entity_keys_and_provider_citation():
    from potpie.runtime.ledger_follow import merge_operation

    record = event()
    op = merge_operation(record, record["source_id"])
    assert op["subject"]["key"] == "activity:github:pr:example/payments:42"
    assert op["targets"][0]["key"] == "repo:example-payments"
    assert op["evidence"][0]["source_ref"] == record["payload"]["citation"]


def test_rebuilt_journal_reconciles_a_pre_upgrade_merge_plan(monkeypatch):
    from types import SimpleNamespace
    from potpie.runtime import ledger_publish
    from potpie.runtime.ledger_follow import merge_operation

    fact = event()
    identity = fact["event_id"]
    requested = []

    def propose(req):
        assert req.mutation["idempotency_key"] == identity
        op = req.mutation["operations"][0]
        requested.append(op["subject"]["key"])
        if op["targets"][0]["key"] == "repo:github.com/example/payments":
            return SimpleNamespace(
                ok=True,
                value=SimpleNamespace(ok=False, status="error", plan_id="original"),
            )
        return SimpleNamespace(
            ok=True,
            value=SimpleNamespace(
                status="invalid", issues=[{"code": "idempotency_key_reused"}]
            ),
        )

    def commit(engine, *, plan_id, verify, **options):
        assert plan_id == "original" and verify
        return SimpleNamespace(
            ok=True, verification=SimpleNamespace(ok=True), mutation_id="first-write"
        )

    monkeypatch.setattr(ledger_publish, "commit_with_recovery", commit)
    publisher = ledger_publish.MergePublisher(
        SimpleNamespace(propose=propose), "pot", lambda x: x
    )
    plan = publisher.propose(identity, merge_operation(fact, fact["source_id"]))
    assert publisher.verify(plan) == {
        "plan_id": "original",
        "mutation_id": "first-write",
        "verified": True,
    }
    assert requested == [
        "activity:github:pr:example/payments:42",
        "activity:" + identity,
    ]
