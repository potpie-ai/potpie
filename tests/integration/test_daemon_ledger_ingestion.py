"""Replay a merge while the OSS daemon is offline, then query its verified graph."""

# ruff: noqa: S101 - pytest checks
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import threading
import time
from uuid import uuid4

import httpx
import pytest
import uvicorn


@pytest.mark.skipif(
    not os.getenv("POTPIE_TEST_LEDGER_DSN"), reason="requires disposable PostgreSQL"
)
@pytest.mark.parametrize(
    "shared_feed", [False, True], ids=["legacy-pot-feed", "shared-feed"]
)
def test_daemon_catches_up_without_a_follow_command(
    short_socket_dir, tmp_path, monkeypatch, ledger_keyring, shared_feed
):
    import psycopg
    import potpie
    import potpie_context_engine
    from potpie.runtime.ledger_follow import journal_progress, stream_directory
    from event_ledger.app import build_app
    from event_ledger.store import Binding, Store

    home = short_socket_dir
    repo = {"id": 99, "full_name": "example/payments", "private": False}
    pr = {
        "id": 7,
        "number": 42,
        "merged_at": "2026-01-01T10:00:00Z",
        "merged": True,
        "base": {"repo": repo},
    }
    if sample := os.getenv("POTPIE_TEST_MERGED_PR"):
        pr = json.loads(Path(sample).read_text())
        repo = pr["base"]["repo"]
    assert repo["private"] is False and pr["merged"] is True
    citation = f"https://github.com/{repo['full_name']}/pull/{pr['number']}"
    env = {
        **os.environ,
        "CONTEXT_ENGINE_HOME": str(home),
        "HOME": str(tmp_path),
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
        "XDG_CACHE_HOME": str(tmp_path / "cache"),
        "CONTEXT_ENGINE_HOST_MODE": "in_process",
        "POTPIE_TELEMETRY_DISABLED": "1",
        "CONTEXT_ENGINE_BACKEND": os.getenv("POTPIE_TEST_LEDGER_BACKEND", "embedded"),
        "CONTEXT_ENGINE_EMBEDDER": "none",
        "PYTHONPATH": os.pathsep.join(
            str(Path(pkg.__file__).resolve().parents[1])
            for pkg in (potpie, potpie_context_engine)
        ),
    }
    for name in (
        "LEDGER_POT_ID",
        "POTPIE_LEDGER_FEED_ID",
        "LEDGER_SOURCE",
        "POTPIE_LEDGER_URL",
        "POTPIE_LEDGER_TOKEN",
        "POTPIE_MANAGED_URL",
        "POTPIE_MANAGED_TOKEN",
    ):
        env.pop(name, None)

    def cli(*args):
        result = subprocess.run(  # noqa: S603 - fixed interpreter and local CLI arguments
            [
                sys.executable,
                "-c",
                "from potpie.cli.main import main; main()",
                "--json",
                *args,
            ],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert result.returncode == 0, (args, result.stdout, result.stderr)
        data = json.loads(result.stdout)
        return data.get("result", data)

    created = cli("pot", "create", "ledger-e2e")
    pot = created.get("pot_id") or created.get("id") or created["pot"]["id"]
    source = f"github:{repo['id']}"
    feed = "feed-" + uuid4().hex if shared_feed else pot
    binding = Binding(feed, "github:17", source)
    store = Store(os.environ["POTPIE_TEST_LEDGER_DSN"], binding)
    store.migrate()
    secret, reader = secrets.token_hex(32), secrets.token_hex(32)
    from event_ledger import writer
    from event_ledger.dispatcher import dispatch_batch
    from event_ledger.receiver import github_routes
    from event_ledger.transport import QueueTransport

    # Exercise the same dispatcher with a local queue or an SQS HTTP endpoint.
    records = []
    seen = set()

    class Queue:
        def send_message(self, **kwargs):
            if kwargs["MessageDeduplicationId"] in seen:
                return
            seen.add(kwargs["MessageDeduplicationId"])
            ident = str(uuid4())
            records.append(
                {
                    "MessageId": ident,
                    "Attributes": {"MessageGroupId": kwargs["MessageGroupId"]},
                    "ReceiptHandle": ident,
                    "Body": kwargs["MessageBody"],
                }
            )

        def receive_message(self, **kwargs):
            return {"Messages": records.copy()}

        def delete_message(self, **kwargs):
            records[:] = [
                r for r in records if r["ReceiptHandle"] != kwargs["ReceiptHandle"]
            ]

    queue = Queue()
    queue_url = "test"
    if endpoint_url := os.getenv("POTPIE_TEST_SQS_ENDPOINT"):
        import boto3

        queue = boto3.client(
            "sqs",
            endpoint_url=endpoint_url,
            region_name="us-east-1",
            aws_access_key_id="testing",
            aws_secret_access_key="testing",  # noqa: S106 - isolated emulator only
        )
        queue_url = queue.create_queue(
            QueueName="ledger-e2e-" + uuid4().hex + ".fifo",
            Attributes={"FifoQueue": "true"},
        )["QueueUrl"]
    transport = QueueTransport(queue, queue_url)
    other_reader = secrets.token_hex(32)
    if shared_feed:
        with store.connect() as db:
            for name, token in (
                ("developer-one", reader),
                ("developer-two", other_reader),
            ):
                db.execute(
                    "INSERT INTO ledger_reader_grant VALUES (%s,%s,%s,%s,%s)",
                    (*store.key, name, hashlib.sha256(token.encode()).digest()),
                )
    app = build_app(binding, store, None if shared_feed else reader)
    app.include_router(github_routes(binding, secret, transport.send))
    monkeypatch.setattr(writer, "runtime_dsn", lambda: store.dsn)
    resumed = threading.Event()

    @app.middleware("http")
    async def observe_resume(request, call_next):
        result = await call_next(request)
        if (
            request.url.path.endswith("/events")
            and request.query_params.get("after") == "1"
            and result.status_code == 200
        ):
            resumed.set()
        return result

    # Prebind once so the server and the caller cannot race for a free port.
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    endpoint = f"http://127.0.0.1:{sock.getsockname()[1]}"
    server = uvicorn.Server(
        uvicorn.Config(app, log_level="error", access_log=False, ws="none")
    )
    thread = threading.Thread(
        target=server.run, kwargs={"sockets": [sock]}, daemon=True
    )
    thread.start()
    journal = (
        stream_directory(home, endpoint, pot, source, feed_id=feed) / "work.sqlite3"
    )
    started = False
    try:
        deadline = time.monotonic() + 10
        while not server.started and thread.is_alive() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert server.started
        body = json.dumps(
            {
                "action": "closed",
                "installation": {"id": 17},
                "repository": repo,
                "pull_request": pr,
            }
        ).encode()
        signature = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
        headers = {
            "X-GitHub-Event": "pull_request",
            "X-GitHub-Delivery": str(uuid4()),
            "X-Hub-Signature-256": "sha256=" + signature,
        }
        with httpx.Client(base_url=endpoint) as http:
            for _ in range(2):
                assert (
                    http.post(
                        "/webhooks/github", content=body, headers=headers
                    ).status_code
                    == 204
                )
        assert store.captured_position() == 0
        received = {}
        committed = set()

        class ObserveDispatch:
            def receive_message(self, **kwargs):
                batch = queue.receive_message(**kwargs)
                for message in batch.get("Messages", []):
                    received[message["ReceiptHandle"]] = message["MessageId"]
                return batch

            def delete_message(self, *, QueueUrl, ReceiptHandle):
                queue.delete_message(QueueUrl=QueueUrl, ReceiptHandle=ReceiptHandle)
                committed.add(received[ReceiptHandle])

        observer = ObserveDispatch()
        deadline = time.monotonic() + 45
        while not committed and time.monotonic() < deadline:
            dispatch_batch(observer, queue_url, threading.Event())
        assert len(committed) == 1, "duplicate webhook IDs share one FIFO send identity"
        assert store.captured_position() == 1
        assert store.page(0, 10)["events"][0]["raw_payload"].encode() == body
        assert journal_progress(journal)["downloaded"] == 0
        env.update(
            POTPIE_LEDGER_URL=endpoint,
            POTPIE_LEDGER_TOKEN=reader,
            LEDGER_POT_ID=pot,
            LEDGER_SOURCE=source,
            CONTEXT_ENGINE_HOST_MODE="daemon",
        )
        if shared_feed:
            env["POTPIE_LEDGER_FEED_ID"] = feed
        cli("daemon", "start")
        started = True
        deadline = time.monotonic() + 35
        while time.monotonic() < deadline:
            if journal.exists() and journal_progress(journal)["verified"] == 1:
                break
            time.sleep(0.1)

        progress = cli("ledger", "progress", "--pot", pot, "--source", source)
        assert (
            progress["captured_position"],
            progress["downloaded"],
            progress["verified"],
            progress["pending"],
        ) == (1, 1, 1, 0), progress
        assert (
            progress["pot_id"],
            progress["feed_id"],
            progress["downloaded_cursor"],
        ) == (pot, feed, "1")
        cli("daemon", "stop")
        started = False
        resumed.clear()
        cli("daemon", "start")
        started = True
        assert resumed.wait(10), "restarted daemon did not request the saved cursor"
        timeline = cli(
            "graph",
            "read",
            "--pot",
            pot,
            "--subgraph",
            "recent_changes",
            "--view",
            "timeline",
            "--scope",
            "repo:github.com/" + repo["full_name"],
            "--detail",
            "full",
        )
        citations = [ref for e in timeline["events"] for ref in e["source_refs"]]
        assert citations.count(citation) == 1
        assert cli("ledger", "progress", "--pot", pot, "--source", source) == progress
        if shared_feed:
            second = cli("pot", "create", "ledger-other")
            other_pot = second.get("pot_id") or second.get("id") or second["pot"]["id"]
            env.pop("POTPIE_LEDGER_FEED_ID")
            env["POTPIE_LEDGER_TOKEN"] = other_reader
            flags = ["--pot", other_pot, "--source", source, "--feed", feed]
            assert cli("ledger", "progress", *flags)["downloaded_cursor"] == "0"
            assert cli("ledger", "follow", *flags, "--once")["verified"] == 1
            assert cli("ledger", "progress", *flags)["downloaded_cursor"] == "1"
            second_timeline = cli(
                "graph",
                "read",
                "--pot",
                other_pot,
                "--subgraph",
                "recent_changes",
                "--view",
                "timeline",
                "--scope",
                "repo:github.com/" + repo["full_name"],
                "--detail",
                "full",
            )
            assert [
                ref for e in second_timeline["events"] for ref in e["source_refs"]
            ].count(citation) == 1
            assert store.captured_position() == 1
        print(
            json.dumps(
                {
                    "graph_backend": env["CONTEXT_ENGINE_BACKEND"],
                    "citation": citation,
                    "deliveries": 2,
                    "resumed_cursor": "1",
                    "graph_citations": citations.count(citation),
                    "graph_event": next(
                        e for e in timeline["events"] if citation in e["source_refs"]
                    ),
                    **progress,
                }
            )
        )
    finally:
        try:
            if started:
                cli("daemon", "stop")
        finally:
            if endpoint_url:
                queue.delete_queue(QueueUrl=queue_url)
            server.should_exit = True
            thread.join(10)
            sock.close()
            with psycopg.connect(store.dsn) as db:
                for sql in (
                    "DELETE FROM ledger_delivery WHERE pot=%s",
                    "DELETE FROM ledger_event WHERE pot=%s",
                    "DELETE FROM ledger_reader_grant WHERE pot=%s",
                    "DELETE FROM ledger_binding WHERE pot=%s",
                ):
                    db.execute(sql, (feed,))
