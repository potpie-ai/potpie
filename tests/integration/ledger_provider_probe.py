"""Exercise the release entry points against a dedicated queue and disposable PostgreSQL schema.

Requires the standalone ledger, SQS_QUEUE_URL ending in /ledger-qa-<id>.fifo, PGSSLROOTCERT,
LEDGER_DB_SCHEMA=ledger_qa_<id>, QA_MIGRATION_DSN and QA_RUNTIME_DSN. Both logins
must have access only as appropriate to that schema. All webhook fixtures are synthetic.
"""

# ruff: noqa: S603 -- launches only this interpreter and fixed ledger commands.
import base64
from contextlib import ExitStack
import hashlib
import hmac
import http.client
import json
import os
import secrets
import socket
import ssl
import subprocess
import sys
import time
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from uuid import uuid4

from psycopg.conninfo import make_conninfo
from psycopg import sql
import psycopg

from event_ledger.target_tls import generate_keypair


def check(value, message):
    if not value:
        raise RuntimeError(message)


def wait_for(predicate, seconds=75):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if predicate():
            return
        time.sleep(0.25)
    raise TimeoutError("timed out waiting for the ledger checkpoint")


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=28)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def main():
    schema = os.environ["LEDGER_DB_SCHEMA"]
    suffix = schema.removeprefix("ledger_qa_")
    check(
        schema.startswith("ledger_qa_") and suffix.isalnum(), "use a disposable schema"
    )
    check(
        urlsplit(os.environ["SQS_QUEUE_URL"]).path.split("/")[-1]
        == "ledger-qa-" + suffix + ".fifo",
        "use the queue dedicated to this probe",
    )
    dsns = {
        name: make_conninfo(
            os.environ["QA_" + name + "_DSN"], options="-c search_path=" + schema
        )
        for name in ("RUNTIME", "MIGRATION")
    }
    feed = "qa-" + uuid4().hex
    providers = ("github", "slack", "linear")
    keys = {p: secrets.token_hex(32) for p in providers}
    grants = {p: secrets.token_hex(32) for p in providers}
    sources = {"github": "github:92", "slack": "slack:CQA", "linear": "linear:team-qa"}
    accounts = {"github": "github:91", "slack": "slack:TQA", "linear": "linear:org-qa"}
    before = os.environ.copy()
    # Child processes only receive the connection and provider material required by their job.
    for key in (
        "QA_RUNTIME_DSN",
        "QA_MIGRATION_DSN",
        "DATABASE_ADMIN_SECRET_ARN",
        "LEDGER_ADMIN_JSON",
        "LEDGER_QUEUE_URL",
        "LEDGER_OVERFLOW_BUCKET",
        "LEDGER_ENABLE_OVERFLOW",
    ):
        before.pop(key, None)
    common = {
        **before,
        "DATABASE_URL": dsns["RUNTIME"],
        "LEDGER_PROVIDERS": ",".join(providers),
        "LEDGER_READER_AUTH": "grants",
        "LEDGER_FEED_ID": feed,
        "LEDGER_ACCOUNT_ID": accounts["github"],
        "LEDGER_SOURCE_ID": sources["github"],
        "SLACK_FEED_ID": feed,
        "SLACK_WORKSPACE_ID": "TQA",
        "SLACK_CHANNEL_ID": "CQA",
        "LINEAR_FEED_ID": feed,
        "LINEAR_ORGANIZATION_ID": "org-qa",
        "LINEAR_TEAM_ID": "team-qa",
        "LEDGER_PAYLOAD_KEYRING": json.dumps(
            {
                "active": "qa",
                "keys": {"qa": base64.b64encode(secrets.token_bytes(32)).decode()},
            }
        ),
    }
    cmd = [sys.executable, "-m", "event_ledger"]
    with (
        psycopg.connect(dsns["MIGRATION"], autocommit=True) as db,
        ExitStack() as cleanup,
    ):
        check(
            db.execute("SELECT current_schema()").fetchone()[0] == schema,
            "unexpected migration schema",
        )
        if not common.get("LEDGER_REGISTRY_BUCKET") and not common.get(
            "LEDGER_REGISTRY_DIR"
        ):
            common["LEDGER_REGISTRY_DIR"] = cleanup.enter_context(TemporaryDirectory())
        common["LEDGER_REGISTRY_NAMESPACE"] = schema
        subprocess.run(
            [*cmd, "migrate"],
            env={**common, "DATABASE_URL": dsns["MIGRATION"]},
            check=True,
        )
        with psycopg.connect(dsns["RUNTIME"]) as runtime:
            reader_role = sql.Identifier(runtime.info.user)
        for rights, tables in [
            ("SELECT, UPDATE", "ledger_binding"),
            ("SELECT, INSERT", "ledger_event, ledger_delivery"),
            ("SELECT", "ledger_reader_grant"),
        ]:
            db.execute(
                sql.SQL("GRANT {} ON {} TO {}").format(
                    sql.SQL(rights), sql.SQL(tables), reader_role
                )
            )
        for p in providers:
            db.execute(
                "INSERT INTO ledger_reader_grant VALUES (%s,%s,%s,%s,%s)",
                (
                    feed,
                    accounts[p],
                    sources[p],
                    "probe",
                    hashlib.sha256(grants[p].encode()).digest(),
                ),
            )
        cert, key = generate_keypair()
        tls = ssl.create_default_context(cadata=cert.decode())

        def call(method, path, body=None, headers=None):
            with socket.create_connection(("127.0.0.1", 8443), timeout=8) as tcp:
                with tls.wrap_socket(
                    tcp, server_hostname="event-ledger.internal"
                ) as sock:
                    conn = http.client.HTTPConnection(
                        "event-ledger.internal", timeout=8
                    )
                    conn.sock = sock
                    conn.request(method, path, body, headers or {})
                    response = conn.getresponse()
                    return response.status, response.read()

        def launch(mode, env):
            proc = subprocess.Popen([*cmd, mode], env=env)
            cleanup.callback(stop, proc)
            return proc

        api = launch(
            "api",
            {
                **common,
                "LEDGER_TLS_CERT_PEM": cert.decode(),
                "LEDGER_TLS_KEY_PEM": key.decode(),
                "GITHUB_WEBHOOK_SECRET": keys["github"],
                "SLACK_APP_ID": "AQA",
                "SLACK_SIGNING_SECRET": keys["slack"],
                "LINEAR_SIGNING_SECRET": keys["linear"],
            },
        )

        def ready():
            check(api.poll() is None, "receiver exited")
            try:
                return call("GET", "/healthz")[0] == 200
            except ConnectionRefusedError:
                return False

        wait_for(ready)
        received = {p: {} for p in providers}

        def fixture(p, seq):
            ident = str(uuid4())
            stamp = str(int(time.time()))
            if p == "slack":
                body = {
                    "team_id": "TQA",
                    "api_app_id": "AQA",
                    "type": "event_callback",
                    "event_id": ident,
                    "event": {
                        "channel": "CQA",
                        "type": "message",
                        "text": f"synthetic message {seq}",
                    },
                    "token": secrets.token_hex(12),
                }
            elif p == "linear":
                body = {
                    "organizationId": "org-qa",
                    "type": "Issue",
                    "action": "update",
                    "data": {
                        "id": str(uuid4()),
                        "teamId": "team-qa",
                        "title": f"synthetic issue {seq}",
                    },
                    "webhookTimestamp": int(time.time() * 1000),
                }
            else:
                body = {
                    "installation": {"id": 91},
                    "repository": {"id": 92, "private": False},
                    "test": seq,
                }
            raw = json.dumps(body, indent=2).encode()
            prefix = f"v0:{stamp}:".encode() if p == "slack" else b""
            sig = hmac.new(keys[p].encode(), prefix + raw, hashlib.sha256).hexdigest()
            headers = {
                "slack": {
                    "X-Slack-Signature": "v0=" + sig,
                    "X-Slack-Request-Timestamp": stamp,
                },
                "linear": {"Linear-Signature": sig, "Linear-Delivery": ident},
                "github": {
                    "X-Hub-Signature-256": "sha256=" + sig,
                    "X-GitHub-Delivery": ident,
                    "X-GitHub-Event": "push",
                },
            }[p]
            body.pop("token", None)
            received[p][ident] = body
            return raw, headers

        def read(p, after, *, as_provider=None):
            return call(
                "GET",
                f"/v1/feeds/{feed}/streams/{sources[p]}/events?after={after}&limit=1",
                headers={"Authorization": "Bearer " + grants[as_provider or p]},
            )

        def send(p, msg):
            status, _ = call("POST", "/webhooks/" + p, *msg)
            check(
                status == (204 if p == "github" else 200),
                "valid signed delivery rejected",
            )

        for p in providers:
            first = fixture(p, 1)
            send(p, first)
            send(p, first)
            send(p, fixture(p, 2))
            check(
                call("POST", "/webhooks/" + p, b"{}")[0] == 401,
                "unsigned delivery accepted",
            )
            check(
                json.loads(read(p, 0)[1])["events"] == [],
                "unexpected row before writer startup",
            )
        delayed = launch("dispatcher", common)

        def committed():
            check(delayed.poll() is None, "dispatcher exited")
            return (
                db.execute(
                    "SELECT count(*) FROM ledger_event WHERE pot=%s", (feed,)
                ).fetchone()[0]
                == 6
            )

        wait_for(committed, 120)
        check(
            db.execute(
                "SELECT count(*),count(event),count(payload_ciphertext) FROM ledger_event WHERE pot=%s",
                (feed,),
            ).fetchone()
            == (6, 0, 6),
            "plaintext or missing event",
        )
        check(
            db.execute(
                "SELECT count(*) FROM ledger_capture_log WHERE feed_id=%s AND received_at IS NOT NULL",
                (feed,),
            ).fetchone()[0]
            == 6,
            "missing capture receipts",
        )
        for i, p in enumerate(providers):
            hdr = {"Authorization": "Bearer " + grants[p]}
            check(
                json.loads(call("GET", "/v1/feeds", headers=hdr)[1])["feeds"]
                == [{"feed_id": feed, "source_id": sources[p]}],
                "discovery crossed stream",
            )
            check(
                read(p, 0, as_provider=providers[(i + 1) % 3])[0] == 403,
                "cross-stream replay",
            )
            check(read(p, 3)[0] == 409, "out of range cursor accepted")
            cursor = "0"
            seen = {}
            for n in range(2):
                status, raw = read(p, cursor)
                check(status == 200, "cursor replay failed")
                page = json.loads(raw)
                check(
                    len(page["events"]) == 1 and page["has_more"] == (n == 0),
                    "pagination failed",
                )
                event = page["events"][0]
                seen[event["delivery_id"]] = json.loads(event["raw_payload"])
                cursor = page["next_cursor"]
            check(seen == received[p], "wrong payload or duplicate")
            check(list(seen) == list(received[p]), "stream replay reordered deliveries")
            check(
                cursor == "2" and json.loads(read(p, cursor)[1])["events"] == [],
                "resume did not converge",
            )
        print(
            json.dumps(
                {
                    "signed_posts": 9,
                    "committed_events": 6,
                    "capture_receipts": 6,
                    "plaintext_rows": 0,
                    "providers": list(providers),
                    "cursor_per_stream": 2,
                    "cross_stream_access": "denied",
                    "unsigned": "rejected",
                    "writer_started_after_capture": True,
                    "per_stream_order": "preserved",
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
