"""The scheduled worker repairs failed provider deliveries and exits."""

# ruff: noqa: S101
from datetime import UTC, datetime, timedelta

import httpx
import pytest

rsa = pytest.importorskip("cryptography.hazmat.primitives.asymmetric.rsa")
pytest.importorskip("jwt")

from event_ledger.recovery import recover  # noqa: E402 - optional test dependencies


def test_recovery_paginates_and_only_retries_latest_scoped_failure():
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    now = datetime.now(UTC)

    def row(guid, number, status, **extra):
        return dict(
            {
                "guid": guid,
                "id": number,
                "delivered_at": now.isoformat(),
                "installation_id": 10,
                "repository_id": 99,
                "event": "push",
                "status": str(status),
                "status_code": status,
            },
            **extra,
        )

    posts = []

    def github(req):
        assert req.headers["Authorization"].startswith("Bearer ")
        if req.method == "POST":
            posts.append(req.url.path)
            return httpx.Response(202)
        if "cursor" in req.url.params:
            return httpx.Response(
                200,
                json=[
                    row(
                        "retry-me",
                        1,
                        503,
                        delivered_at=(now - timedelta(hours=2)).isoformat(),
                    ),
                    row("already-delivered", 6, 500),
                    row("pending", 7, 503),
                ],
            )
        return httpx.Response(
            200,
            json=[
                row("retry-me", 2, 503),
                row("already-delivered", 3, 200),
                row("foreign", 4, 502, repository_id=55),
                row("another-account", 5, 503, installation_id=11),
                row(
                    "expired",
                    8,
                    503,
                    delivered_at=(now - timedelta(days=4)).isoformat(),
                ),
                dict(row("pending", 9, 0), status="Pending"),
                row("account-only", 10, 503, repository_id=None),
                row("revocation", 11, 503, repository_id=None, event="installation"),
            ],
            headers={
                "Link": '<https://api.github.com/app/hook/deliveries?cursor=two>; rel="next"'
            },
        )

    with httpx.Client(
        base_url="https://api.github.com", transport=httpx.MockTransport(github)
    ) as http:
        assert recover(http, "17", key, 10, 99) == 2
    assert set(posts) == {
        "/app/hook/deliveries/2/attempts",
        "/app/hook/deliveries/11/attempts",
    }


def test_failed_retry_does_not_hide_new_deliveries_or_retry_expired_ids(monkeypatch):
    from copy import deepcopy
    from event_ledger import recovery

    monkeypatch.setattr(recovery, "app_headers", lambda *_: {})
    now = datetime.now(UTC)
    state = {
        "url": None,
        "attempts": {
            "expired": [(now - timedelta(days=4)).isoformat(), 9, False],
            "old": [now.isoformat(), 10, False],
        },
    }
    seen = []
    new_id = 11

    def save(value):
        nonlocal state
        state = deepcopy(value)

    def provider(request):
        seen.append(request.url.path)
        if request.method == "GET":
            return httpx.Response(
                200,
                json=[
                    {
                        "installation_id": 10,
                        "repository_id": 99,
                        "id": new_id,
                        "guid": str(new_id),
                        "delivered_at": now.isoformat(),
                        "status_code": 502,
                    }
                ],
            )
        return httpx.Response(502 if request.url.path.endswith("/10/attempts") else 202)

    with httpx.Client(
        base_url="https://api.github.com", transport=httpx.MockTransport(provider)
    ) as http:
        for new_id in (11, 12):
            with pytest.raises(RuntimeError, match="redelivery"):
                recover(http, "17", None, 10, 99, checkpoint=state, save=save)
    assert seen.count(recovery.DELIVERIES) == 2
    assert seen.count(recovery.DELIVERIES + "/10/attempts") == 2
    assert all(recovery.DELIVERIES + f"/{i}/attempts" in seen for i in (11, 12))
    assert all("/9/attempts" not in path for path in seen)


def test_recovery_rejects_foreign_pagination_and_surfaces_rate_limit():
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    for response, error in [
        (
            httpx.Response(
                200, json=[], headers={"Link": '<https://example.test/x>; rel="next"'}
            ),
            ValueError,
        ),
        (httpx.Response(429, headers={"Retry-After": "600"}), httpx.HTTPStatusError),
    ]:
        with httpx.Client(
            base_url="https://api.github.com",
            transport=httpx.MockTransport(lambda _: response),
        ) as http:
            with pytest.raises(error):
                recover(http, "17", key, 10, 99)


def test_queue_preserves_large_signed_bytes_and_rejects_unrepresentable_bodies():
    import base64
    import secrets
    from event_ledger.envelope import Envelope
    from event_ledger.transport import PayloadTooLarge, QueueTransport, unpack

    class Channel:
        def send_message(self, **values):
            self.body = values["MessageBody"]

    channel = Channel()
    queue = QueueTransport(channel, "local")
    raw = '{"text":"' + ("日本語" * 200_000) + '"}'
    event = Envelope(
        feed_id="feed",
        account_id="account",
        source_id="source",
        provider="adapter",
        delivery_id="123",
        event_type="observed",
        raw_payload=raw,
    )
    queue.send(event)
    assert unpack(channel.body) == event
    original = channel.body
    with pytest.raises(PayloadTooLarge):
        queue.send(
            event.model_copy(
                update={
                    "raw_payload": base64.b64encode(
                        secrets.token_bytes(1_100_000)
                    ).decode()
                }
            )
        )
    assert channel.body == original


def test_scheduled_worker_honors_provider_cooldown():
    from event_ledger.recovery import rate_limit_until

    now = datetime.now(UTC)
    assert rate_limit_until(httpx.Response(403), now) is None
    assert rate_limit_until(
        httpx.Response(429, headers={"Retry-After": "600"}), now
    ) == now + timedelta(minutes=10)
    assert rate_limit_until(httpx.Response(429), now) == now + timedelta(minutes=1)


def test_overflow_survives_duplicate_reads_and_rejects_corrupt_body():
    import base64
    import io
    import json
    import secrets
    from event_ledger.envelope import Envelope
    from event_ledger.transport import QueueTransport, unpack

    class Objects:
        def put_object(self, **request):
            self.saved = request

        def get_object(self, **request):
            assert request == {"Bucket": "private-test", "Key": self.saved["Key"]}
            raw = self.saved["Body"]
            return {"ContentLength": len(raw), "Body": io.BytesIO(raw)}

    class Queue:
        def send_message(self, **request):
            self.body = request["MessageBody"]

    s3 = Objects()
    sqs = Queue()
    adapter = QueueTransport(sqs, "queue", bucket="private-test", s3=s3)
    data = base64.b64encode(secrets.token_bytes(1_100_000)).decode()
    envelope = Envelope(
        feed_id="feed",
        account_id="account",
        source_id="source",
        provider="provider",
        delivery_id="one",
        event_type="push",
        raw_payload=data,
    )
    adapter.send(envelope)
    assert len(sqs.body) < 1024
    assert json.loads(sqs.body)["transport"] == "s3-v1"
    assert unpack(sqs.body, bucket="private-test", s3=s3) == envelope
    assert unpack(sqs.body, bucket="private-test", s3=s3) == envelope
    s3.saved["Body"] = (
        b"x" + s3.saved["Body"][1:]
        if s3.saved["Body"][:1] != b"x"
        else b"y" + s3.saved["Body"][1:]
    )
    with pytest.raises(ValueError, match="checksum"):
        unpack(sqs.body, bucket="private-test", s3=s3)


@pytest.mark.parametrize("override", [None, "override-queue.fifo"])
def test_receiver_and_dispatcher_use_the_same_queue(monkeypatch, override):
    pytest.importorskip("botocore")
    from event_ledger import dispatcher, transport

    monkeypatch.setenv("SQS_QUEUE_URL", "managed-queue.fifo")
    monkeypatch.delenv("LEDGER_QUEUE_URL", raising=False)
    if override:
        monkeypatch.setenv("LEDGER_QUEUE_URL", override)
    monkeypatch.setattr(transport, "aws_client", lambda *a, **kw: None)
    monkeypatch.setattr(dispatcher, "aws_client", lambda *a, **kw: None)
    monkeypatch.setattr(dispatcher, "check_ingress", lambda *_: None)
    monkeypatch.setattr(dispatcher.signal, "signal", lambda *args: None)
    calls = []

    def one_batch(client, url, stop):
        calls.append(url)
        stop.set()

    monkeypatch.setattr(dispatcher, "dispatch_batch", one_batch)
    dispatcher.run()
    assert (
        calls
        == [transport.QueueTransport.from_env().url]
        == [override or "managed-queue.fifo"]
    )


def test_managed_queue_and_bucket_require_explicit_overflow_opt_in(monkeypatch):
    from event_ledger import transport

    monkeypatch.setattr(transport, "aws_client", lambda service: service)
    for key in ("LEDGER_QUEUE_URL", "LEDGER_OVERFLOW_BUCKET", "LEDGER_ENABLE_OVERFLOW"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("SQS_QUEUE_URL", "managed-queue.fifo")
    monkeypatch.setenv("PAYLOAD_S3_BUCKET", "available-bucket")
    default = transport.QueueTransport.from_env()
    assert default.url == "managed-queue.fifo"
    assert default.bucket is None and default.s3 is None
    monkeypatch.setenv("LEDGER_ENABLE_OVERFLOW", "true")
    assert transport.QueueTransport.from_env().bucket == "available-bucket"
    monkeypatch.setenv("LEDGER_OVERFLOW_BUCKET", "existing-stack-bucket")
    assert transport.overflow_bucket() == "existing-stack-bucket"


@pytest.mark.parametrize("shape", ["raw", "two-json", "shared-json"])
def test_standalone_writer_accepts_ecs_database_secret_formats(
    monkeypatch, tmp_path, shape
):
    import json
    from pathlib import Path
    from event_ledger import writer

    dsn, pem = "dbname=ledger sslmode=verify-full", "fixture certificate"
    values = {"db": dsn, "ca": pem}
    if shape != "raw":
        values = {
            "db": json.dumps({"dsn": dsn, "ca": pem}),
            "ca": json.dumps({"ca": pem}),
        }

    class Client:
        def get_secret_value(self, *, SecretId):
            return {"SecretString": values[SecretId]}

    monkeypatch.setattr(writer, "aws_client", lambda _: Client())
    monkeypatch.setattr(writer.tempfile, "gettempdir", lambda: str(tmp_path))
    for name in ("DATABASE_URL", "DATABASE_SECRET_ARN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LEDGER_DB_SECRET_ARN", "db")
    monkeypatch.setenv("LEDGER_CA_SECRET_ARN", "db" if shape == "shared-json" else "ca")
    monkeypatch.setenv("PGSSLROOTCERT", "")
    writer.runtime_dsn.cache_clear()
    try:
        assert writer.runtime_dsn() == dsn
        assert Path(writer.os.environ["PGSSLROOTCERT"]).read_text() == pem
    finally:
        writer.runtime_dsn.cache_clear()


@pytest.mark.parametrize(
    ("state", "allowed"),
    [
        ("missing", False),
        ("suspended", False),
        ("removed", False),
        ("private", False),
        ("visible", True),
        ("outage", None),
    ],
)
def test_github_rechecks_installation_membership_and_visibility(
    monkeypatch, state, allowed
):
    from event_ledger import recovery

    monkeypatch.setattr(
        recovery, "app_headers", lambda *_: {"Authorization": "Bearer app"}
    )

    def provider(req):
        if req.url.path == "/app/installations/10":
            return (
                httpx.Response(404)
                if state == "missing"
                else httpx.Response(
                    200, json={"suspended_at": "date" if state == "suspended" else None}
                )
            )
        if req.method == "POST":
            return httpx.Response(201, json={"token": "install"})
        if state == "outage":
            return httpx.Response(503)
        if not req.url.params.get("page"):
            return httpx.Response(
                200,
                json={"repositories": [{"id": 12, "private": False}]},
                headers={
                    "Link": '<https://api.github.com/installation/repositories?page=2>; rel="next"'
                },
            )
        return httpx.Response(
            200,
            json={
                "repositories": []
                if state == "removed"
                else [{"id": 99, "private": state == "private"}]
            },
        )

    with httpx.Client(
        base_url="https://api.github.com", transport=httpx.MockTransport(provider)
    ) as client:
        if allowed is None:
            with pytest.raises(httpx.HTTPStatusError):
                recovery.installation_allows(client, "17", None, 10, 99)
        else:
            assert recovery.installation_allows(client, "17", None, 10, 99) is allowed


@pytest.mark.parametrize("failure", ["write", "delete"])
def test_ecs_holds_failed_group_while_another_stream_commits(monkeypatch, failure):
    from threading import Event
    from event_ledger import dispatcher

    messages = [
        {
            "MessageId": key,
            "Body": key,
            "ReceiptHandle": key,
            "Attributes": {"MessageGroupId": group},
        }
        for key, group in (("head", "a"), ("pause", "a"), ("other", "b"))
    ]
    writes, deletes = [], []

    class Queue:
        def receive_message(self, **kwargs):
            assert kwargs["MessageSystemAttributeNames"] == ["MessageGroupId"]
            return {"Messages": messages}

        def delete_message(self, *, QueueUrl, ReceiptHandle):
            if ReceiptHandle == "head" and failure == "delete":
                raise TimeoutError
            deletes.append(ReceiptHandle)

    def write(body, group):
        writes.append(body)
        if body == "head" and failure == "write":
            raise TimeoutError

    monkeypatch.setattr(dispatcher, "write_message", write)
    dispatcher.dispatch_batch(Queue(), "ingress.fifo", Event())
    assert writes == ["head", "other"] and deletes == ["other"]


def test_lambda_reports_unprocessed_tail_as_failed(monkeypatch):
    from event_ledger import writer

    attempts = []

    def write(body, group):
        attempts.append(body)
        if body == "head":
            raise TimeoutError

    monkeypatch.setattr(writer, "write_message", write)
    records = [
        {"messageId": key, "body": key, "attributes": {"MessageGroupId": group}}
        for key, group in (("head", "a"), ("later", "a"), ("other", "b"))
    ]
    assert writer.handler({"Records": records}, None) == {
        "batchItemFailures": [{"itemIdentifier": "head"}, {"itemIdentifier": "later"}]
    }
    assert attempts == ["head", "other"]


def test_fifo_identity_and_queue_policy(monkeypatch):
    from event_ledger.envelope import AccessCheck, Envelope
    from event_ledger.transport import QueueTransport, queue_url
    from event_ledger.writer import write_message

    requests = []

    class Queue:
        attributes = {"FifoQueue": "true"}

        def send_message(self, **kwargs):
            requests.append(kwargs)

        def get_queue_attributes(self, **kwargs):
            return {"Attributes": self.attributes}

    queue = Queue()
    sender = QueueTransport(queue, "test.fifo")
    event = Envelope(
        feed_id="feed",
        account_id="github:1",
        source_id="github:2",
        provider="github",
        delivery_id="a",
        event_type="pull_request",
        raw_payload="{}",
    )
    check = AccessCheck(
        feed_id=event.feed_id,
        account_id=event.account_id,
        source_id=event.source_id,
        grant_version=1,
        allowed=False,
    )
    for item in (
        event,
        event.model_copy(update={"raw_payload": "{ }"}),
        check,
        check,
        event.model_copy(update={"feed_id": "another"}),
        event.model_copy(update={"account_id": "github:3"}),
    ):
        sender.send(item)
    groups = [r["MessageGroupId"] for r in requests]
    dedup = [r["MessageDeduplicationId"] for r in requests]
    assert len(set(groups[:4])) == 1 and len(set(groups)) == 3
    assert dedup[0] == dedup[1] and dedup[2] == dedup[3] and len(set(dedup)) == 4
    with pytest.raises(ValueError, match="group"):
        write_message(requests[0]["MessageBody"], groups[-1])
    sender.check()
    for attrs in ({}, {"FifoQueue": "true", "RedrivePolicy": '{"maxReceiveCount":5}'}):
        queue.attributes = attrs
        with pytest.raises(ValueError, match="FIFO"):
            sender.check()
    monkeypatch.delenv("LEDGER_QUEUE_URL", raising=False)
    monkeypatch.setenv("SQS_QUEUE_URL", "standard")
    with pytest.raises(ValueError, match="FIFO"):
        queue_url()
