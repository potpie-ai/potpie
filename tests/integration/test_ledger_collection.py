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


@pytest.mark.parametrize("override", [None, "override-queue"])
def test_receiver_and_dispatcher_use_the_same_queue(monkeypatch, override):
    pytest.importorskip("botocore")
    from event_ledger import dispatcher, transport

    monkeypatch.setenv("SQS_QUEUE_URL", "managed-queue")
    monkeypatch.delenv("LEDGER_QUEUE_URL", raising=False)
    if override:
        monkeypatch.setenv("LEDGER_QUEUE_URL", override)
    monkeypatch.setattr(transport, "aws_client", lambda *a, **kw: None)
    monkeypatch.setattr(dispatcher, "aws_client", lambda *a, **kw: None)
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
        == [override or "managed-queue"]
    )


def test_managed_queue_and_bucket_require_explicit_overflow_opt_in(monkeypatch):
    from event_ledger import transport

    monkeypatch.setattr(transport, "aws_client", lambda service: service)
    for key in ("LEDGER_QUEUE_URL", "LEDGER_OVERFLOW_BUCKET", "LEDGER_ENABLE_OVERFLOW"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("SQS_QUEUE_URL", "managed-queue")
    monkeypatch.setenv("PAYLOAD_S3_BUCKET", "available-bucket")
    default = transport.QueueTransport.from_env()
    assert default.url == "managed-queue"
    assert default.bucket is None and default.s3 is None
    monkeypatch.setenv("LEDGER_ENABLE_OVERFLOW", "true")
    assert transport.QueueTransport.from_env().bucket == "available-bucket"
    monkeypatch.setenv("LEDGER_OVERFLOW_BUCKET", "existing-stack-bucket")
    assert transport.overflow_bucket() == "existing-stack-bucket"
