"""Running receivers must observe scope removal without contacting the database."""

# ruff: noqa: S101 -- pytest assertions.
import hashlib
import hmac
import json
import os
from time import time
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient


@pytest.mark.parametrize("backend", ["directory", "s3"])
def test_signed_callbacks_after_stop_never_enter_fifo(backend, monkeypatch, tmp_path):
    endpoint = os.getenv("POTPIE_TEST_SQS_ENDPOINT")
    if not endpoint:
        pytest.skip("requires disposable SQS and S3 emulator")
    import boto3
    from event_ledger import admin, service
    from event_ledger.registry import configured_registry, registration_id

    for key, value in {
        "AWS_ENDPOINT_URL": endpoint,
        "AWS_DEFAULT_REGION": "us-east-1",
        "AWS_ACCESS_KEY_ID": "testing",
        "AWS_SECRET_ACCESS_KEY": "testing",
        "LEDGER_READER_AUTH": "grants",
        "LEDGER_PROVIDERS": "slack",
        "SLACK_APP_ID": "A123",
        "SLACK_SIGNING_SECRET": uuid4().hex,
        "DATABASE_URL": "host=127.0.0.1 port=1 dbname=unavailable",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("DATABASE_SECRET_ARN", raising=False)
    monkeypatch.delenv("LEDGER_QUEUE_URL", raising=False)
    monkeypatch.delenv("LEDGER_REGISTRY_BUCKET", raising=False)
    monkeypatch.delenv("LEDGER_REGISTRY_DIR", raising=False)
    monkeypatch.setattr(service, "runtime_dsn", lambda: os.environ["DATABASE_URL"])
    queue = boto3.client("sqs")
    url = queue.create_queue(
        QueueName=uuid4().hex + ".fifo", Attributes={"FifoQueue": "true"}
    )["QueueUrl"]
    monkeypatch.setenv("SQS_QUEUE_URL", url)
    s3 = boto3.client("s3")
    bucket = "registry-" + uuid4().hex
    s3.create_bucket(Bucket=bucket)
    monkeypatch.setenv("LEDGER_OVERFLOW_BUCKET", bucket)
    if backend == "s3":
        monkeypatch.setenv("LEDGER_REGISTRY_BUCKET", bucket)
    else:
        monkeypatch.setenv("LEDGER_REGISTRY_DIR", str(tmp_path))
    feeds = {
        channel: {
            "feed_id": "team",
            "account_id": "slack:T",
            "source_id": "slack:" + channel,
        }
        for channel in ("C1", "C2")
    }
    monkeypatch.setenv("SLACK_BINDINGS", json.dumps(list(feeds.values())))
    registry = configured_registry()

    def key(channel):
        return registration_id("team", "slack:T", "slack:" + channel)

    def send(client, channel):
        now = str(int(time()))
        raw = json.dumps(
            {
                "type": "event_callback",
                "team_id": "T",
                "api_app_id": "A123",
                "event_id": uuid4().hex,
                "event": {"type": "message", "channel": channel, "text": "fixture"},
            }
        ).encode()
        signature = hmac.new(
            os.environ["SLACK_SIGNING_SECRET"].encode(),
            b"v0:" + now.encode() + b":" + raw,
            hashlib.sha256,
        ).hexdigest()
        return client.post(
            "/webhooks/slack",
            content=raw,
            headers={
                "X-Slack-Request-Timestamp": now,
                "X-Slack-Signature": "v0=" + signature,
            },
        ).status_code

    def queued():
        messages = []
        while batch := queue.receive_message(QueueUrl=url, MaxNumberOfMessages=10).get(
            "Messages"
        ):
            for item in batch:
                messages.append(json.loads(item["Body"])["source_id"])
                queue.delete_message(QueueUrl=url, ReceiptHandle=item["ReceiptHandle"])
        return messages

    try:
        registry.write(key("C1"), stop=False)
        flags = ["--feed", "team", "--account", "slack:T", "--source", "slack:C1"]
        with (
            TestClient(service.create_app()) as one,
            TestClient(service.create_app()) as two,
        ):
            assert one.get("/healthz/capture").status_code == 503
            assert send(two, "C2") == 503 and queued() == []
            registry.write(key("C2"), stop=False)
            assert two.get("/healthz/capture").status_code == 200
            assert send(one, "C1") == 200 and queued() == ["slack:C1"]
            admin.main(["stop-capture", *flags])
            registry.write(
                key("C1"), stop=False
            )  # Repeated provisioning cannot undo the stop.
            with TestClient(service.create_app()) as restarted:
                for client in (one, two, restarted):
                    assert send(client, "C1") == 200
                    assert send(client, "C2") == 200
                    assert queued() == ["slack:C2"]
            assert not registry.enabled(key("C1"))
            assert one.get("/healthz/capture").status_code == 200
            assert one.get("/healthz/replay").status_code == 503
        assert not s3.list_objects_v2(Bucket=bucket, Prefix="overflow/").get("Contents")
    finally:
        queue.delete_queue(QueueUrl=url)
        for obj in s3.list_objects_v2(Bucket=bucket).get("Contents", []):
            s3.delete_object(Bucket=bucket, Key=obj["Key"])
        s3.delete_bucket(Bucket=bucket)


def test_collector_skips_removed_source_and_checks_its_neighbor(tmp_path, monkeypatch):
    import sys
    from event_ledger import __main__ as cli, recovery, writer
    from event_ledger.bindings import Binding
    from event_ledger.registry import configured_registry, registration_id
    from event_ledger.transport import QueueTransport

    stopped, active = [
        Binding("f", "github:1", "github:" + repo) for repo in ("1", "2")
    ]
    monkeypatch.delenv("LEDGER_REGISTRY_BUCKET", raising=False)
    monkeypatch.setenv("LEDGER_REGISTRY_DIR", str(tmp_path))
    registry = configured_registry()
    for binding in (stopped, active):
        registry.write(
            registration_id(binding.feed_id, binding.account, binding.source),
            stop=binding == stopped,
        )
    seen = []
    monkeypatch.setattr(sys, "argv", ["event-ledger", "collector"])
    monkeypatch.setattr(cli, "enabled_providers", lambda: ["github"])
    monkeypatch.setattr(cli, "bindings_for", lambda _: [stopped, active])
    monkeypatch.setattr(cli, "setting", lambda *_: "fixture")
    monkeypatch.setattr(
        QueueTransport, "from_env", lambda: QueueTransport(None, "fixture.fifo")
    )
    monkeypatch.setattr(writer, "runtime_dsn", lambda: "dbname=unused")
    monkeypatch.setattr(recovery, "run", lambda binding, *_: seen.append(binding))
    cli.main()
    assert seen == [active]
