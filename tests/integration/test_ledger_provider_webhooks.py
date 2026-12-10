"""Provider contract fixtures. The separate transport probe exercises HTTPS, SQS and PostgreSQL."""

# ruff: noqa: S101
import hashlib
import hmac
import json
import secrets
import time
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from event_ledger.provider_webhooks import linear_routes, slack_routes
from event_ledger.store import Binding


@pytest.fixture
def callbacks():
    key = secrets.token_hex(32)
    records = []
    app = FastAPI()

    def send(envelope):
        if "outage" in envelope.raw_payload:
            raise TimeoutError
        records.append(envelope)

    app.include_router(slack_routes(Binding("f", "slack:T", "slack:C"), "A", key, send))
    app.include_router(
        linear_routes(Binding("f", "linear:org", "linear:team"), key, send)
    )
    client = TestClient(app)

    def post(name, body, *, age=0, signing_key=key, delivery=None, malformed=None):
        now = int(time.time()) - age
        if name == "linear":
            body = {**body, "webhookTimestamp": now * 1000}
        raw = (
            malformed if malformed is not None else json.dumps(body, indent=2).encode()
        )
        prefix = f"v0:{now}:".encode() if name == "slack" else b""
        sig = hmac.new(signing_key.encode(), prefix + raw, hashlib.sha256).hexdigest()
        headers = (
            {"x-slack-request-timestamp": str(now), "x-slack-signature": "v0=" + sig}
            if name == "slack"
            else {"linear-delivery": delivery or str(uuid4()), "linear-signature": sig}
        )
        return client.post("/webhooks/" + name, content=raw, headers=headers)

    return post, records


SLACK = {
    "type": "event_callback",
    "api_app_id": "A",
    "team_id": "T",
    "event_id": "Ev1",
    "event": {"type": "message", "channel": "C", "text": "A test message"},
}
LINEAR = {
    "organizationId": "org",
    "type": "Issue",
    "action": "update",
    "data": {"teamId": "team", "id": "issue"},
}


@pytest.mark.parametrize(
    ("name", "body", "age"), [("slack", SLACK, 310), ("linear", LINEAR, 65)]
)
def test_admission(callbacks, name, body, age):
    post, records = callbacks
    for signed_age in (age, -age):
        assert post(name, body, age=signed_age).status_code == 401
    assert post(name, body, signing_key="unrelated").status_code == 401
    assert post(name, body, malformed=b"[").status_code == 400
    assert post(name, {**body, "probe": "outage"}).status_code == 503
    assert not records


def test_slack_challenge_scope_and_secret_removal(callbacks):
    post, records = callbacks
    challenge = {"type": "url_verification", "challenge": "reply"}
    assert post("slack", challenge, signing_key="unrelated").status_code == 401
    assert post("slack", challenge).json() == {"challenge": "reply"}
    for attrs in (
        {"team_id": "other"},
        {"api_app_id": "other"},
        {"event": {"type": "message", "channel": "elsewhere"}},
    ):
        assert post("slack", {**SLACK, **attrs}).status_code == 200
    assert post("slack", {**SLACK, "event_id": None}).status_code == 400
    assert records == []
    assert post("slack", {**SLACK, "token": "deprecated-proof"}).status_code == 200
    assert json.loads(records[0].raw_payload) == SLACK
    assert post("slack", SLACK).status_code == 200
    assert records[0].event_id == records[1].event_id
    assert records[1].raw_payload == json.dumps(SLACK, indent=2)
    assert (
        post(
            "slack", {**SLACK, "event_id": "Ev2", "event": {"type": "app_uninstalled"}}
        ).status_code
        == 200
    )
    assert (records[-1].access, records[-1].raw_payload) == ("revoke", "{}")


def test_linear_signed_scope_and_delivery_identity(callbacks):
    post, records = callbacks
    for attrs in (
        {"organizationId": "elsewhere"},
        {"data": {"teamId": "other"}},
        {"data": {}},
        {"type": "Comment"},
    ):
        assert post("linear", {**LINEAR, **attrs}).status_code == 200
    assert post("linear", LINEAR, delivery="missing").status_code == 400
    assert records == []
    ident = str(uuid4())
    for action in ("create", "update", "remove"):
        assert (
            post("linear", {**LINEAR, "action": action}, delivery=ident).status_code
            == 200
        )
        assert records[-1].delivery_id == ident
        assert records[-1].event_type == "Issue." + action


def test_offline_follower_resumes_each_provider_from_its_own_journal(
    callbacks, tmp_path
):
    from contextlib import closing
    from potpie.runtime.ledger_follow import journal_cursor, open_journal, publish_page

    post, records = callbacks
    identifiers = [str(uuid4()) for _ in range(2)]
    for ident in identifiers:
        assert post("slack", {**SLACK, "event_id": ident}).status_code == 200
        assert post("linear", LINEAR, delivery=ident).status_code == 200

    for provider in ("slack", "linear"):
        events = [e for e in records if e.provider == provider]
        path = tmp_path / (provider + ".sqlite3")
        for index, event in enumerate(events):
            with closing(open_journal(path)) as db:
                cursor = journal_cursor(db)
                assert cursor == str(index)
                page = {
                    "events": [event.feed_record()],
                    "next_cursor": str(index + 1),
                    "has_more": index == 0,
                }
                count, more = publish_page(
                    db,
                    page,
                    cursor,
                    event.source_id,
                    pytest.fail,
                    pytest.fail,
                    feed_id="f",
                )
                assert (count, more) == (0, index == 0)
        with closing(open_journal(path)) as db:
            assert journal_cursor(db) == "2"
            assert db.execute("SELECT count(*), sum(routed) FROM inbox").fetchone() == (
                2,
                2,
            )
            assert db.execute("SELECT count(*) FROM work").fetchone()[0] == 0


def test_linear_organizations_have_independent_signing_keys():
    bindings = [
        Binding("one", "linear:a", "linear:team"),
        Binding("two", "linear:b", "linear:team"),
    ]
    keys = {b.account: secrets.token_hex(32) for b in bindings}
    records = []
    with pytest.raises(ValueError, match="separate"):
        linear_routes(bindings, secrets.token_hex(32), records.append)
    app = FastAPI()
    app.include_router(linear_routes(bindings, keys, records.append))
    with TestClient(app) as client:
        raw = json.dumps(
            {
                **LINEAR,
                "organizationId": "b",
                "webhookTimestamp": int(time.time() * 1000),
            }
        ).encode()
        for account, expected in [("linear:a", 401), ("linear:b", 200)]:
            signature = hmac.new(
                keys[account].encode(), raw, hashlib.sha256
            ).hexdigest()
            assert (
                client.post(
                    "/webhooks/linear",
                    content=raw,
                    headers={
                        "linear-signature": signature,
                        "linear-delivery": str(uuid4()),
                    },
                ).status_code
                == expected
            )
        assert [e.feed_id for e in records] == ["two"]
