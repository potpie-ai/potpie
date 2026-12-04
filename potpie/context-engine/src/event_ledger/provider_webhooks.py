"""Signed Slack Events callbacks and Linear Issue webhooks for explicitly bound sources."""

import hashlib
import hmac
import json
import time
from uuid import UUID

from fastapi import APIRouter, HTTPException, Request, Response

from event_ledger.envelope import Envelope
from event_ledger.receiver import enqueue, request_body


def payload(data):
    try:
        raw = data.decode("utf-8")
        body = json.loads(raw)
        if not isinstance(body, dict):
            raise ValueError
        return raw, body
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise HTTPException(400, "invalid webhook JSON") from exc


def signature(secret, data, supplied, prefix=b""):
    digest = hmac.new(secret.encode(), digestmod=hashlib.sha256)
    digest.update(prefix)
    digest.update(data)
    if not hmac.compare_digest(digest.hexdigest().encode(), supplied.encode()):
        raise HTTPException(401, "invalid signature")


def delivery(binding, provider, delivery_id, kind, raw, *, revoke=False):
    return Envelope(
        feed_id=binding.feed_id,
        account_id=binding.account,
        source_id=binding.source,
        provider=provider,
        delivery_id=delivery_id,
        event_type=kind,
        raw_payload=raw,
        access="revoke" if revoke else "event",
    )


def slack_routes(binding, app_id, secret, send):
    router = APIRouter()

    @router.post("/webhooks/slack")
    async def receive(request: Request):
        data = await request_body(request)
        stamp = request.headers.get("x-slack-request-timestamp", "")
        supplied = request.headers.get("x-slack-signature", "")
        if (
            not stamp.isascii()
            or not stamp.isdigit()
            or len(stamp) > 12
            or abs(time.time() - int(stamp)) > 300
            or not supplied.startswith("v0=")
        ):
            raise HTTPException(401, "invalid Slack signature or timestamp")
        signature(secret, data, supplied[3:], b"v0:" + stamp.encode() + b":")
        raw, body = payload(data)
        if body.get("type") == "url_verification":
            if not isinstance(body.get("challenge"), str) or not body["challenge"]:
                raise HTTPException(400, "missing challenge")
            return {"challenge": body["challenge"]}
        if (
            body.get("type") != "event_callback"
            or body.get("api_app_id") != app_id
            or f"slack:{body.get('team_id')}" != binding.account
        ):
            return Response(status_code=200)
        event = body.get("event")
        event_id = body.get("event_id")
        if not isinstance(event, dict) or not isinstance(event_id, str) or not event_id:
            raise HTTPException(400, "invalid event callback")
        kind = event.get("type")
        if not isinstance(kind, str) or not kind:
            raise HTTPException(400, "missing event type")
        revoke = kind == "app_uninstalled"
        if not revoke and f"slack:{event.get('channel')}" != binding.source:
            return Response(status_code=200)
        if "token" in body:
            # Slack may include its deprecated verification credential in the signed body.
            del body["token"]
            raw = json.dumps(body, ensure_ascii=False, separators=(",", ":"))
        await enqueue(
            send, delivery(binding, "slack", event_id, kind, raw, revoke=revoke)
        )
        return Response(status_code=200)

    return router


def linear_routes(binding, secret, send):
    router = APIRouter()

    @router.post("/webhooks/linear")
    async def receive(request: Request):
        data = await request_body(request)
        signature(secret, data, request.headers.get("linear-signature", ""))
        raw, body = payload(data)
        stamp = body.get("webhookTimestamp")
        if type(stamp) is not int or abs(int(time.time() * 1000) - stamp) > 60_000:
            raise HTTPException(401, "invalid Linear timestamp")
        if (
            f"linear:{body.get('organizationId')}" != binding.account
            or body.get("type") != "Issue"
            or body.get("action") not in ("create", "update", "remove")
        ):
            return Response(status_code=200)
        issue = body.get("data")
        if not isinstance(issue, dict):
            raise HTTPException(400, "invalid issue")
        if f"linear:{issue.get('teamId')}" != binding.source:
            return Response(status_code=200)
        try:
            identifier = UUID(request.headers.get("linear-delivery", ""))
            if identifier.version != 4:
                raise ValueError
        except ValueError as exc:
            raise HTTPException(400, "invalid delivery identifier") from exc
        await enqueue(
            send,
            delivery(
                binding, "linear", str(identifier), "Issue." + body["action"], raw
            ),
        )
        return Response(status_code=200)

    return router
