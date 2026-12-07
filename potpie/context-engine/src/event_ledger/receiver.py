"""Bounded webhook ingress, queue acknowledgement and the GitHub adapter."""

import json
import logging
from uuid import UUID

from fastapi import APIRouter, HTTPException, Request, Response
from starlette.concurrency import run_in_threadpool

from event_ledger.bindings import Routes
from event_ledger.github_signature import verify_github_signature
from event_ledger.envelope import Envelope
from event_ledger.transport import RAW_LIMIT, PayloadTooLarge


async def request_body(request):
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > RAW_LIMIT:
            raise HTTPException(413, "webhook exceeds provider size limit")
        data.extend(chunk)
    return data


async def enqueue(send, envelope):
    try:
        await run_in_threadpool(send, envelope)
    except PayloadTooLarge as exc:
        logging.getLogger(__name__).warning("ledger_payload_too_large_for_queue")
        raise HTTPException(
            413, "delivery exceeds configured queue transport limit"
        ) from exc
    except Exception:
        logging.getLogger(__name__).error("ledger_enqueue_failed")
        # Never include a provider body, signing header or AWS exception in a response.
        raise HTTPException(503, "queue temporarily unavailable") from None


def github_routes(bindings, secret, send):
    routes = Routes(bindings)
    if not secret.strip():
        raise ValueError("a webhook signing secret is required")
    router = APIRouter()

    @router.post("/webhooks/github", status_code=204)
    async def receive(request: Request):
        data = await request_body(request)
        if not verify_github_signature(
            data, request.headers.get("x-hub-signature-256"), secret
        ):
            raise HTTPException(401, "invalid signature")
        try:
            raw = data.decode("utf-8")
            del data
            body = json.loads(raw)
            if not isinstance(body, dict):
                raise ValueError
            delivery = str(UUID(request.headers.get("x-github-delivery", "")))
            kind = request.headers["x-github-event"]
            if not kind.strip():
                raise ValueError
        except (KeyError, ValueError) as exc:
            raise HTTPException(400, "invalid delivery metadata or JSON") from exc
        installation = body.get("installation") or {}
        if not isinstance(installation, dict):
            raise HTTPException(400, "invalid installation")
        account = f"github:{installation.get('id')}"
        repo = body.get("repository") or {}
        if not isinstance(repo, dict):
            raise HTTPException(400, "invalid repository")
        action = body.get("action")
        if kind == "installation" and action in ("deleted", "suspend"):
            targets, revoke = routes.account(account), True
        elif kind == "installation_repositories" and action == "removed":
            removed = body.get("repositories_removed")
            if not isinstance(removed, list) or not all(
                isinstance(r, dict) for r in removed
            ):
                raise HTTPException(400, "invalid removed repositories")
            targets = {
                b
                for r in removed
                for b in routes.match(account, f"github:{r.get('id')}")
            }
            revoke = True
        else:
            targets = routes.match(account, f"github:{repo.get('id')}")
            revoke = kind == "repository" and action in (
                "privatized",
                "transferred",
                "deleted",
            )
            if not revoke and (
                repo.get("private") is not False
                or repo.get("visibility", "public") != "public"
            ):
                # Ordinary private activity is outside the capture contract.
                return Response(status_code=204)
        del body
        for binding in targets:
            await enqueue(
                send,
                Envelope(
                    feed_id=binding.feed_id,
                    account_id=binding.account,
                    source_id=binding.source,
                    provider="github",
                    delivery_id=delivery,
                    event_type=kind,
                    raw_payload=raw,
                    access="revoke" if revoke else "event",
                ),
            )
        return Response(status_code=204)

    return router
