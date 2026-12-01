"""Signed GitHub App deliveries and authenticated replay for one public pilot repo."""

from __future__ import annotations

import hmac
import json
import os
import re
from datetime import datetime
from typing import Annotated
from uuid import UUID

from fastapi import FastAPI, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field, ValidationError
from starlette.concurrency import run_in_threadpool

from potpie_context_engine.adapters.github_webhook import verify_github_signature
from potpie_context_engine.ledger_service.store import Binding, Store


class MergedPR(BaseModel):
    id: Annotated[int, Field(strict=True, gt=0)]
    number: Annotated[int, Field(strict=True, gt=0)]
    merged_at: datetime


def configured_store():
    binding = Binding(
        os.environ["LEDGER_POT_ID"],
        "github:" + str(int(os.environ["GITHUB_INSTALLATION_ID"])),
        "github:" + str(int(os.environ["GITHUB_REPOSITORY_ID"])),
    )
    return binding, Store(os.environ["DATABASE_URL"], binding)


def create_app():
    binding, store = configured_store()
    return build_app(
        binding,
        store,
        os.environ["GITHUB_WEBHOOK_SECRET"],
        os.environ["LEDGER_READ_TOKEN"],
    )


def build_app(binding: Binding, store: Store, secret: str, token: str):
    if not secret.strip() or not token.isascii() or len(token) < 32:
        raise ValueError(
            "configure a webhook secret and a scoped random read token of at least 32 characters"
        )
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/healthz")
    def ready():
        store.status()
        return {"ready": True}

    @app.post("/webhooks/github", status_code=204)
    async def receive(request: Request):
        data = bytearray()
        async for chunk in request.stream():
            if len(data) + len(chunk) > 2 * 1024 * 1024:
                raise HTTPException(413, "delivery exceeds pilot limit")
            data.extend(chunk)
        if not verify_github_signature(
            bytes(data), request.headers.get("x-hub-signature-256"), secret
        ):
            raise HTTPException(401, "invalid signature")
        try:
            body = json.loads(data)
        except (UnicodeDecodeError, ValueError) as exc:
            raise HTTPException(400, "invalid JSON") from exc
        if not isinstance(body, dict):
            raise HTTPException(400, "expected an event object")
        installation = body.get("installation") or {}
        if (
            not isinstance(installation, dict)
            or f"github:{installation.get('id')}" != binding.account
        ):
            return Response(status_code=204)
        kind = request.headers.get("x-github-event")
        action = body.get("action")
        repo = body.get("repository") or {}
        if not isinstance(repo, dict):
            raise HTTPException(400, "invalid repository")
        removed = body.get("repositories_removed") or []
        if not isinstance(removed, list):
            raise HTTPException(400, "invalid removal event")
        installation_revoked = kind == "installation" and action in {
            "deleted",
            "suspend",
        }
        repo_removed = (
            kind == "installation_repositories"
            and action == "removed"
            and any(
                isinstance(r, dict) and f"github:{r.get('id')}" == binding.source
                for r in removed
            )
        )
        restricted = repo.get("visibility", "public") != "public"
        repo_revoked = f"github:{repo.get('id')}" == binding.source and (
            restricted
            or repo.get("private") is True
            or (
                kind == "repository"
                and action in {"deleted", "privatized", "transferred"}
            )
        )
        if installation_revoked or repo_removed or repo_revoked:
            await run_in_threadpool(store.revoke)
            return Response(status_code=204)
        if (
            kind != "pull_request"
            or action != "closed"
            or f"github:{repo.get('id')}" != binding.source
            or restricted
            or repo.get("private") is not False
        ):
            return Response(status_code=204)
        raw_pr = body.get("pull_request")
        if not isinstance(raw_pr, dict):
            raise HTTPException(400, "missing pull request")
        if raw_pr.get("merged") is not True:
            return Response(status_code=204)
        try:
            pr = MergedPR.model_validate(raw_pr)
            delivery = UUID(request.headers.get("x-github-delivery", ""))
            name = repo["full_name"]
            if (
                not isinstance(name, str)
                or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", name)
                or pr.merged_at.tzinfo is None
            ):
                raise ValueError("invalid repository or timestamp")
        except (KeyError, ValueError, ValidationError) as exc:
            raise HTTPException(422, "invalid merge fields or delivery ID") from exc
        event = {
            "event_id": f"{binding.source}:pr:{pr.id}:merge",
            "kind": "pr.merged",
            "provider": "github",
            "source_id": binding.source,
            "occurred_at": pr.merged_at.isoformat(),
            "payload": {
                "repository": name,
                "pr_id": pr.id,
                "number": pr.number,
                "citation": f"https://github.com/{name}/pull/{pr.number}",
            },
        }
        await run_in_threadpool(store.capture, str(delivery), event)
        return Response(status_code=204)

    @app.get("/v1/bindings/{pot}/streams/{source}/events")
    def page(
        pot: str,
        source: str,
        request: Request,
        after: Annotated[int, Query(ge=0, le=2**63 - 1)] = 0,
        limit: Annotated[int, Query(ge=1, le=200)] = 100,
    ):
        auth = request.headers.get("authorization", "").encode()
        if not hmac.compare_digest(auth, f"Bearer {token}".encode()):
            raise HTTPException(401, "invalid reader credential")
        if (pot, source) != (binding.pot, binding.source):
            raise HTTPException(403, "unbound stream")
        try:
            result = store.page(after, limit)
        except PermissionError as exc:
            raise HTTPException(403, "binding revoked") from exc
        except ValueError as exc:
            raise HTTPException(409, "cursor outside feed") from exc
        return result

    return app
