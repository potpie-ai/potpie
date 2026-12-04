"""Provider-independent feed discovery, authorization and cursor replay."""

import hashlib
import hmac
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query, Request


def build_app(binding, store, token):
    if token is not None and (not token.isascii() or len(token) < 32):
        raise ValueError(
            "configure a scoped random read token of at least 32 characters"
        )
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    def authenticate(request):
        scheme, _, value = request.headers.get("authorization", "").partition(" ")
        if scheme.lower() != "bearer" or not value.isascii() or len(value) < 32:
            raise HTTPException(401, "invalid reader credential")
        allowed = (
            hmac.compare_digest(value, token)
            if token is not None
            else store.allows_reader(hashlib.sha256(value.encode()).digest())
        )
        if not allowed:
            raise HTTPException(401, "invalid reader credential")

    def authorize(feed_id, source, request):
        authenticate(request)
        if (feed_id, source) != (binding.feed_id, binding.source):
            raise HTTPException(403, "unbound stream")

    @app.get("/healthz")
    def ready():
        # Webhook acceptance depends on the queue. Database outages must not eject ingress.
        return {"ready": True}

    @app.get("/v1/feeds")
    def feeds(request: Request):
        authenticate(request)
        return {
            "feeds": [{"feed_id": binding.feed_id, "source_id": binding.source}]
            if store.status()
            else []
        }

    @app.get("/v1/feeds/{feed_id}/streams/{source}/status")
    @app.get("/v1/bindings/{feed_id}/streams/{source}/status")
    def status(feed_id: str, source: str, request: Request):
        authorize(feed_id, source, request)
        try:
            return {"captured_position": store.captured_position()}
        except PermissionError as exc:
            raise HTTPException(403, "binding revoked") from exc

    @app.get("/v1/feeds/{feed_id}/streams/{source}/events")
    @app.get("/v1/bindings/{feed_id}/streams/{source}/events")
    def page(
        feed_id: str,
        source: str,
        request: Request,
        after: Annotated[int, Query(ge=0, le=2**63 - 1)] = 0,
        limit: Annotated[int, Query(ge=1, le=200)] = 100,
    ):
        authorize(feed_id, source, request)
        try:
            return store.page(after, limit)
        except PermissionError as exc:
            raise HTTPException(403, "binding revoked") from exc
        except ValueError as exc:
            raise HTTPException(409, "cursor outside feed") from exc

    return app
