"""Provider-independent feed discovery, authorization and cursor replay."""

import hashlib
import hmac
import json
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query, Request

from event_ledger.envelope import CursorExpired, ReplayGap


def build_app(
    binding, store, token, *, other_stores=(), queue_check=None, lifespan=None
):
    stores = {binding: store, **dict(other_stores)}
    if token is not None and len(stores) > 1:
        raise ValueError("multiple streams require scoped reader grants")
    if token is not None and (not token.isascii() or len(token) < 32):
        raise ValueError(
            "configure a scoped random read token of at least 32 characters"
        )
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)

    def authenticate(request):
        scheme, _, value = request.headers.get("authorization", "").partition(" ")
        if scheme.lower() != "bearer" or not value.isascii() or len(value) < 32:
            raise HTTPException(401, "invalid reader credential")
        if token is not None:
            if hmac.compare_digest(value, token):
                return binding
        else:
            allowed = store.reader_binding(hashlib.sha256(value.encode()).digest())
            if allowed in stores:
                return allowed
        raise HTTPException(401, "invalid reader credential")

    def authorize(feed_id, source, request):
        allowed = authenticate(request)
        if (feed_id, source) != (allowed.feed_id, allowed.source):
            raise HTTPException(403, "unbound stream")
        return allowed

    @app.get("/livez")
    def live():
        return {"live": True}

    @app.get("/healthz")
    @app.get("/healthz/capture")
    def ready():
        try:
            if queue_check is None:
                raise RuntimeError("queue check unavailable")
            queue_check()
        except Exception:
            raise HTTPException(503, "capture unavailable") from None
        return {"ready": True}

    @app.get("/healthz/replay")
    def replay_ready():
        try:
            store.status()
        except Exception:
            raise HTTPException(503, "replay unavailable") from None
        return {"ready": True}

    @app.get("/v1/feeds")
    def feeds(request: Request):
        allowed = authenticate(request)
        return {
            "feeds": [{"feed_id": allowed.feed_id, "source_id": allowed.source}]
            if stores[allowed].status()
            else []
        }

    @app.get("/v1/feeds/{feed_id}/streams/{source}/status")
    @app.get("/v1/bindings/{feed_id}/streams/{source}/status")
    def status(feed_id: str, source: str, request: Request):
        selected = authorize(feed_id, source, request)
        try:
            return {"captured_position": stores[selected].captured_position()}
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
        after_instance: Annotated[str | None, Query(max_length=64)] = None,
    ):
        selected = authorize(feed_id, source, request)
        try:
            if after_instance is None:
                return stores[selected].page(after, limit)
            identity = json.dumps(
                [selected.feed_id, selected.account, selected.source]
            ).encode()
            instance = hashlib.sha256(identity).hexdigest()
            if after_instance != instance and (after_instance or after):
                if not stores[selected].status():
                    raise PermissionError("inactive binding")
                raise HTTPException(
                    409, {"code": "stream_changed", "stream_instance": instance}
                )
            result = stores[selected].page(after, limit)
            return {**result, "stream_instance": instance}
        except PermissionError as exc:
            raise HTTPException(403, "binding revoked") from exc
        except CursorExpired as exc:
            detail = {"code": "cursor_expired", "earliest_cursor": str(exc.floor)}
            if after_instance is not None:
                detail["stream_instance"] = instance
            raise HTTPException(410, detail) from exc
        except ReplayGap as exc:
            raise HTTPException(503, "ledger replay is incomplete") from exc
        except ValueError as exc:
            raise HTTPException(409, "cursor outside feed") from exc

    return app
