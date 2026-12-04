"""Compose ingress and replay on the existing ECS task."""

import os

from event_ledger.app import build_app
from event_ledger.managed import github_id, setting
from event_ledger.store import Binding, Store
from event_ledger.receiver import github_routes
from event_ledger.transport import QueueTransport
from event_ledger.writer import runtime_dsn


def configured_store(dsn=None):
    binding = Binding(
        setting("LEDGER_FEED_ID", "feed_id"),
        github_id("LEDGER_ACCOUNT_ID", "installation_id"),
        github_id("LEDGER_SOURCE_ID", "repository_id"),
    )
    return binding, Store(dsn or runtime_dsn(), binding)


def create_app():
    binding, store = configured_store()
    mode = os.environ.get("LEDGER_READER_AUTH", "pilot")
    if mode not in {"pilot", "grants"}:
        raise ValueError("unknown ledger reader authentication mode")
    token = setting("LEDGER_READ_TOKEN", "read_token") if mode == "pilot" else None
    app = build_app(binding, store, token)
    app.include_router(
        github_routes(
            binding,
            setting("GITHUB_WEBHOOK_SECRET", "webhook_secret"),
            QueueTransport.from_env().send,
        )
    )
    return app
