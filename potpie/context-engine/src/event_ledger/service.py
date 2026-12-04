"""Compose ingress and replay on the existing ECS task."""

import os
from event_ledger.app import build_app
from event_ledger.store import Binding, Store
from event_ledger.receiver import github_routes
from event_ledger.transport import QueueTransport


def configured_store():
    binding = Binding(
        os.environ["LEDGER_FEED_ID"],
        os.environ["LEDGER_ACCOUNT_ID"],
        os.environ["LEDGER_SOURCE_ID"],
    )
    return binding, Store(os.environ["DATABASE_URL"], binding)


def create_app():

    binding, store = configured_store()
    app = build_app(binding, store, os.environ["LEDGER_READ_TOKEN"])
    app.include_router(
        github_routes(
            binding, os.environ["GITHUB_WEBHOOK_SECRET"], QueueTransport.from_env().send
        )
    )
    return app
