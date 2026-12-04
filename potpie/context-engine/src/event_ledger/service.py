"""Compose the configured provider routes and shared replay API on one ECS task."""

import os

from event_ledger.app import build_app
from event_ledger.managed import github_id, setting
from event_ledger.provider_webhooks import linear_routes, slack_routes
from event_ledger.receiver import github_routes
from event_ledger.store import Binding, Store
from event_ledger.transport import QueueTransport
from event_ledger.writer import runtime_dsn


def enabled_providers():
    names = tuple(n.strip() for n in os.getenv("LEDGER_PROVIDERS", "github").split(","))
    if len(set(names)) != len(names) or set(names) - {"github", "linear", "slack"}:
        raise ValueError("unknown or repeated ledger provider")
    return names


def configured_store(dsn=None, *, name="github"):
    if name == "github":
        binding = Binding(
            setting("LEDGER_FEED_ID", "feed_id"),
            github_id("LEDGER_ACCOUNT_ID", "installation_id"),
            github_id("LEDGER_SOURCE_ID", "repository_id"),
        )
    else:
        if name == "slack":
            account, source = "workspace_id", "channel_id"
        elif name == "linear":
            account, source = "organization_id", "team_id"
        else:
            raise ValueError("unknown ledger provider")

        def field(key):
            return setting(f"{name}_{key}".upper(), key, name)

        binding = Binding(
            field("feed_id"), f"{name}:{field(account)}", f"{name}:{field(source)}"
        )
    return binding, Store(dsn or runtime_dsn(), binding)


def create_app():
    providers = enabled_providers()
    mode = os.environ.get("LEDGER_READER_AUTH", "pilot")
    if mode not in {"pilot", "grants"} or (len(providers) > 1 and mode != "grants"):
        raise ValueError("enable scoped reader grants for multiple provider streams")
    stores = [configured_store(name=name) for name in providers]
    token = (
        setting("LEDGER_READ_TOKEN", "read_token", providers[0])
        if mode == "pilot"
        else None
    )
    app = build_app(*stores[0], token, other_stores=stores[1:])
    send = QueueTransport.from_env().send
    for name, (binding, _) in zip(providers, stores, strict=True):
        if name == "github":
            router = github_routes(
                binding, setting("GITHUB_WEBHOOK_SECRET", "webhook_secret"), send
            )
        elif name == "slack":
            router = slack_routes(
                binding,
                setting("SLACK_APP_ID", "app_id", name),
                setting("SLACK_SIGNING_SECRET", "signing_secret", name),
                send,
            )
        else:
            router = linear_routes(
                binding, setting("LINEAR_SIGNING_SECRET", "signing_secret", name), send
            )
        app.include_router(router)
    return app
