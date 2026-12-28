"""Compose the configured provider routes and shared replay API on one ECS task."""

import json
import os
import re
from contextlib import asynccontextmanager

from event_ledger.app import build_app
from event_ledger.managed import github_id, provider, setting
from event_ledger.provider_webhooks import linear_routes, slack_routes
from event_ledger.receiver import github_routes
from event_ledger.registry import configured_registry, registration_id
from event_ledger.store import Binding, Store, connection_pool
from event_ledger.transport import QueueTransport
from event_ledger.writer import runtime_dsn


def enabled_providers():
    names = tuple(n.strip() for n in os.getenv("LEDGER_PROVIDERS", "github").split(","))
    if len(set(names)) != len(names) or set(names) - {"github", "linear", "slack"}:
        raise ValueError("unknown or repeated ledger provider")
    return names


def bindings_for(name):
    # Identity fields are operator configuration. A signed webhook can select only a registered source.
    raw = os.getenv(f"{name.upper()}_BINDINGS")
    rows = None
    if raw:
        rows = json.loads(raw)
    elif os.getenv("PROVIDER_SECRET_PREFIX") and not os.getenv(
        "LEDGER_FEED_ID" if name == "github" else f"{name.upper()}_FEED_ID"
    ):
        rows = provider(name).get("bindings")
    if rows is not None:
        if not isinstance(rows, list) or not rows:
            raise ValueError("expected a nonempty binding list")
        result = []
        pattern = (
            r"github:[1-9][0-9]*" if name == "github" else rf"{name}:[A-Za-z0-9_-]+"
        )
        for row in rows:
            binding = Binding(row["feed_id"], row["account_id"], row["source_id"])
            if not (
                isinstance(binding.feed_id, str)
                and binding.feed_id.strip()
                and re.fullmatch(pattern, binding.account)
                and re.fullmatch(pattern, binding.source)
            ):
                raise ValueError("invalid provider binding")
            result.append(binding)
        if len(set(result)) != len(result):
            raise ValueError("duplicate provider binding")
        return result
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
    return [binding]


def configured_stores(dsn=None):
    dsn = dsn or runtime_dsn()
    return [Store(dsn, b) for name in enabled_providers() for b in bindings_for(name)]


def create_app():
    providers = enabled_providers()
    groups = {name: bindings_for(name) for name in providers}
    mode = os.environ.get("LEDGER_READER_AUTH", "grants")
    count = sum(map(len, groups.values()))
    if mode not in {"pilot", "grants"} or (count > 1 and mode != "grants"):
        raise ValueError("enable scoped reader grants for multiple streams")
    token = (
        setting("LEDGER_READ_TOKEN", "read_token", providers[0])
        if mode == "pilot"
        else None
    )
    transport = QueueTransport.from_env()
    registry = configured_registry()

    def send(envelope):
        # Signature and static route have already been checked. Read fresh state before
        # either an overflow upload or an SQS send. A registry error propagates as 503.
        if registry.enabled(
            registration_id(envelope.feed_id, envelope.account_id, envelope.source_id)
        ):
            transport.send(envelope)

    dsn = runtime_dsn()
    pool = connection_pool(dsn)
    stores = [
        (b, Store(dsn, b, pool=pool)) for bindings in groups.values() for b in bindings
    ]

    @asynccontextmanager
    async def lifespan(app):
        try:
            yield
        finally:
            pool.close()

    def check_ingress():
        transport.check()
        for _, store in stores:
            registry.enabled(registration_id(*store.key))

    app = build_app(
        *stores[0],
        token,
        other_stores=stores[1:],
        queue_check=check_ingress,
        lifespan=lifespan,
    )
    for name, bindings in groups.items():
        if name == "github":
            router = github_routes(
                bindings,
                setting("GITHUB_WEBHOOK_SECRET", "webhook_secret"),
                send,
            )
        elif name == "slack":
            router = slack_routes(
                bindings,
                setting("SLACK_APP_ID", "app_id", name),
                setting("SLACK_SIGNING_SECRET", "signing_secret", name),
                send,
            )
        else:
            if os.getenv("LINEAR_SIGNING_SECRET"):
                secret = setting("LINEAR_SIGNING_SECRET", "signing_secret", name)
            else:
                config = provider(name)
                secret = config.get("signing_secrets") or config["signing_secret"]
            router = linear_routes(bindings, secret, send)
        app.include_router(router)
    return app
