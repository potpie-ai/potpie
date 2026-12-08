"""Event Ledger commands through Potpie-owned ledger/config services.

The ledger is a separate source-event service. ``ledger query`` and
``ledger pull`` inspect event history only; graph updates are intentionally left
to the harness-facing ``context_record`` / ``graph mutate`` path.
"""

from __future__ import annotations

from datetime import datetime

import httpx
import typer

from potpie.cli.commands._common import (
    EXIT_AUTH,
    EXIT_UNAVAILABLE,
    contract,
    emit,
    fail,
    get_config_service,
    get_root_runtime,
    get_ledger_service,
    resolve_pot_id,
)

ledger_app = typer.Typer(help="Event Ledger binding + query/pull/reconcile.")
sources_app = typer.Typer(help="Ledger source connectors.")
ledger_app.add_typer(sources_app, name="sources")

_BINDINGS = {
    "managed": "managed",
    "self-hosted": "self_hosted",
    "self_hosted": "self_hosted",
}


def _parse_instant(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        fail(
            code="validation_error",
            message=f"invalid ISO timestamp '{value}'",
            next_action="use an ISO-8601 instant, e.g. 2026-06-01T00:00:00Z",
        )


@ledger_app.command("status")
def ledger_status() -> None:
    with contract():
        health = get_ledger_service().status()
        emit(
            {
                "available": health.available,
                "binding": health.binding,
                "detail": health.detail,
            },
            human=f"ledger: binding={health.binding} available={health.available}"
            + (f" ({health.detail})" if health.detail else ""),
        )


@sources_app.command("list")
def ledger_sources_list(pot: str = typer.Option(None, "--pot")) -> None:
    with contract():
        host = get_root_runtime()
        pot_id = resolve_pot_id(host, pot)
        sources = get_ledger_service(host).sources(pot_id=pot_id)
        emit(
            {"sources": [{"id": s.source_id, "provider": s.provider} for s in sources]},
            human="\n".join(f"  {s.provider}: {s.source_id}" for s in sources)
            or "(no ledger sources)",
        )


@ledger_app.command("query")
def ledger_query(
    source: str = typer.Option(None, "--source"),
    type_: str = typer.Option(None, "--type", help="Normalized event kind filter."),
    since: str = typer.Option(None, "--since", help="ISO instant lower bound."),
    until: str = typer.Option(None, "--until", help="ISO instant upper bound."),
    limit: int = typer.Option(100, "--limit"),
    pot: str = typer.Option(None, "--pot"),
) -> None:
    """Inspect ledger event history (read-only; does not advance the cursor)."""
    with contract():
        host = get_root_runtime()
        pot_id = resolve_pot_id(host, pot)
        page = get_ledger_service(host).query(
            pot_id=pot_id,
            source_id=source,
            kind=type_,
            since=_parse_instant(since),
            until=_parse_instant(until),
            limit=limit,
        )
        emit(
            {
                "events": [
                    {
                        "id": e.event_id,
                        "source": e.source_id,
                        "provider": e.provider,
                        "kind": e.kind,
                    }
                    for e in page.events
                ],
                "has_more": page.has_more,
            },
            human="\n".join(
                f"  {e.provider}/{e.kind}: {e.event_id}" for e in page.events
            )
            or "(no matching events)",
        )


@ledger_app.command("use")
def ledger_use(
    binding: str = typer.Argument(..., help="managed | self-hosted"),
    url: str = typer.Argument(None, help="Ledger URL (required for self-hosted)."),
    org: str = typer.Option(None, "--org"),
) -> None:
    """Bind a managed or self-hosted Event Ledger for the local graph."""
    with contract():
        normalized = _BINDINGS.get(binding.strip().lower())
        if normalized is None:
            fail(
                code="validation_error",
                message=f"unknown ledger binding '{binding}'",
                next_action="use 'managed' or 'self-hosted <url>'",
            )
        if normalized == "self_hosted" and not url:
            fail(
                code="validation_error",
                message="self-hosted ledger requires a URL",
                next_action="run 'potpie ledger use self-hosted <url>'",
            )
        config = get_config_service()
        config.set("ledger.binding", normalized)
        if org:
            config.set("ledger.org", org)
        if url:
            config.set("ledger.url", url)
        emit(
            {
                "binding": normalized,
                "url": url,
                "org": org,
                "persisted": True,
                "active": False,
            },
            human=(
                f"ledger binding recorded: {normalized}"
                + (f" ({url})" if url else "")
                + " — runtime ledger rebinding lands with managed routing (HU3)"
            ),
        )


@ledger_app.command("disconnect")
def ledger_disconnect() -> None:
    """Clear the Event Ledger binding."""
    with contract():
        get_config_service().set("ledger.binding", "none")
        emit({"binding": "none", "persisted": True}, human="ledger disconnected")


@ledger_app.command("pull")
def ledger_pull(
    source: str = typer.Option(..., "--source"),
    filter_: str = typer.Option(
        None, "--filter", help="Reserved: server-side event filter expression."
    ),
    pot: str = typer.Option(None, "--pot"),
) -> None:
    with contract():
        host = get_root_runtime()
        pot_id = resolve_pot_id(host, pot)
        page = get_ledger_service(host).pull(pot_id=pot_id, source_id=source)
        emit(
            {
                "pulled": len(page.events),
                "has_more": page.has_more,
            },
            human=f"pulled {len(page.events)} events (read-only)",
        )


__all__ = ["ledger_app"]


def _ledger_http_error(exc: httpx.HTTPError):
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        if status in {401, 403}:
            fail(
                code="unauthorized" if status == 401 else "forbidden",
                message=f"Ledger access denied (HTTP {status}).",
                next_action="Check your reader token and ask the feed owner to verify its stream grant.",
                exit_code=EXIT_AUTH,
            )
        if status == 410:
            try:
                body = exc.response.json()
            except ValueError:
                body = None
            detail = body.get("detail") if isinstance(body, dict) else None
            floor = (
                str(detail.get("earliest_cursor", ""))
                if isinstance(detail, dict)
                else ""
            )
            floor = (
                floor
                if floor.isascii() and floor.isdigit() and len(floor) <= 19
                else None
            )
            fail(
                code="cursor_expired",
                message="The saved ledger cursor has expired."
                + (f" Earliest available cursor is {floor}." if floor else ""),
                detail={"earliest_cursor": floor},
                next_action="Reconcile the missing history, then run ledger follow with --accept-expired to resume.",
            )
        message = f"The ledger returned HTTP {status}."
    else:
        message = "Could not connect to the ledger."
    fail(
        code="unavailable",
        message=message,
        next_action="Check the ledger endpoint and service health, then retry.",
        exit_code=EXIT_UNAVAILABLE,
    )


@ledger_app.command("progress")
def ledger_progress(
    pot: str = typer.Option(..., "--pot"),
    source: str = typer.Option(..., "--source"),
    feed: str | None = typer.Option(
        None,
        "--feed",
        envvar="POTPIE_LEDGER_FEED_ID",
        help="Hosted feed ID. Defaults to the destination pot ID.",
    ),
) -> None:
    """Show the hosted feed position, local download cursor and verified writes."""
    import os
    from potpie.runtime.ledger_follow import (
        journal_progress,
        legacy_route,
        stream_directory,
        stream_path,
    )
    from potpie_context_engine.adapters.outbound.local_paths import default_home

    with contract():
        endpoint = os.getenv("POTPIE_LEDGER_URL", "").rstrip("/")
        token = os.getenv("POTPIE_LEDGER_TOKEN", "")
        if not endpoint or not token:
            fail(
                code="validation_error",
                message="set POTPIE_LEDGER_URL and POTPIE_LEDGER_TOKEN",
            )
        pot_id = resolve_pot_id(get_root_runtime(), pot)
        feed_id = (feed or "").strip() or pot_id
        folder = stream_directory(
            default_home().resolve(), endpoint, pot_id, source, feed_id=feed_id
        )
        with httpx.Client(
            base_url=endpoint + "/",
            headers={"Authorization": "Bearer " + token},
            timeout=15,
        ) as http:
            route = stream_path(feed_id, source) + "/status"
            try:
                response = http.get(route)
                if response.status_code == 404:
                    response = http.get(legacy_route(route))
                response.raise_for_status()
            except httpx.HTTPError as exc:
                _ledger_http_error(exc)
        position = response.json().get("captured_position")
        local = journal_progress(folder / "work.sqlite3")
        result = {
            "pot_id": pot_id,
            "feed_id": feed_id,
            "source": source,
            "captured_position": position,
            **local,
        }
        emit(
            result,
            human=(
                f"ledger position {position if position is not None else 'unknown'}"
                f" · downloaded {local['downloaded']} · verified {local['verified']} · pending {local['pending']}"
            ),
        )


@ledger_app.command("follow")
def ledger_follow(
    source: str = typer.Option(
        ..., "--source", help="Bound provider source, e.g. github:1234."
    ),
    pot: str = typer.Option(
        ..., "--pot", help="Destination pot for verified merge observations."
    ),
    once: bool = typer.Option(False, "--once", help="Drain the current feed and exit."),
    accept_expired: bool = typer.Option(
        False,
        "--accept-expired",
        help="Skip a confirmed expired prefix and sync the remaining history.",
    ),
    max_idle_seconds: int = typer.Option(
        30,
        "--max-idle-seconds",
        min=30,
        max=300,
        help="Maximum wait between empty feed checks. Increase to reduce idle requests.",
    ),
    feed: str | None = typer.Option(
        None,
        "--feed",
        envvar="POTPIE_LEDGER_FEED_ID",
        help="Hosted feed ID. Defaults to the destination pot ID.",
    ),
) -> None:
    """Follow a staging feed and publish cited GitHub merge observations."""
    import os
    import random
    import time
    from contextlib import closing

    from potpie.cli.commands._common import get_engine_client, run_engine_outcome
    from potpie.runtime.ledger_publish import MergePublisher
    from potpie.runtime.ledger_follow import (
        UnexecutedPlanError,
        open_journal,
        page_request,
        stream_directory,
        sync_page,
    )
    from potpie.runtime.ownership import RuntimeOwnershipLock
    from potpie_context_engine.adapters.outbound.local_paths import default_home

    with contract():
        endpoint = os.environ.get("POTPIE_LEDGER_URL", "").rstrip("/")
        token = os.environ.get("POTPIE_LEDGER_TOKEN", "")
        if not endpoint or not token:
            fail(
                code="validation_error",
                message="set POTPIE_LEDGER_URL and POTPIE_LEDGER_TOKEN",
            )
        pot_id = resolve_pot_id(get_root_runtime(), pot)
        feed_id = (feed or "").strip() or pot_id
        folder = stream_directory(
            default_home().resolve(), endpoint, pot_id, source, feed_id=feed_id
        )
        lock = RuntimeOwnershipLock(folder / "follow.lock")
        if not lock.acquire().ok:
            fail(code="conflict", message="another follower owns this stream")
        try:
            engine = get_engine_client(pot_id)

            publisher = MergePublisher(engine, pot_id, run_engine_outcome)

            with (
                closing(open_journal(folder / "work.sqlite3")) as db,
                httpx.Client(
                    base_url=endpoint + "/",
                    headers={"Authorization": "Bearer " + token},
                    timeout=15,
                    follow_redirects=False,
                ) as http,
            ):
                total = 0
                idle_seconds = 30
                while True:
                    previous_cursor = page_request(db)
                    try:
                        applied, more = sync_page(
                            db,
                            http,
                            feed_id,
                            source,
                            publisher.propose,
                            publisher.verify,
                            accept_expired=accept_expired,
                        )
                    except (
                        UnexecutedPlanError,
                        httpx.TransportError,
                        httpx.HTTPStatusError,
                    ) as exc:
                        if once or (
                            isinstance(exc, httpx.HTTPStatusError)
                            and exc.response.status_code not in {408, 429}
                            and exc.response.status_code < 500
                        ):
                            if isinstance(exc, httpx.HTTPError):
                                _ledger_http_error(exc)
                            raise
                        time.sleep(30)
                        continue
                    total += applied
                    activity = applied or more or page_request(db) != previous_cursor
                    if activity:
                        idle_seconds = 30
                    if not more:
                        if once:
                            emit(
                                {"verified": total, "pot_id": pot_id},
                                human=f"verified {total} merge(s)",
                            )
                            return
                        # Desynchronize installations and reduce empty feed reads.
                        time.sleep(random.uniform(0.9, 1.0) * idle_seconds)  # noqa: S311
                        if not activity:
                            idle_seconds = min(max_idle_seconds, idle_seconds * 2)
        finally:
            lock.release()
