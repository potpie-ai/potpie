"""One pass over the GitHub App delivery history. New attempts re-enter the signed receiver."""

import logging
import time
from datetime import UTC, datetime, timedelta
from urllib.parse import urlsplit

import httpx
import jwt
from psycopg.types.json import Jsonb

logger = logging.getLogger(__name__)
DELIVERIES = "/app/hook/deliveries"


def app_headers(app_id, private_key):
    now = datetime.now(UTC)
    signed = jwt.encode(
        {
            "iat": now - timedelta(seconds=60),
            "exp": now + timedelta(minutes=9),
            "iss": app_id,
        },
        private_key,
        algorithm="RS256",
    )
    return {"Authorization": f"Bearer {signed}"}


def next_page(response, path):
    url = response.links.get("next", {}).get("url")
    if url:
        validate_page(url, path)
    return url


def validate_page(url, path):
    parsed = urlsplit(url)
    if (parsed.scheme, parsed.netloc, parsed.path) != ("https", "api.github.com", path):
        raise ValueError("unexpected GitHub pagination target")


def installation_allows(http, app_id, private_key, installation, repository):
    route = f"/app/installations/{installation}"
    info = http.get(route, headers=app_headers(app_id, private_key))
    if info.status_code == 404:
        return False
    info.raise_for_status()
    if info.json()["suspended_at"] is not None:
        return False
    token = http.post(
        route + "/access_tokens",
        headers=app_headers(app_id, private_key),
        json={"permissions": {"metadata": "read"}},
    )
    token.raise_for_status()
    headers = {"Authorization": "Bearer " + token.json()["token"]}
    path = "/installation/repositories"
    url = path + "?per_page=100"
    seen = set()
    while url:
        if url in seen:
            raise ValueError("repeated installation page")
        seen.add(url)
        page = http.get(url, headers=headers)
        page.raise_for_status()
        for repo in page.json()["repositories"]:
            if repo["id"] == repository:
                return (
                    repo["private"] is False
                    and repo.get("visibility", "public") == "public"
                )
        url = next_page(page, path)
    return False


def recover(
    http,
    app_id,
    private_key,
    installation_id,
    repository_id,
    *,
    checkpoint=None,
    save=None,
):
    # Retain a scoped summary, never provider bodies, between pages or task restarts.
    state = (
        checkpoint
        if checkpoint is not None
        else {
            "url": "https://api.github.com" + DELIVERIES + "?per_page=100",
            "attempts": {},
        }
    )
    attempts = state["attempts"]
    cutoff = datetime.now(UTC) - timedelta(days=3)
    visited = set()
    scanned = 0
    while url := state["url"]:
        validate_page(url, DELIVERIES)
        if url in visited:
            raise ValueError("repeated delivery page")
        visited.add(url)
        page = http.get(url, headers=app_headers(app_id, private_key))
        page.raise_for_status()
        for row in page.json():
            if row.get("installation_id") != installation_id or row.get(
                "repository_id"
            ) not in (repository_id, None):
                continue
            if row.get("repository_id") is None and row.get("event") not in {
                "installation",
                "installation_repositories",
            }:
                continue
            stamp = datetime.fromisoformat(row["delivered_at"]).astimezone(UTC)
            if stamp < cutoff:
                continue
            scanned += 1
            guid, status = row["guid"], row.get("status", "").lower()
            # Once any attempt succeeds, the GUID needs no further redelivery in this scan.
            if status == "ok" or 200 <= (row.get("status_code") or 0) < 300:
                attempts[guid] = None
            else:
                entry = [
                    stamp.isoformat(timespec="microseconds"),
                    int(row["id"]),
                    status == "pending",
                ]
                previous = attempts.get(guid)
                if guid not in attempts or (
                    previous is not None and entry[:2] > previous[:2]
                ):
                    attempts[guid] = entry
        state["url"] = next_page(page, DELIVERIES)
        if save:
            save(state)
    count = 0
    errors = 0
    # Near-expiry deliveries should be attempted first after a cooldown.
    failures = sorted(
        (entry, guid) for guid, entry in attempts.items() if entry and not entry[2]
    )
    for (_, delivery_id, _), guid in failures:
        response = http.post(
            f"{DELIVERIES}/{delivery_id}/attempts",
            headers=app_headers(app_id, private_key),
        )
        if response.is_success or response.status_code == 404:
            if response.is_success:
                count += 1
            else:
                logger.warning(
                    "ledger_recovery_delivery_unavailable id=%d", delivery_id
                )
            del attempts[guid]
            if save:
                save(state)
        elif response.status_code in (401, 403, 429):
            response.raise_for_status()
        else:
            errors += 1
    logger.info(
        "ledger_recovery pages=%d scoped_attempts=%d redeliveries_requested=%d request_errors=%d",
        len(visited),
        scanned,
        count,
        errors,
    )
    if errors:
        raise RuntimeError("GitHub rejected one or more redelivery requests")
    if save:
        save(None)
    return count


def rate_limit_until(response, now):
    if response.status_code not in (403, 429):
        return None
    retry = response.headers.get("retry-after", "")
    reset = response.headers.get("x-ratelimit-reset", "")
    exhausted = response.headers.get("x-ratelimit-remaining") == "0"
    if response.status_code != 429 and not (
        exhausted or retry or "secondary rate limit" in response.text.lower()
    ):
        return None
    waits = [int(retry)] if retry.isdigit() else []
    if exhausted and reset.isdigit():
        waits.append(int(reset) - int(now.timestamp()))
    return now + timedelta(seconds=max(1, max(waits, default=60)))


def run(binding, store, app_id, private_key):
    # Scheduler, an outage alarm and the recovery edge may arrive together.
    # A session-scoped advisory lock releases on task exit, including crashes.
    with store.connect() as db:
        db.autocommit = True
        locked = db.execute(
            "SELECT pg_try_advisory_lock(hashtextextended(%s, 0))",
            ("ledger-redelivery:" + binding.account + "/" + binding.source,),
        ).fetchone()[0]
        if not locked:
            return
        if not store.status():
            return
        quota_key = "github-app:" + app_id
        with httpx.Client(
            base_url="https://api.github.com",
            timeout=12,
            follow_redirects=False,
            headers={
                "User-Agent": "Event-Ledger",
                "Accept": "application/vnd.github+json",
            },
        ) as http:
            recover_binding(http, db, store.key, quota_key, app_id, private_key)


def recover_binding(http, db, key, quota_key, app_id, private_key):
    installation, repository = (int(value.split(":")[1]) for value in key[1:])
    deadline = time.monotonic() + 65 * 60

    def save(state):
        db.execute(
            """UPDATE ledger_binding SET recovery_state=%s
                      WHERE (pot,account_id,source_id)=(%s,%s,%s) AND active AND NOT capture_paused""",
            (Jsonb(state) if state is not None else None, *key),
        )

    while True:
        quota = db.execute(
            "SELECT retry_at FROM ledger_provider_quota WHERE account_id=%s",
            (quota_key,),
        ).fetchone()
        if quota:
            wait = (quota[0] - datetime.now(UTC)).total_seconds()
            if wait > 0:
                if time.monotonic() + wait > deadline:
                    logger.warning("ledger_recovery_deferred")
                    return
                time.sleep(wait)
                continue
        try:
            # A webhook can pause capture while the provider check is in flight.
            version = db.execute(
                "SELECT grant_version FROM ledger_binding WHERE (pot,account_id,source_id)=(%s,%s,%s) AND active",
                key,
            ).fetchone()
            if version is None:
                return
            allowed = installation_allows(
                http, app_id, private_key, installation, repository
            )
            row = db.execute(
                """UPDATE ledger_binding SET capture_paused=NOT %s,
                       grant_version=grant_version + (capture_paused <> (NOT %s))::int,
                       accept_from=CASE WHEN capture_paused AND %s THEN clock_timestamp() ELSE accept_from END,
                       recovery_state=CASE WHEN %s THEN recovery_state ELSE NULL END
                   WHERE (pot,account_id,source_id)=(%s,%s,%s) AND active AND grant_version=%s
                   RETURNING recovery_state""",
                (allowed, allowed, allowed, allowed, *key, version[0]),
            ).fetchone()
            if not allowed:
                logger.warning("ledger_recovery_capture_paused")
                return
            if row:
                recover(
                    http,
                    app_id,
                    private_key,
                    installation,
                    repository,
                    checkpoint=row[0],
                    save=save,
                )
                logger.info("ledger_recovery_succeeded")
            return
        except httpx.HTTPStatusError as exc:
            until = rate_limit_until(exc.response, datetime.now(UTC))
            if until is None:
                raise
            db.execute(
                """INSERT INTO ledger_provider_quota(account_id,retry_at) VALUES (%s,%s)
                          ON CONFLICT(account_id) DO UPDATE SET retry_at=GREATEST(ledger_provider_quota.retry_at,excluded.retry_at)""",
                (quota_key, until),
            )
