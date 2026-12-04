"""One pass over the GitHub App delivery history. New attempts re-enter the signed receiver."""

import json
import logging
from datetime import UTC, datetime, timedelta
from urllib.parse import urlsplit

import httpx
import jwt

logger = logging.getLogger(__name__)
DELIVERIES = "/app/hook/deliveries"


def recover(http, app_id, private_key, installation_id, repository_id):
    def headers():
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

    cutoff = datetime.now(UTC) - timedelta(days=3)
    url = DELIVERIES + "?per_page=100"
    # A GUID can have multiple attempts. A successful or pending attempt suppresses redelivery.
    succeeded = set()
    latest = {}
    scanned = 0
    visited = set()
    while url:
        if url in visited:
            raise ValueError("repeated delivery page")
        visited.add(url)
        page = http.get(url, headers=headers())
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
            scanned += 1
            stamp = datetime.fromisoformat(row["delivered_at"])
            if stamp < cutoff:
                continue
            guid = row["guid"]
            status = row.get("status", "").lower()
            if status == "ok" or 200 <= (row.get("status_code") or 0) < 300:
                succeeded.add(guid)
            entry = (stamp, int(row["id"]), status == "pending")
            if guid not in latest or entry[:2] > latest[guid][:2]:
                latest[guid] = entry
        next_url = page.links.get("next", {}).get("url")
        if next_url:
            parsed = urlsplit(next_url)
            if (
                parsed.scheme != "https"
                or parsed.netloc != "api.github.com"
                or parsed.path != DELIVERIES
            ):
                raise ValueError("unexpected GitHub pagination target")
        url = next_url
    count = 0
    errors = 0
    for guid, (_, delivery_id, pending) in latest.items():
        if guid in succeeded or pending:
            continue
        response = http.post(f"{DELIVERIES}/{delivery_id}/attempts", headers=headers())
        if response.status_code in (401, 403, 429):
            response.raise_for_status()
        if response.is_success:
            count += 1
        else:
            errors += 1
    logger.warning(
        "ledger_recovery %s",
        json.dumps(
            {
                "pages": len(visited),
                "scoped_attempts": scanned,
                "distinct_deliveries": len(latest),
                "redeliveries_requested": count,
                "request_errors": errors,
            }
        ),
    )
    if errors:
        raise RuntimeError("GitHub rejected one or more redelivery requests")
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
        if db.execute(
            "SELECT 1 FROM ledger_provider_quota WHERE account_id=%s AND retry_at>now()",
            (quota_key,),
        ).fetchone():
            logger.warning("ledger_recovery_deferred")
            return
        with httpx.Client(
            base_url="https://api.github.com",
            timeout=12,
            follow_redirects=False,
            headers={
                "User-Agent": "Event-Ledger",
                "Accept": "application/vnd.github+json",
            },
        ) as http:
            try:
                recover(
                    http,
                    app_id,
                    private_key,
                    int(binding.account.split(":")[1]),
                    int(binding.source.split(":")[1]),
                )
            except httpx.HTTPStatusError as exc:
                until = rate_limit_until(exc.response, datetime.now(UTC))
                if until:
                    db.execute(
                        """INSERT INTO ledger_provider_quota(account_id,retry_at) VALUES (%s,%s)
                        ON CONFLICT(account_id) DO UPDATE SET retry_at=GREATEST(ledger_provider_quota.retry_at,excluded.retry_at)""",
                        (quota_key, until),
                    )
                raise
            logger.warning("ledger_recovery_succeeded")
