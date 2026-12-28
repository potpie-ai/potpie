"""One pass over the GitHub App delivery history. New attempts re-enter the signed receiver."""

import json
import logging
import time
from datetime import UTC, datetime, timedelta
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
import jwt
from psycopg.types.json import Jsonb
from event_ledger.envelope import AccessCheckResult, AccessCheckStart

logger = logging.getLogger(__name__)
DELIVERIES = "/app/hook/deliveries"
HISTORY_START = "https://api.github.com" + DELIVERIES + "?per_page=100"
ACCESS_RECEIPT_WAIT_SECONDS = 5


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


def scoped_history(rows, installation_id, repository_id, cutoff):
    for row in rows:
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
        yield row, stamp


def recover(
    http,
    app_id,
    private_key,
    installation_id,
    repository_id,
    *,
    checkpoint=None,
    save=None,
    can_redeliver=None,
    read_receipts=None,
    accept_from=None,
):
    # Retain a scoped summary, never provider bodies, between pages or task restarts.
    cutoff = datetime.now(UTC) - timedelta(days=3)
    if accept_from is not None:
        cutoff = max(cutoff, accept_from)
    state = checkpoint or {"url": HISTORY_START, "attempts": {}}
    attempts = state["attempts"]
    if state["url"] is None:
        # A previous pass finished pagination. Revisit the head even if some POSTs failed.
        state["url"] = HISTORY_START
        attempts = state["attempts"] = {
            guid: entry for guid, entry in attempts.items() if entry is not None
        }
    for guid, entry in list(attempts.items()):
        if entry is not None and datetime.fromisoformat(entry[0]) < cutoff:
            del attempts[guid]
    # Only GUIDs for requested retries wait for a writer receipt. A signed callback
    # can legitimately have no receipt (for example, an out-of-scope private event).
    awaiting = state.setdefault("awaiting_writer", {})
    for guid, (stamp, _) in list(awaiting.items()):
        if datetime.fromisoformat(stamp) < cutoff:
            del awaiting[guid]
    visited = set()
    scanned = 0
    while url := state["url"]:
        validate_page(url, DELIVERIES)
        if url in visited:
            raise ValueError("repeated delivery page")
        visited.add(url)
        page = http.get(url, headers=app_headers(app_id, private_key))
        page.raise_for_status()
        rows = list(scoped_history(page.json(), installation_id, repository_id, cutoff))
        dispositions = (
            read_receipts([row["guid"] for row, _ in rows]) if read_receipts else {}
        )
        for row, stamp in rows:
            scanned += 1
            guid, status = row["guid"], row.get("status", "").lower()
            receipt = dispositions.get(guid)
            accepted = status == "ok" or 200 <= (row.get("status_code") or 0) < 300
            # A 2xx acknowledges ingress. A paused writer receipt still needs repair.
            if receipt != "capture_paused" and (receipt is not None or accepted):
                attempts[guid] = None
                continue
            entry = [
                stamp.isoformat(timespec="microseconds"),
                int(row["id"]),
                status == "pending",
            ]
            previous = attempts.get(guid)
            if previous is None:
                if guid in attempts and receipt != "capture_paused":
                    continue  # Another attempt already succeeded during this scan.
            elif previous[:2] >= entry[:2]:
                continue
            attempts[guid] = entry
        state["url"] = next_page(page, DELIVERIES)
        if save:
            save(state)
    count = 0
    errors = 0
    if awaiting and read_receipts:
        # A restart may resume pagination past the original failure. Keep its remote
        # attempt ID so a writer-confirmed pause can still be retried on a later pass.
        for guid, disposition in read_receipts(list(awaiting)).items():
            if disposition == "capture_paused":
                if attempts.get(guid) is None:
                    attempts[guid] = [*awaiting[guid], False]
            else:
                del awaiting[guid]
                attempts[guid] = None
    # Near-expiry deliveries should be attempted first after a cooldown.
    failures = sorted(
        (entry, guid) for guid, entry in attempts.items() if entry and not entry[2]
    )
    for (stamp, delivery_id, _), guid in failures:
        if can_redeliver is not None and not can_redeliver():
            logger.warning("ledger_recovery_access_changed")
            return None
        if read_receipts and guid not in awaiting:
            # Persist intent before the network call: its callback may change the
            # grant version or the task may exit before the POST result is saved.
            awaiting[guid] = [stamp, delivery_id]
            if save:
                save(state)
        response = http.post(
            f"{DELIVERIES}/{delivery_id}/attempts",
            headers=app_headers(app_id, private_key),
        )
        if response.is_success or response.status_code == 404:
            if response.is_success:
                count += 1
            else:
                awaiting.pop(guid, None)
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
        if awaiting and read_receipts:
            for guid, disposition in read_receipts(list(awaiting)).items():
                if disposition != "capture_paused":
                    awaiting.pop(guid, None)
        save(
            {"url": None, "attempts": {}, "awaiting_writer": awaiting}
            if awaiting
            else None
        )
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


def run(binding, store, app_id, private_key, send):
    # Scheduler, an outage alarm and the recovery edge may arrive together.
    # A session-scoped advisory lock releases on task exit, including crashes.
    with store.connect() as db:
        db.autocommit = True
        locked = db.execute(
            "SELECT pg_try_advisory_lock(hashtextextended(%s, 0))",
            ("ledger-redelivery:" + json.dumps(store.key, separators=(",", ":")),),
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
            recover_binding(http, db, store.key, quota_key, app_id, private_key, send)


def committed_access(db, key, result):
    """Read the writer's decision and the current authorization from one snapshot."""
    return db.execute(
        """SELECT b.active AND NOT b.capture_paused AND
                  b.grant_version IS NOT DISTINCT FROM marker.access_check_version,
                  b.grant_version, b.recovery_state
             FROM ledger_binding b
             JOIN ledger_delivery marker USING (pot,account_id,source_id)
             JOIN ledger_delivery outcome USING (pot,account_id,source_id)
            WHERE (b.pot,b.account_id,b.source_id)=(%s,%s,%s)
              AND marker.delivery=%s AND outcome.delivery=%s""",
        (*key, result.start_receipt_id, result.event_id),
    ).fetchone()


def delivery_receipts(db, key, guids, accept_from):
    # The primary key includes the binding. Read at most one history page of receipts
    # per query, including when a previous outage left many unconfirmed retries.
    result = {}
    for offset in range(0, len(guids), 100):
        ids = {
            json.dumps(["github", guid], separators=(",", ":")): guid
            for guid in guids[offset : offset + 100]
        }
        rows = db.execute(
            """SELECT delivery, CASE WHEN received_at < %s THEN 'prior_authorization' ELSE disposition END
               FROM ledger_delivery WHERE (pot,account_id,source_id)=(%s,%s,%s) AND delivery=ANY(%s)""",
            (accept_from, *key, list(ids)),
        )
        result.update((ids[delivery], disposition) for delivery, disposition in rows)
    return result


def recover_binding(http, db, key, quota_key, app_id, private_key, send):
    installation, repository = (int(value.split(":")[1]) for value in key[1:])
    deadline = time.monotonic() + 65 * 60
    route = dict(feed_id=key[0], account_id=key[1], source_id=key[2])

    def save(state):
        db.execute(
            """UPDATE ledger_binding SET recovery_state=%s
                      WHERE (pot,account_id,source_id)=(%s,%s,%s) AND active AND grant_version=%s""",
            (Jsonb(state) if state is not None else None, *key, grant_version),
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
            row = db.execute(
                """SELECT accept_from FROM ledger_binding
                   WHERE (pot,account_id,source_id)=(%s,%s,%s) AND active""",
                key,
            ).fetchone()
            if row is None:
                return
            (accept_from,) = row
            # The writer may be behind. Mark the start in FIFO before contacting GitHub.
            start = AccessCheckStart(**route, check_id=uuid4(), accept_from=accept_from)
            send(start)
            allowed = installation_allows(
                http, app_id, private_key, installation, repository
            )
            result = AccessCheckResult(
                **route, check_id=start.check_id, allowed=allowed
            )
            send(result)
            if not allowed:
                logger.warning("ledger_recovery_pause_enqueued")
                return
            # SQS acknowledgement alone cannot authorize a redelivery. A signed pause
            # can be ahead of the result, or the writer can still be down.
            wait_until = time.monotonic() + ACCESS_RECEIPT_WAIT_SECONDS
            decision = committed_access(db, key, result)
            while decision is None and time.monotonic() < wait_until:
                time.sleep(0.25)
                decision = committed_access(db, key, result)
            if not decision or not decision[0]:
                logger.warning("ledger_recovery_resume_unconfirmed")
                return
            _, grant_version, checkpoint = decision

            def can_redeliver(check=result):
                current = committed_access(db, key, check)
                return bool(current and current[0])

            count = recover(
                http,
                app_id,
                private_key,
                installation,
                repository,
                checkpoint=checkpoint,
                save=save,
                can_redeliver=can_redeliver,
                read_receipts=lambda guids, boundary=accept_from: delivery_receipts(
                    db, key, guids, boundary
                ),
                accept_from=accept_from,
            )
            if count is not None:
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
