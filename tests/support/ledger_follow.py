"""Crash-safe local staging for the opt-in GitHub merge follower."""

from __future__ import annotations

from contextlib import closing
import hashlib
import re
from datetime import datetime
import json
import sqlite3
from pathlib import Path
from urllib.parse import quote, urlsplit

import httpx
from potpie_context_engine.core.repository_identity import github_repository_entity


class UnexecutedPlanError(ValueError):
    """The workbench confirmed a terminal plan without a graph write."""


def stream_directory(
    home: Path, endpoint: str, pot: str, source: str, *, feed_id: str | None = None
) -> Path:
    origin = urlsplit(endpoint)
    if origin.scheme != "https" and not (
        origin.scheme == "http" and origin.hostname in {"127.0.0.1", "::1", "localhost"}
    ):
        raise ValueError("use HTTPS for a remote ledger")
    if (
        not origin.hostname
        or origin.username
        or origin.password
        or origin.query
        or origin.fragment
    ):
        raise ValueError("invalid ledger URL")
    scope = [endpoint.rstrip("/"), pot, source]
    # Existing installations used the pot ID as their feed and must resume the same journal.
    if feed_id is not None and feed_id != pot:
        scope.append(feed_id)
    identity = json.dumps(scope).encode()
    return home / "ledger-sync" / hashlib.sha256(identity).hexdigest()


def open_journal(path: Path) -> sqlite3.Connection:
    db = sqlite3.connect(path, timeout=10)
    db.executescript("""
        CREATE TABLE IF NOT EXISTS progress (id INTEGER PRIMARY KEY CHECK(id=1), cursor TEXT NOT NULL);
        INSERT OR IGNORE INTO progress(id,cursor) VALUES (1, '0');
        CREATE TABLE IF NOT EXISTS stream_instance (id INTEGER PRIMARY KEY CHECK(id=1), value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS inbox (
            event_id TEXT PRIMARY KEY, envelope TEXT NOT NULL, routed INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE IF NOT EXISTS work (
            event_id TEXT PRIMARY KEY, event TEXT NOT NULL, plan_id TEXT,
            receipt TEXT
        );
    """)
    if db.execute("PRAGMA user_version").fetchone()[0] == 0:
        with db:
            db.execute(
                "INSERT OR IGNORE INTO inbox(event_id,envelope,routed) SELECT event_id,event,1 FROM work"
            )
            db.execute("PRAGMA user_version=1")
    return db


def merge_operation(event: dict, source: str) -> dict:
    p = event["payload"]
    expected = f"{source}:pr:{p['pr_id']}:merge"
    if (event["provider"], event["kind"], event["source_id"], event["event_id"]) != (
        "github",
        "pr.merged",
        source,
        expected,
    ):
        raise ValueError("unexpected event in GitHub merge stream")
    ref = f"https://github.com/{p['repository']}/pull/{p['number']}"
    if p["citation"] != ref:
        raise ValueError("unexpected pull-request citation")
    repo = p["repository"].lower()
    return {
        "op": "append_event",
        "verb": "merged_pr",
        "occurred_at": event["occurred_at"],
        "subject": {
            "key": f"activity:github:pr:{repo}:{p['number']}",
            "type": "Activity",
        },
        "targets": [{"key": github_repository_entity(repo), "type": "Repository"}],
        "description": f"PR #{p['number']} merged in {p['repository']}",
        "evidence": [{"source_ref": ref, "authority": "external_system"}],
    }


def merge_from_envelope(record):
    """The first consumer projects public GitHub merges. Other deliveries stay in SQLite."""
    if (
        record.get("access") == "revoke"
        or record["provider"] != "github"
        or record["event_type"] != "pull_request"
    ):
        return None
    body = json.loads(record["raw_payload"])
    repo, pr = body.get("repository"), body.get("pull_request")
    if (
        body.get("action") != "closed"
        or not isinstance(pr, dict)
        or pr.get("merged") is not True
    ):
        return None
    if (
        not isinstance(repo, dict)
        or repo.get("private") is not False
        or f"github:{repo.get('id')}" != record["source_id"]
    ):
        return None
    name = repo.get("full_name")
    if not isinstance(name, str) or not re.fullmatch(
        r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", name
    ):
        return None
    if any(
        type(pr.get(field)) is not int or pr[field] < 1 for field in ("id", "number")
    ):
        return None
    try:
        timestamp = datetime.fromisoformat(pr["merged_at"])
    except (KeyError, TypeError, ValueError):
        return None
    if timestamp.utcoffset() is None:
        return None
    return {
        "provider": "github",
        "kind": "pr.merged",
        "source_id": record["source_id"],
        "event_id": f"{record['source_id']}:pr:{pr['id']}:merge",
        "occurred_at": pr["merged_at"],
        "payload": {
            "pr_id": pr["id"],
            "number": pr["number"],
            "repository": name,
            "citation": f"https://github.com/{name}/pull/{pr['number']}",
        },
    }


def stream_path(pot: str, source: str) -> str:
    return f"v1/feeds/{quote(pot, safe='')}/streams/{quote(source, safe='')}"


def legacy_route(route):
    # The original pilot exposed only /bindings. Try it only after a canonical route 404.
    return route.replace("v1/feeds/", "v1/bindings/", 1)


def journal_cursor(db):
    return db.execute("SELECT cursor FROM progress WHERE id=1").fetchone()[0]


def page_request(db):
    row = db.execute("SELECT value FROM stream_instance WHERE id=1").fetchone()
    return {
        "after": journal_cursor(db),
        "after_instance": row[0] if row else "",
        "limit": 100,
    }


def journal_progress(path: Path) -> dict:
    if not path.exists():
        return {"downloaded_cursor": "0", "downloaded": 0, "pending": 0, "verified": 0}
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        cursor = journal_cursor(db)
        projected, verified = db.execute(
            "SELECT COUNT(*),COUNT(receipt) FROM work"
        ).fetchone()
        downloaded, unrouted = (projected, 0)
        if db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='inbox'"
        ).fetchone():
            downloaded, unrouted = db.execute(
                "SELECT COUNT(*),COUNT(CASE WHEN routed=0 THEN 1 END) FROM inbox"
            ).fetchone()
        return {
            "downloaded_cursor": cursor,
            "downloaded": downloaded,
            "pending": projected - verified + unrouted,
            "verified": verified,
        }


def restart_request(response, params):
    """Choose a fresh replay only on an authenticated stream-identity conflict."""
    if response.status_code == 409:
        detail = response.json().get("detail")
        if isinstance(detail, dict) and detail.get("code") == "stream_changed":
            identity = detail.get("stream_instance")
            if isinstance(identity, str) and re.fullmatch("[0-9a-f]{64}", identity):
                return {**params, "after": "0", "after_instance": identity}
    return None


def sync_page(
    db,
    http: httpx.Client,
    pot: str,
    source: str,
    propose,
    verify,
    *,
    accept_expired=False,
):
    """Obtain a fresh scoped page before publishing any saved backlog."""
    params = page_request(db)
    url = stream_path(pot, source) + "/events"
    response = http.get(url, params=params)
    if response.status_code == 404:
        url = legacy_route(url)
        response = http.get(url, params=params)
    if restart := restart_request(response, params):
        response = http.get(url, params=restart)
    retained_after = None
    if response.status_code == 410 and accept_expired:
        detail = response.json().get("detail")
        if isinstance(detail, dict) and detail.get("code") == "cursor_expired":
            floor = detail.get("earliest_cursor")
            identity = detail.get("stream_instance")
            if (
                isinstance(floor, str)
                and re.fullmatch("[0-9]{1,19}", floor)
                and isinstance(identity, str)
                and re.fullmatch("[0-9a-f]{64}", identity)
            ):
                response = http.get(
                    url, params={**params, "after": floor, "after_instance": identity}
                )
                retained_after = floor
    response.raise_for_status()
    return publish_page(
        db,
        response.json(),
        params["after"],
        source,
        propose,
        verify,
        feed_id=pot,
        retained_after=retained_after,
    )


def publish_page(
    db,
    page,
    cursor,
    source,
    propose,
    verify,
    *,
    stopping=None,
    feed_id=None,
    retained_after=None,
):
    checkpoint = page_request(db)
    if checkpoint["after"] != cursor:
        raise ValueError("journal cursor changed during download")
    instance = page.get("stream_instance")
    if instance is None and checkpoint["after_instance"]:
        raise ValueError("ledger omitted the saved stream identity")
    if instance is not None and not (
        isinstance(instance, str) and re.fullmatch("[0-9a-f]{64}", instance)
    ):
        raise ValueError("invalid ledger stream identity")
    reset = instance is not None and instance != checkpoint["after_instance"]
    if reset:
        cursor = "0"
    if retained_after is not None:
        if int(retained_after) < int(cursor):
            raise ValueError("retained history moved backwards")
        cursor = retained_after
    events = page["events"]
    next_cursor = page["next_cursor"]
    if (
        not isinstance(events, list)
        or not isinstance(next_cursor, str)
        or len(events) > 100
        or (events and next_cursor == cursor)
        or (not events and (page["has_more"] or next_cursor != cursor))
    ):
        raise ValueError("invalid ledger page")
    with db:
        if reset:
            # Work from an unknown or superseded grant must be authorized again by replay.
            db.execute("DELETE FROM work WHERE receipt IS NULL")
            db.execute("DELETE FROM inbox")
            db.execute(
                "INSERT OR REPLACE INTO stream_instance VALUES(1,?)", (instance,)
            )
        for event in events:
            if "schema_version" in event:
                from potpie_context_engine.ledger_contract.wire import Envelope

                key = event["event_id"]
                envelope = Envelope.model_validate(
                    {k: v for k, v in event.items() if k != "event_id"}
                )
                if (
                    key != envelope.event_id
                    or envelope.source_id != source
                    or (feed_id is not None and envelope.feed_id != feed_id)
                ):
                    raise ValueError("envelope does not belong to this stream")
                db.execute(
                    "INSERT OR IGNORE INTO inbox(event_id,envelope) VALUES (?,?)",
                    (key, json.dumps(envelope.feed_record())),
                )
                continue
            # Historical feeds contain product observations written by the original pilot.
            merge_operation(event, source)
            db.execute(
                "INSERT OR IGNORE INTO inbox(event_id,envelope,routed) VALUES(?,?,1)",
                (event["event_id"], json.dumps(event)),
            )
            db.execute(
                "INSERT INTO work(event_id,event) VALUES (?,?) ON CONFLICT(event_id) DO NOTHING",
                (event["event_id"], json.dumps(event)),
            )
        db.execute("UPDATE progress SET cursor=? WHERE id=1", (next_cursor,))
    for key, raw in db.execute(
        "SELECT event_id,envelope FROM inbox WHERE routed=0 ORDER BY rowid"
    ).fetchall():
        if stopping is not None and stopping():
            break
        merge = merge_from_envelope(json.loads(raw))
        with db:
            if merge is not None:
                merge_operation(merge, source)
                db.execute(
                    "INSERT OR IGNORE INTO work(event_id,event) VALUES (?,?)",
                    (merge["event_id"], json.dumps(merge)),
                )
            db.execute("UPDATE inbox SET routed=1 WHERE event_id=?", (key,))
    count = 0
    for key, raw, plan_id in db.execute(
        "SELECT event_id,event,plan_id FROM work WHERE receipt IS NULL ORDER BY rowid"
    ).fetchall():
        if stopping is not None and stopping():
            break
        proposal_key = key
        for attempt in range(2):
            if not plan_id:
                plan_id = propose(
                    proposal_key, merge_operation(json.loads(raw), source)
                )
                with db:
                    db.execute(
                        "UPDATE work SET plan_id=? WHERE event_id=?", (plan_id, key)
                    )
            try:
                receipt = verify(plan_id)
                break
            except UnexecutedPlanError:
                if attempt:
                    raise
                # The saved predecessor determines the replacement key even if
                # the new proposal succeeds but its response or journal write is lost.
                proposal_key = f"{key}:after:{plan_id}"
                plan_id = None
        if not receipt or receipt.get("verified") is not True:
            raise ValueError("graph verification did not return a verified receipt")
        with db:
            db.execute(
                "UPDATE work SET receipt=? WHERE event_id=?", (json.dumps(receipt), key)
            )
        count += 1
    return count, page["has_more"]
