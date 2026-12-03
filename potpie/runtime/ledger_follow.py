"""Crash-safe local staging for the opt-in GitHub merge follower."""

from __future__ import annotations

from contextlib import closing
import hashlib
import json
import sqlite3
from pathlib import Path
from urllib.parse import quote, urlsplit

import httpx


class UnexecutedPlanError(ValueError):
    """The workbench confirmed a terminal plan without a graph write."""


def stream_directory(home: Path, endpoint: str, pot: str, source: str) -> Path:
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
    identity = json.dumps([endpoint.rstrip("/"), pot, source]).encode()
    return home / "ledger-sync" / hashlib.sha256(identity).hexdigest()


def open_journal(path: Path) -> sqlite3.Connection:
    db = sqlite3.connect(path, timeout=10)
    db.executescript("""
        CREATE TABLE IF NOT EXISTS progress (id INTEGER PRIMARY KEY CHECK(id=1), cursor TEXT NOT NULL);
        INSERT OR IGNORE INTO progress VALUES (1, '0');
        CREATE TABLE IF NOT EXISTS work (
            event_id TEXT PRIMARY KEY, event TEXT NOT NULL, plan_id TEXT,
            receipt TEXT
        );
    """)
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
    return {
        "op": "append_event",
        "verb": "merged_pr",
        "occurred_at": event["occurred_at"],
        "subject": {"key": f"activity:{expected}", "type": "Activity"},
        "targets": [
            {"key": "repo:github.com/" + p["repository"], "type": "Repository"}
        ],
        "description": f"PR #{p['number']} merged in {p['repository']}",
        "evidence": [{"source_ref": ref, "authority": "external_system"}],
    }


def stream_path(pot: str, source: str) -> str:
    return f"v1/bindings/{quote(pot, safe='')}/streams/{quote(source, safe='')}"


def journal_cursor(db):
    return db.execute("SELECT cursor FROM progress WHERE id=1").fetchone()[0]


def journal_progress(path: Path) -> dict:
    if not path.exists():
        return {"downloaded_cursor": "0", "downloaded": 0, "pending": 0, "verified": 0}
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        cursor = journal_cursor(db)
        downloaded, verified = db.execute(
            "SELECT COUNT(*),COUNT(receipt) FROM work"
        ).fetchone()
        return {
            "downloaded_cursor": cursor,
            "downloaded": downloaded,
            "pending": downloaded - verified,
            "verified": verified,
        }


def sync_page(db, http: httpx.Client, pot: str, source: str, propose, verify):
    """Obtain a fresh scoped page before publishing any saved backlog."""
    cursor = journal_cursor(db)
    url = stream_path(pot, source) + "/events"
    response = http.get(url, params={"after": cursor, "limit": 100})
    response.raise_for_status()
    return publish_page(db, response.json(), cursor, source, propose, verify)


def publish_page(db, page, cursor, source, propose, verify, *, stopping=None):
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
        for event in events:
            merge_operation(event, source)
            db.execute(
                "INSERT INTO work(event_id,event) VALUES (?,?) ON CONFLICT(event_id) DO NOTHING",
                (event["event_id"], json.dumps(event)),
            )
        db.execute("UPDATE progress SET cursor=? WHERE id=1", (next_cursor,))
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
