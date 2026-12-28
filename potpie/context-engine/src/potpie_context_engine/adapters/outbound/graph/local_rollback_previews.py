"""Durable immutable preview metadata, separate from the rebuildable index."""

import asyncio
import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from potpie_context_engine.core.graph_journal import (
    JournalError,
    decode_journal,
    journal_hash,
    journal_json,
)

# Kept past expiry so a retried apply can still replay its committed receipt.
_RETENTION_SECONDS = 24 * 60 * 60


class LocalRollbackPreviews:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        # Autocommit mode, so the explicit transaction also covers the schema
        # change: concurrent starts serialize and a cut-off migration reruns.
        with closing(sqlite3.connect(path, timeout=30, isolation_level=None)) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS rollback_previews (id TEXT PRIMARY KEY, pot TEXT NOT NULL, payload TEXT NOT NULL, hash TEXT NOT NULL, expires REAL)"
                )
                columns = {
                    row[1]
                    for row in conn.execute("PRAGMA table_info(rollback_previews)")
                }
                if "expires" not in columns:
                    # Older stores have no expiry; start their retention clock now.
                    conn.execute(
                        "ALTER TABLE rollback_previews ADD COLUMN expires REAL"
                    )
                    conn.execute(
                        "UPDATE rollback_previews SET expires=? WHERE expires IS NULL",
                        (time.time(),),
                    )
                conn.execute("COMMIT")
            except BaseException:
                conn.execute("ROLLBACK")
                raise

    async def put_async(self, preview, request):
        raw, digest = journal_json((preview, request)), journal_hash((preview, request))

        def write():
            with closing(sqlite3.connect(self.path, timeout=30)) as conn, conn:
                conn.execute(
                    "DELETE FROM rollback_previews WHERE expires < ?",
                    (time.time() - _RETENTION_SECONDS,),
                )
                conn.execute(
                    "INSERT INTO rollback_previews VALUES (?,?,?,?,?)",
                    (
                        preview.preview_id,
                        preview.pot_id,
                        raw,
                        digest,
                        preview.expires_at.timestamp(),
                    ),
                )

        await asyncio.to_thread(write)

    async def get_async(self, *, preview_id, pot_id):
        def read():
            with closing(sqlite3.connect(self.path, timeout=30)) as conn:
                row = conn.execute(
                    "SELECT payload,hash FROM rollback_previews WHERE id=? AND pot=?",
                    (preview_id, pot_id),
                ).fetchone()
            if row is None:
                return None
            result = decode_journal(json.loads(row[0]))
            if journal_hash(result) != row[1]:
                raise JournalError("persisted rollback preview hash mismatch")
            return result

        return await asyncio.to_thread(read)
