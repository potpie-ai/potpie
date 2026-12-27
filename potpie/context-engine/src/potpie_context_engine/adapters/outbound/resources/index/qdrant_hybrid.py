"""SQLite BM25 and durable embedding cache, with exact cosine search in Qdrant.

Qdrant is embedded Qdrant Edge by default, or a service when
``CONTEXT_ENGINE_QDRANT_URL`` is set; both implement ``QdrantStore``. The store
receives vectors, an index namespace, and pot/document identifiers. SQLite owns
source text, point lifetimes and the retry log, so an unavailable store leaves
lexical retrieval usable and publication resumes without re-embedding.
"""

from __future__ import annotations

import dataclasses
import logging
import math
import os
import sqlite3
import threading
import time
from collections import deque
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from potpie_context_engine.core.ports.resource_index import (
    DEFAULT_DRAIN_BUDGET,
    DrainReport,
    IndexCapabilities,
    ResourceIndexStatus,
)
from potpie_context_engine.core.search_profile import annotate, statement
from . import qdrant_sync as sync
from .qdrant_embedded import QdrantEmbedded
from .qdrant_http import QdrantHttp
from .qdrant_store import QdrantError, QdrantStore
from .sqlite_fts import (
    MATCH_MODE_DISABLED,
    ArmMatch,
    SqliteFtsResourceIndex,
    WINDOW_KIND_SECTION,
    _clean_snippet,
    iter_window_texts,
    read_rows,
    write_rows,
)

EMBED_BATCH = 64
#: Point ids resolved per statement, under SQLite's oldest bound-variable limit.
_RESOLVE_BATCH = 500
SEARCHES_BESIDE_IMPORT = 2
"""Searches embedded Qdrant runs at once while documents are being imported.

Measured with eight callers on 100,000 documents: unlimited, an import runs
at 28 documents a second beside 49 searches a second; limited to four, 66
beside 41; to two, 109 beside 38; to one, 180 beside 26. The callers' p95
stays near 520 ms down to two and rises to 718 ms at one.
"""
IMPORT_GAP_SECONDS = 0.25
"""How long after one document is imported the next is still expected."""
#: How often a read may re-probe a store that failed. The drain probes on
#: every pass, so this only bounds recovery where no drain is running.
HEALTH_RETRY_SECONDS = 30.0
pack_vector = sync.pack_vector
logger = logging.getLogger(__name__)


class _ImportPriority:
    """Admits few searches at a time while documents are being imported.

    A search of embedded Qdrant holds the GIL through its vector query, and
    an import has to win the GIL back after every SQLite statement. Eight
    searching threads therefore slow one importing thread far more than they
    slow each other. While an import is running, waiting for the index, or
    ended less than ``IMPORT_GAP_SECONDS`` ago, ``SEARCHES_BESIDE_IMPORT``
    searches run and the rest wait their turn in arrival order. Searches
    already running when an import starts count against that number.

    The gap is how long the limit outlasts an import, not a bound on a wait:
    a queued search is admitted when a running one finishes, or within two
    gaps of the last import ending. Two searches that hang hold up the queue
    for as long as imports keep coming.
    """

    def __init__(self) -> None:
        self._mutex = threading.Lock()
        self._importing = 0
        self._imported = float("-inf")
        self._searching = 0
        self._queued: deque[threading.Event] = deque()

    @contextmanager
    def importing(self) -> Iterator[None]:
        with self._mutex:
            self._importing += 1
        try:
            yield
        finally:
            with self._mutex:
                self._importing -= 1
                self._imported = time.monotonic()

    @contextmanager
    def searching(self) -> Iterator[None]:
        turn: threading.Event | None = None
        with self._mutex:
            self._admit()
            if self._limited() and self._searching >= SEARCHES_BESIDE_IMPORT:
                turn = threading.Event()
                self._queued.append(turn)
            else:
                self._searching += 1
        try:
            if turn is not None:
                # Nothing announces that the last import was the last one, so
                # the queue looks for itself.
                while not turn.wait(IMPORT_GAP_SECONDS):
                    with self._mutex:
                        self._admit()
            yield
        finally:
            with self._mutex:
                if turn is not None and not turn.is_set():
                    self._queued.remove(turn)
                else:
                    self._searching -= 1
                self._admit()

    def _limited(self) -> bool:
        return (
            self._importing > 0
            or time.monotonic() - self._imported < IMPORT_GAP_SECONDS
        )

    def _admit(self) -> None:
        """Give queued searches their turn. Call holding the mutex."""
        limited = self._limited()
        while self._queued and (
            not limited or self._searching < SEARCHES_BESIDE_IMPORT
        ):
            self._searching += 1
            self._queued.popleft().set()


@dataclass(frozen=True, slots=True)
class _EmbeddingBatch:
    embedded: int = 0
    skipped: int = 0
    attempted: int = 0
    last_window_id: int = 0
    failed: bool = False


@dataclass(slots=True)
class QdrantHybridResourceIndex(SqliteFtsResourceIndex):
    profile: str = "qdrant_hybrid"
    qdrant_url: str | None = field(
        default_factory=lambda: (
            (os.getenv("CONTEXT_ENGINE_QDRANT_URL") or "").strip() or None
        )
    )
    """A Qdrant service URL; ``None`` stores vectors in embedded Qdrant Edge."""
    qdrant_api_key: str | None = field(
        default_factory=lambda: os.getenv("CONTEXT_ENGINE_QDRANT_API_KEY"), repr=False
    )
    transport: QdrantStore | None = field(default=None, repr=False)
    _namespace: str = field(default="", init=False, repr=False)
    _health_error: str | None = field(
        default="Qdrant has not been checked", init=False, repr=False
    )
    _health_checked: float = field(default=float("-inf"), init=False, repr=False)
    _owns_transport: bool = field(default=False, init=False, repr=False)
    _stale_point_ids: set[str] = field(default_factory=set, init=False, repr=False)
    _prepared: dict[tuple[str, str | None], int] = field(
        default_factory=dict, init=False, repr=False
    )
    """Per collection and pot scope, the window id ``prepare_points`` resumes after.

    A cache, never the truth: this index lowers a mark when it writes a vector
    at or below it, and a drain pass that visits every pending window and
    still leaves work forgets the mark and scans again, which finds vectors
    written behind it by anything else.
    """
    _unacknowledged: set[str] = field(default_factory=set, init=False, repr=False)
    """Upload attempts whose failure could not be recorded; the drain retries."""

    _priority: _ImportPriority = field(
        default_factory=_ImportPriority, init=False, repr=False
    )

    def _reconcile_embedder(self, conn: sqlite3.Connection) -> None:
        self._namespace = sync.initialize(conn)
        with self._lock:
            # The base reconciler commits. Acquire the writer lock first so two
            # processes cannot make decisions from different metadata snapshots.
            conn.execute("BEGIN IMMEDIATE")
            try:
                name, dimensions = self._embedder_identity()
                if name is not None and not sync.model_matches(conn, name, dimensions):
                    conn.execute("UPDATE qdrant_windows SET skipped_collection=NULL")
                SqliteFtsResourceIndex._reconcile_embedder(self, conn)
                conn.commit()
            except BaseException:
                conn.rollback()
                raise

    @property
    def drain_when_unavailable(self) -> bool:
        if self.embedder is not None:
            return True
        conn = self._try_connect()
        if conn is None:
            return False
        with self._lock:
            return bool(
                conn.execute("SELECT EXISTS(SELECT 1 FROM qdrant_points)").fetchone()[0]
            ) or bool(
                sync.pending_delete_count(
                    conn, destination=self.destination, pot_id=None
                )
            )

    @property
    def destination(self) -> str:
        """The active store: ``embedded`` or the service URL."""
        return self.qdrant_url.rstrip("/") if self.qdrant_url else sync.EMBEDDED

    @property
    def collection(self) -> str:
        name, dimensions = self._embedder_identity()
        return sync.collection_name(
            self._namespace, name or "none", dimensions or 0, self.destination
        )

    def _client(self) -> QdrantStore:
        if self.transport is None:
            # Searches run without the writer lock, so two first searches could
            # each open embedded Qdrant and leak the loser's file lock.
            with self._lock:
                if self.transport is None:
                    if self.qdrant_url:
                        self.transport = QdrantHttp(
                            self.qdrant_url, self.qdrant_api_key
                        )
                    else:
                        self.transport = QdrantEmbedded(self.home / "index" / "qdrant")
                    self._owns_transport = True
        return self.transport

    def _failed(self, error: QdrantError) -> str:
        self._health_error = f"{error}; only lexical retrieval is available"
        self._health_checked = time.monotonic()
        return self._health_error

    def _vector_error(self, *, refresh: bool = False) -> str | None:
        name, dimensions = self._embedder_identity()
        if name is None or dimensions is None or dimensions < 1:
            self._health_error = (
                "no valid embedder is wired; only lexical retrieval is available"
            )
            return self._health_error
        conn = self._try_connect()
        if conn is None:
            return self._open_error or "index database unavailable"
        age = time.monotonic() - self._health_checked
        if refresh or (self._health_checked == float("-inf") and self._health_error):
            # The drain, and the first check ever, wait for the answer.
            self._lock.acquire()
        else:
            # A search must not queue behind an import or the drain to learn
            # what it already knows. Outside the drain, a healthy store is not
            # probed again: a failed query marks it unhealthy, and only then
            # may a read retry, rate-limited and only when no writer holds the
            # index.
            if self._health_error is None:
                # Cached health does not see another adapter switching the
                # model; the stored identity does, for one read of two rows.
                if self._model_current(name, dimensions):
                    return None
                return self._failed(
                    QdrantError("resource embedder changed; reopen the index")
                )
            if age < HEALTH_RETRY_SECONDS:
                return self._health_error
            if not self._lock.acquire(blocking=False):
                return self._health_error
        try:
            if not sync.model_matches(conn, name, dimensions):
                return self._failed(
                    QdrantError("resource embedder changed; reopen the index")
                )
            # Search already holds a SQLite snapshot; never open a nested write
            # transaction or repeat a health probe inside that snapshot.
            if conn.in_transaction:
                return self._health_error
            collection = self.collection
            try:
                client = self._client()
            except QdrantError as exc:
                return self._failed(exc)
        finally:
            self._lock.release()

        def before_create() -> None:
            with self._lock, sync.write_transaction(conn):
                sync.mark_collection_created(conn, collection)

        try:
            client.ensure_collection(collection, dimensions, on_missing=before_create)
        except (QdrantError, sqlite3.Error) as exc:
            with self._lock:
                return self._failed(QdrantError(str(exc)))
        with self._lock:
            self._health_error = None
            self._health_checked = time.monotonic()
            return None

    def _model_current(self, name: str, dimensions: int) -> bool:
        """Whether the index still records this embedder, read without the lock."""
        try:
            checkout = self._checkout_reader()
        except sqlite3.Error:
            return True  # Cannot tell; the drain's refresh checks under the lock.
        with self._read_snapshot(checkout) as reader:
            return sync.model_matches(reader, name, dimensions)

    def capabilities(self) -> IndexCapabilities:
        vectors = self._vector_error() is None
        return IndexCapabilities(
            profile=self.profile,
            lexical=True,
            semantic=vectors,
            hybrid=vectors,
            snippets=True,
            incremental=True,
        )

    def search(self, **kwargs: Any) -> Any:
        if self.qdrant_url or self.embedder is None or self._health_error:
            # Only an embedded vector query holds this process's GIL: a service
            # answers outside it, and a keyword-only search never queries.
            return self._search(**kwargs)
        with self._priority.searching():
            return self._search(**kwargs)

    def _search(self, **kwargs: Any) -> Any:
        if self._vector_error():
            annotate(fallback_reason="vector_unavailable")
        conn = self._try_connect()
        result = SqliteFtsResourceIndex.search(self, **kwargs)
        if conn is None:
            return result
        self._rearm_stale_points(conn)
        # Health is shared, and searches no longer hold the lock: another
        # search may record a vector failure after this one got its hits. Only
        # a search whose vector arm did not answer reports lexical, and one
        # that could not read SQLite at all keeps its own diagnostic.
        if (
            self._health_error
            and not result.semantic_candidates
            and result.match_mode != MATCH_MODE_DISABLED
        ):
            result = dataclasses.replace(
                result, detail=self._health_error, match_mode="lexical"
            )
        return result

    def _rearm_stale_points(self, conn: sqlite3.Connection) -> None:
        # Cleanup must not make a read wait behind an import, the drain, or a
        # remote publication. Keep the ids for another search if a writer in
        # this process or another currently owns SQLite.
        if not self._stale_point_ids or not self._lock.acquire(blocking=False):
            return
        try:
            if conn is not self._conn:
                # Closed while this search ran; keep the ids for a later one.
                return
            stale = tuple(self._stale_point_ids)
            timeout = conn.execute("PRAGMA busy_timeout").fetchone()[0]
            try:
                conn.execute("PRAGMA busy_timeout=0")
                with sync.write_transaction(conn):
                    sync.rearm_deletes(conn, stale)
                self._stale_point_ids.difference_update(stale)
            except sqlite3.Error as exc:
                logger.debug("resource stale-point cleanup deferred: %s", exc)
            finally:
                conn.execute(f"PRAGMA busy_timeout={int(timeout)}")
        finally:
            self._lock.release()

    def _semantic_arm(
        self,
        conn: sqlite3.Connection,
        *,
        pot_id: str,
        query: str,
        limit: int,
        doc: str | None,
    ) -> dict[int, ArmMatch]:
        if not (query or "").strip() or self.embedder is None:
            return {}
        _, dimensions = self._embedder_identity()
        try:
            vector = list(self.embedder.embed(query))
            if (
                len(vector) != dimensions
                or not all(math.isfinite(v) for v in vector)
                or not any(vector)
            ):
                annotate(fallback_reason="invalid_embedding")
                return {}
        except Exception:  # A model error must not prevent lexical retrieval.
            annotate(fallback_reason="embedding_error")
            self._failed(QdrantError("resource query embedding failed"))
            return {}
        # The collection is named after this index's namespace and holds no
        # other's points, so the namespace is not a filter. As one, the store
        # tested it on every point of the pot: 15 of the 40 ms a pot of
        # 138,000 points took.
        match = {"pot_id": pot_id}
        if doc:
            match["doc"] = doc
        best: dict[int, ArmMatch] = {}
        page_size = max(64, limit * 4)
        offset = 0
        bound: int | None = None
        # Hits this snapshot cannot resolve. The drain may have published them
        # after the snapshot, so the bound does not count them; each one
        # extends it. Qdrant running out of points still ends the loop.
        unresolved = 0
        try:
            while len(best) < limit:
                # Only a page after the first needs to know where paging ends,
                # and counting a pot of 138,000 points took 9.5 ms a search.
                if offset and bound is None:
                    bound = self._point_bound(conn, pot_id)
                if bound is not None and offset >= bound + unresolved:
                    break
                with statement(
                    "qdrant",
                    "vector_page",
                    "POST /collections/{collection}/points/query",
                    limit=page_size,
                    offset=offset,
                    doc_filter=bool(doc),
                ) as span:
                    hits = self._client().query(
                        self.collection, vector, match, page_size, offset
                    )
                    if span:
                        span.set_attribute("rows_returned", len(hits))
                if not hits:
                    break
                # Resolved a slice at a time: the page is four times the
                # limit because several windows of a chunk can rank together,
                # and when they do not, its first slices already hold enough.
                for start in range(0, len(hits), limit):
                    if len(best) >= limit:
                        break
                    nearest = hits[start : start + limit]
                    live = self._resolve_points(
                        conn, pot_id, [str(hit["id"]) for hit in nearest]
                    )
                    for hit in nearest:
                        row = live.get(str(hit["id"]))
                        if row is None:
                            # A timed-out upsert may complete after a deletion
                            # ACK. Retained identities keep paging complete and
                            # let a later sighting durably request another
                            # delete.
                            self._stale_point_ids.add(str(hit["id"]))
                            unresolved += 1
                            continue
                        if doc and row["doc"] != doc:
                            continue
                        chunk_id = int(row["chunk_id"])
                        if chunk_id in best:
                            continue
                        best[chunk_id] = ArmMatch(
                            snippet="",
                            similarity=max(0.0, min(1.0, float(hit["score"]))),
                            window=int(row["window_id"]),
                        )
                        if len(best) >= limit:
                            break
                offset += len(hits)
                if len(hits) < page_size:
                    break
        except QdrantError as exc:
            annotate(fallback_reason="vector_query_error")
            self._failed(exc)
            return {}
        return best

    def _point_bound(self, conn: sqlite3.Connection, pot_id: str) -> int:
        """How many points the store can hold for a pot, live or stale.

        Every point we ever sent remains represented by current state or a
        retained tombstone, including acknowledged deletes. This gives
        pagination a finite upper bound without letting stale top hits hide
        live matches.
        """
        return self._search_rows(
            conn,
            "point_count",
            "SELECT (SELECT COUNT(*) FROM qdrant_points WHERE collection=? AND pot_id=?)"
            "+(SELECT COUNT(*) FROM qdrant_deletes WHERE collection=? AND pot_id=?)",
            (self.collection, pot_id, self.collection, pot_id),
        )[0][0]

    def _resolve_points(
        self, conn: sqlite3.Connection, pot_id: str, point_ids: Sequence[str]
    ) -> dict[str, Mapping[str, Any]]:
        """The live window behind each point id; a stale id has no entry.

        One statement per page of hits instead of one per hit.
        """
        template = (
            # CROSS JOIN and the unary plus pin the plan to one unique-index
            # probe per point id. Without statistics the planner prefers to
            # walk every window of the pot or every point of the collection.
            "SELECT p.point_id,w.id AS window_id,w.chunk_id,w.doc FROM qdrant_points p "
            "CROSS JOIN windows w ON w.id=p.window_id "
            "WHERE p.point_id IN ({ids}) AND +p.collection=? AND p.synced=1 "
            "AND p.embedding=w.embedding AND w.pot_id=? "
            "AND w.embedder=? AND w.dimensions=?"
        )
        live: dict[str, Mapping[str, Any]] = {}
        for start in range(0, len(point_ids), _RESOLVE_BATCH):
            batch = point_ids[start : start + _RESOLVE_BATCH]
            rows = self._search_rows(
                conn,
                "resolve_points",
                template.format(ids=",".join("?" * len(batch))),
                (*batch, self.collection, pot_id, *self._embedder_identity()),
                template=template,
                columns=("point_id", "window_id", "chunk_id", "doc"),
            )
            live.update((str(row["point_id"]), row) for row in rows)
        return live

    def _semantic_snippets(
        self, conn: sqlite3.Connection, matches: Mapping[int, ArmMatch]
    ) -> dict[int, ArmMatch]:
        """Quote the matched window of each returned hit.

        Only returned hits without a lexical snippet reach here, so the chunk
        bodies of the rest of the candidate pool are never read.
        """
        windows = {
            match.window: chunk_id
            for chunk_id, match in matches.items()
            if match.window is not None
        }
        if not windows:
            return {}
        template = (
            "SELECT w.id,w.kind,w.start,w.length,w.text,c.text AS body FROM windows w "
            "JOIN chunks c ON c.id=w.chunk_id WHERE w.id IN ({ids})"
        )
        rows = self._search_rows(
            conn,
            "window_snippets",
            template.format(ids=",".join("?" * len(windows))),
            list(windows),
            template=template,
            columns=("id", "kind", "start", "length", "text", "body"),
        )
        quoted: dict[int, ArmMatch] = {}
        for row in rows:
            chunk_id = windows[int(row["id"])]
            text = (
                str(row["text"] or "")
                if row["kind"] == WINDOW_KIND_SECTION
                else str(row["body"])[
                    int(row["start"]) : int(row["start"]) + int(row["length"])
                ]
            )
            quoted[chunk_id] = dataclasses.replace(
                matches[chunk_id], snippet=_clean_snippet(text)
            )
        return quoted

    def _drain_batch(
        self,
        conn: sqlite3.Connection,
        *,
        pot_id: str | None,
        size: int,
        after_id: int = 0,
    ) -> _EmbeddingBatch:
        scope = " AND w.pot_id=?" if pot_id else ""
        params: list[Any] = [self.collection, after_id]
        if pot_id:
            params.append(pot_id)
        params.append(size)
        # Both partial indexes list only pending windows, in id order.
        pending = "windows_pending" if pot_id else "windows_pending_id"
        with self._lock:
            # One step for the batch and one for its vectors below, where a
            # step per window kept the index from imports: see ``write_rows``.
            rows = read_rows(
                conn,
                "SELECT w.id,w.chunk_id,w.kind,w.start,w.length,w.text,i.token,"
                f"c.text AS body FROM windows w INDEXED BY {pending} "
                "JOIN qdrant_windows i ON i.window_id=w.id JOIN chunks c ON c.id=w.chunk_id "
                "WHERE w.embedding IS NULL AND i.skipped_collection IS NOT ? AND w.id>?"
                + scope
                + " ORDER BY w.id LIMIT ?",
                params,
                ("id", "chunk_id", "kind", "start", "length", "text", "token", "body"),
            )
        if not rows:
            return _EmbeddingBatch()
        rows.sort(key=lambda row: row["id"])
        texts = list(
            iter_window_texts(
                rows, bodies={int(r["chunk_id"]): str(r["body"]) for r in rows}
            )
        )
        name, dimensions = self._embedder_identity()

        def validate(vector: Any) -> bytes:
            blob = pack_vector(vector)
            if not any(sync.unpack_vector(blob, dimensions)):
                raise ValueError("zero embedding has no cosine similarity")
            return blob

        try:
            vectors = list(self.embedder.embed_many(texts))
            if len(vectors) != len(rows):
                raise ValueError("incomplete embedding batch")
        except Exception:
            vectors = [None] * len(rows)
        completed: list[tuple[dict[str, Any], bytes | None]] = []
        failed = False
        for row, text, vector in zip(rows, texts, vectors, strict=True):
            try:
                blob = validate(vector)
            except (TypeError, ValueError, OverflowError, QdrantError):
                # A partial/malformed batch can be a batching defect. Retry that
                # input alone before deciding that its vector is unusable.
                try:
                    vector = self.embedder.embed(text)
                except Exception:
                    # Raised model errors may be transient: leave this row
                    # pending, but retain successful siblings from this batch.
                    failed = True
                    continue
                try:
                    blob = validate(vector)
                except (TypeError, ValueError, OverflowError, QdrantError):
                    blob = None
            completed.append((row, blob))
        updated = skipped = 0
        with self._lock, sync.write_transaction(conn):
            if not sync.model_matches(conn, name, dimensions):
                raise QdrantError("resource embedder changed; reopen the index")
            for row, blob in completed:
                if blob is None:
                    skipped += conn.execute(
                        "UPDATE qdrant_windows SET skipped_collection=? "
                        "WHERE window_id=? AND token=? AND EXISTS(SELECT 1 FROM windows "
                        "WHERE id=qdrant_windows.window_id AND embedding IS NULL)",
                        (self.collection, row["id"], row["token"]),
                    ).rowcount
            # A window replaced since the batch was read has another token.
            updated = write_rows(
                conn,
                "WITH batch(id,token,embedding,embedder,dimensions) AS (VALUES {rows}) "
                "UPDATE windows SET (embedding,embedder,dimensions)="
                "(SELECT embedding,embedder,dimensions FROM batch "
                "WHERE batch.id=windows.id) "
                "WHERE id IN (SELECT batch.id FROM batch JOIN qdrant_windows i "
                "ON i.window_id=batch.id AND i.token=batch.token) "
                "AND embedding IS NULL",
                [
                    (row["id"], row["token"], blob, name, dimensions)
                    for row, blob in completed
                    if blob is not None
                ],
            )
            if updated:
                self._vectors_added(int(rows[0]["id"]))
        return _EmbeddingBatch(
            embedded=updated,
            skipped=skipped,
            attempted=len(rows),
            last_window_id=int(rows[-1]["id"]),
            failed=failed,
        )

    def drain(
        self, *, pot_id: str | None = None, budget: int = DEFAULT_DRAIN_BUDGET
    ) -> DrainReport:
        started = time.monotonic()
        embedded = batches = processed = 0
        conn = self._try_connect()
        if self.embedder is None:
            # Removing a document must remove its remote projection even after
            # embedding has been disabled. No health probe/collection creation is
            # necessary: each durable tombstone already names its collection and,
            # through it, the store that must confirm the removal.
            error = None
            if conn is not None and budget > 0:
                try:
                    self._reconcile_unacknowledged(conn)
                    processed += sync.delete_pending(
                        conn,
                        self._client(),
                        destination=self.destination,
                        pot_id=pot_id,
                        size=budget,
                        lock=self._lock,
                    )
                except QdrantError as exc:
                    error = self._failed(exc)
            remaining = self.pending_count(pot_id=pot_id)
            self._compact(processed, remaining, error)
            return DrainReport(
                profile=self.profile,
                remaining=remaining,
                elapsed_ms=int((time.monotonic() - started) * 1000),
                detail=error,
                processed=processed,
            )
        error = self._vector_error(refresh=True)
        spare = 0
        if error is None and conn is not None and budget > 0:
            try:
                # Each category has a finite budget, so deletion/migration cannot
                # starve embedding or make a pass run indefinitely.
                self._reconcile_unacknowledged(conn)
                processed += sync.delete_pending(
                    conn,
                    self._client(),
                    destination=self.destination,
                    pot_id=pot_id,
                    size=budget,
                    lock=self._lock,
                )
                attempted = after_id = 0
                while attempted < budget:
                    batch = self._drain_batch(
                        conn,
                        pot_id=pot_id,
                        size=min(EMBED_BATCH, budget - attempted),
                        after_id=after_id,
                    )
                    # Visit each row at most once in this pass. Retryable model
                    # failures must not hide later rows or consume an unbounded
                    # number of attempts within a finite drain budget.
                    attempted += batch.attempted
                    after_id = batch.last_window_id
                    embedded += batch.embedded
                    processed += batch.embedded + batch.skipped
                    if batch.attempted:
                        batches += 1
                    if batch.failed:
                        error = self._failed(
                            QdrantError("resource batch embedding failed")
                        )
                    if not batch.attempted:
                        break
                published, failure = self._publish_pending(
                    conn, pot_id=pot_id, budget=budget
                )
                processed += published
                if failure is not None:
                    error = self._failed(failure)
                else:
                    # Publication's own unused budget: a window that keeps
                    # failing to embed must not keep a stranded vector from
                    # its point. The rescan runs only when one is stranded.
                    spare = budget - published
            except QdrantError as exc:
                error = self._failed(exc)
        remaining, stranded = self._pending(pot_id, stranded=bool(spare))
        if stranded and self._forget_mark(pot_id):
            # Every pending window was visited and publication stopped early,
            # yet a window with a vector has no point. A vector written behind
            # the mark, by a repair or another process, is the case this pass
            # can still finish, even when an unrelated window failed to embed.
            # Windows an import added meanwhile are not: the rescan reads every
            # window, two seconds of it on 100,000 documents.
            published, failure = self._publish_pending(
                conn, pot_id=pot_id, budget=spare
            )
            processed += published
            if failure is not None:
                error = self._failed(failure)
            remaining = self.pending_count(pot_id=pot_id)
        self._compact(processed, remaining, error)
        return DrainReport(
            profile=self.profile,
            embedded=embedded,
            remaining=remaining,
            batches=batches,
            elapsed_ms=int((time.monotonic() - started) * 1000),
            detail=error,
            processed=processed,
        )

    def _publish_pending(
        self, conn: sqlite3.Connection, *, pot_id: str | None, budget: int
    ) -> tuple[int, QdrantError | None]:
        """Give embedded windows their points and send up to ``budget`` of them.

        Returns how many points the store acknowledged, and the error that
        stopped publication if one did: batches acknowledged before a failure
        are searchable and count as progress.

        Only the bookkeeping holds the index lock; the upload itself does not,
        so searches and imports never wait on Qdrant.
        """
        name, dimensions = self._embedder_identity()
        mark = (self.collection, pot_id)
        published = 0
        try:
            while published < budget:
                size = min(EMBED_BATCH, budget - published)
                with self._lock:
                    self._prepared[mark] = sync.prepare_points(
                        conn,
                        collection=self.collection,
                        destination=self.destination,
                        model=name,
                        dimensions=dimensions,
                        pot_id=pot_id,
                        size=size,
                        after_id=self._prepared.get(mark, 0),
                    )
                count = sync.publish(
                    conn,
                    self._client(),
                    collection=self.collection,
                    namespace=self._namespace,
                    model=name,
                    dimensions=dimensions,
                    pot_id=pot_id,
                    size=size,
                    lock=self._lock,
                    unacknowledged=self._unacknowledged,
                )
                if not count:
                    break
                published += count
        except QdrantError as exc:
            return published, exc
        return published, None

    def _forget_mark(self, pot_id: str | None) -> bool:
        """Drop the resume mark for a scope; whether there was one to drop."""
        with self._lock:
            return bool(self._prepared.pop((self.collection, pot_id), 0))

    def _vectors_added(self, first_window_id: int) -> None:
        """Windows from ``first_window_id`` up gained vectors and need points."""
        for mark, window_id in self._prepared.items():
            if window_id >= first_window_id:
                self._prepared[mark] = first_window_id - 1

    def _reconcile_unacknowledged(self, conn: sqlite3.Connection) -> None:
        if not self._unacknowledged:
            return
        try:
            sync.reconcile_attempts(conn, self._unacknowledged, lock=self._lock)
        except sqlite3.Error as exc:
            raise QdrantError(f"upload record still unavailable: {exc}") from exc

    def _compact(self, processed: int, remaining: int, error: str | None) -> None:
        """Compact the vector store once a pass's writes have settled.

        Only after a pass that did work and left nothing pending, so a large
        import compacts once at its end instead of after every budget. A
        compaction failure leaves vectors searchable, so it is logged, not
        reported as unavailability.
        """
        if not processed or remaining or error:
            return
        try:
            self._client().optimize()
        except QdrantError as exc:
            logger.warning("resource vector store compaction failed: %s", exc)

    def index_document(self, **kwargs: Any) -> Any:
        with self._priority.importing():
            report = SqliteFtsResourceIndex.index_document(self, **kwargs)
        if self.embedder is not None and report.windows:
            return dataclasses.replace(report, pending_embeddings=report.windows)
        return report

    def _pending_document_windows(
        self, conn: sqlite3.Connection, pot_id: str, doc: str
    ) -> int:
        if self.embedder is None:
            return 0
        return sync.pending_window_count(
            conn, collection=self.collection, pot_id=pot_id, doc=doc
        )

    def pending_count(self, *, pot_id: str | None = None) -> int:
        return self._pending(pot_id)[0]

    def _pending(
        self, pot_id: str | None, *, stranded: bool = False
    ) -> tuple[int, int]:
        """Work left for the drain and, if asked, how much no batch will reach.

        Counted on a read snapshot, not under the index lock. The drain asks
        after every pass and the count reads an index entry per window: 81 ms
        on 100,000 documents, during which no import could start.
        """
        conn = self._try_connect()
        if conn is None:
            return 0, 0
        # An unrecorded upload outcome is outstanding work until the drain
        # records it.
        unrecorded = len(self._unacknowledged)

        def count(reader: sqlite3.Connection) -> tuple[int, int]:
            deletes = unrecorded + sync.pending_delete_count(
                reader, destination=self.destination, pot_id=pot_id
            )
            if self.embedder is None:
                return deletes, 0
            scope = {"collection": self.collection, "pot_id": pot_id}
            windows = sync.pending_window_count(reader, **scope)
            reachable = (
                sync.reachable_window_count(reader, **scope)
                if stranded and windows
                else windows
            )
            return windows + deletes, max(0, windows - reachable)

        try:
            checkout = self._checkout_reader()
        except sqlite3.Error:
            # For example, out of file descriptors: status and the drain's
            # report still need the count, so take it on the writer, in one
            # read transaction so the separate counts agree.
            with self._lock:
                conn.execute("BEGIN")
                try:
                    return count(conn)
                finally:
                    conn.rollback()
        with self._read_snapshot(checkout) as reader:
            return count(reader)

    def status(self, *, pot_id: str | None = None) -> ResourceIndexStatus:
        report = SqliteFtsResourceIndex.status(self, pot_id=pot_id)
        reason = self._vector_error()
        if reason and report.ready:
            return dataclasses.replace(
                report, detail="; ".join(p for p in (reason, report.detail) if p)
            )
        return report

    def close(self) -> None:
        with self._lock:
            SqliteFtsResourceIndex.close(self)
            if self._owns_transport and self.transport is not None:
                self.transport.close()
                self.transport = None
                self._owns_transport = False
            self._health_checked = float("-inf")
            self._prepared.clear()


__all__ = ["EMBED_BATCH", "QdrantHybridResourceIndex", "pack_vector"]
