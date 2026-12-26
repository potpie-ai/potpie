"""Projection consistency under outages, retries, replacement and concurrency."""

from __future__ import annotations

import dataclasses
import errno
import math
import os
import sqlite3
import threading
from unittest.mock import Mock

import pytest

from potpie_context_engine.adapters.outbound.resources.index import (
    qdrant_hybrid,
    qdrant_sync,
    sqlite_fts,
)
from potpie_context_engine.adapters.outbound.resources.index.qdrant_embedded import (
    QdrantEmbedded,
)
from potpie_context_engine.adapters.outbound.resources.index.qdrant_hybrid import (
    QdrantHybridResourceIndex,
)
from potpie_context_engine.adapters.outbound.resources.index.qdrant_http import (
    QdrantError,
)
from potpie_context_engine.adapters.outbound.resources.index.qdrant_sync import (
    pack_vector,
)
from potpie_context_engine.adapters.outbound.resources.index.sqlite_fts import (
    SqliteFtsResourceIndex,
)
from potpie_context_engine.application.services.resource_facade import ResourceFacade
from potpie_context_engine.testing.conformance import build_conformance_document


class Embedder:
    name = "test-v1"
    dimensions = 3
    calibrated = True

    def __init__(self):
        self.calls = 0
        self.on_embed = None

    def embed(self, text):
        return [1.0, 1.0 if "quota" in text.lower() else 0.0, 0.5]

    def embed_many(self, texts):
        self.calls += 1
        vectors = [self.embed(text) for text in texts]
        if self.on_embed:
            action, self.on_embed = self.on_embed, None
            action()
        return vectors


class FakeQdrant:
    """A stateful remote double: errors can happen after the remote commit."""

    def __init__(self):
        self.collections = {}
        self.offline = False
        self.lose_upsert_ack = False
        self.lose_create_ack = False
        self.lose_delete_ack = False
        self.upserts = []
        self.queries = []
        self.optimizes = 0

    def optimize(self):
        self.check()
        self.optimizes += 1

    def check(self):
        if self.offline:
            raise QdrantError("Qdrant service could not be reached")

    def ensure_collection(self, name, dimensions, *, on_missing=None):
        self.check()
        missing = name not in self.collections
        if missing:
            if on_missing:
                on_missing()
            self.collections[name] = {}
            if self.lose_create_ack:
                self.lose_create_ack = False
                raise QdrantError("Qdrant request timed out")
        return missing

    def upsert(self, collection, points):
        self.check()
        if points:
            self.upserts.append([p["id"] for p in points])
        self.collections[collection].update({p["id"]: p for p in points})
        if self.lose_upsert_ack:
            self.lose_upsert_ack = False
            raise QdrantError("Qdrant request timed out")

    def delete(self, collection, point_ids):
        self.check()
        for point_id in point_ids:
            self.collections.get(collection, {}).pop(point_id, None)
        if self.lose_delete_ack:
            self.lose_delete_ack = False
            raise QdrantError("Qdrant request timed out")

    def query(self, collection, vector, match, limit, offset=0):
        self.check()
        self.queries.append((match, offset))
        points = [
            p
            for p in self.collections[collection].values()
            if all(p["payload"].get(key) == value for key, value in match.items())
        ]

        def cosine(other):
            return sum(a * b for a, b in zip(vector, other)) / math.sqrt(
                sum(a * a for a in vector) * sum(b * b for b in other)
            )

        hits = [
            {"id": p["id"], "score": cosine(p["vector"]), "payload": p["payload"]}
            for p in points
        ]
        return sorted(hits, key=lambda h: -h["score"])[offset : offset + limit]


def make_index(tmp_path, remote=None, embedder=None):
    return QdrantHybridResourceIndex(
        home=tmp_path, transport=remote or FakeQdrant(), embedder=embedder or Embedder()
    )


def import_doc(index, *, pot="p", doc="guide", text=None):
    manifest, chunks = build_conformance_document(pot_id=pot, doc=doc)
    if text:
        chunks = tuple(
            dataclasses.replace(c, text=text, chars=len(text), revision=2)
            for c in chunks
        )
        manifest = dataclasses.replace(
            manifest,
            revision=2,
            sections=tuple(
                dataclasses.replace(section, summary=text)
                for section in manifest.sections
            ),
        )
    return index.index_document(pot_id=pot, manifest=manifest, chunks=chunks)


def test_offline_then_recovery_keeps_lexical_and_reports_backlog(tmp_path):
    remote = FakeQdrant()
    remote.offline = True
    index = make_index(tmp_path, remote)
    import_doc(index)
    assert not index.capabilities().semantic
    assert index.search(pot_id="p", query="ERR_QUOTA_EXCEEDED").hits
    assert "lexical" in index.status().detail
    report = index.drain()
    assert report.remaining == 5 and report.detail
    remote.offline = False
    assert index.drain().remaining == 0
    assert index.capabilities().semantic
    assert index.search(pot_id="p", query="quota").semantic_candidates == 3


def test_lost_upsert_ack_reuses_the_same_ids_and_cached_embeddings(tmp_path):
    index = make_index(tmp_path)
    import_doc(index)
    index.transport.lose_upsert_ack = True
    first = index.drain()
    ids = set(index.transport.collections[index.collection])
    assert first.embedded == 5 and first.remaining == 5 and first.detail
    assert index.drain().remaining == 0
    assert set(index.transport.collections[index.collection]) == ids
    assert index.transport.upserts[-1] == index.transport.upserts[-2]
    assert index.embedder.calls == 1


@pytest.mark.parametrize("lost_ack", [False, True])
def test_unchanged_import_reports_pending_upload_and_wakes_worker(
    tmp_path, monkeypatch, lost_ack
):
    from potpie_context_engine.adapters.outbound.resources.local_resource_store import (
        LocalResourceStore,
    )

    index = make_index(tmp_path)
    worker = Mock()
    facade = ResourceFacade(
        store=LocalResourceStore(home=tmp_path), index=index, drain=worker
    )
    files = {
        "meta.json": '{"sections":[{"slug":"body","content_hash":"a","chunks":[{"seq":0,"label":"Body"}]}]}',
        "body/0000.txt": "quotamarker",
    }

    def fail_before_upload(*_args, **_kwargs):
        raise QdrantError("could not prepare upload")

    try:
        first = facade.import_dir(pot_id="p", slug="guide", files=files)
        with monkeypatch.context() as patch:
            if lost_ack:
                index.transport.lose_upsert_ack = True
            else:
                patch.setattr(qdrant_sync, "prepare_points", fail_before_upload)
            failed = index.drain()
        assert failed.embedded == failed.remaining == first.index.pending_embeddings
        assert failed.detail
        import_doc(index, doc="unrelated")
        worker.reset_mock()

        retried = facade.import_dir(pot_id="p", slug="guide", files=files)

        assert retried.manifest.revision == first.manifest.revision
        assert retried.index.pending_embeddings == failed.remaining
        worker.signal.assert_called_once_with()
        assert index.pending_count(pot_id="p") > failed.remaining
        index.drop_document(pot_id="p", slug="unrelated")
        assert index.drain().remaining == 0
        assert index.embedder.calls == 1
        worker.reset_mock()
        assert (
            facade.import_dir(
                pot_id="p", slug="guide", files=files
            ).index.pending_embeddings
            == 0
        )
        worker.signal.assert_not_called()
    finally:
        index.close()


def test_collection_recreation_and_lost_create_ack_republish_without_embedding(
    tmp_path,
):
    index = make_index(tmp_path)
    import_doc(index)
    index.drain()
    old_ids = set(index.transport.collections[index.collection])
    del index.transport.collections[index.collection]
    index.transport.lose_create_ack = True
    assert index.drain().remaining == 5
    index.close()
    resumed = make_index(tmp_path, index.transport, index.embedder)
    assert resumed.drain().remaining == 0
    assert set(resumed.transport.collections[resumed.collection]) == old_ids
    assert resumed.embedder.calls == 1


def test_wait_republishes_all_cached_vectors_after_collection_loss(tmp_path):
    index = make_index(tmp_path)
    import_doc(index)
    index.drain()
    del index.transport.collections[index.collection]
    facade = ResourceFacade(store=None, index=index)

    report = facade.index_build(pot_id="p", budget=2, wait=True)

    assert report.remaining == 0
    assert report.embedded == 0
    assert len(index.transport.collections[index.collection]) == 5
    assert index.embedder.calls == 1


def test_unchanged_import_keeps_vectors_and_failed_rebuild_keeps_search(
    tmp_path, monkeypatch
):
    from potpie_context_engine.adapters.outbound.resources.local_resource_store import (
        LocalResourceStore,
    )

    index = make_index(tmp_path)
    store = LocalResourceStore(home=tmp_path)
    facade = ResourceFacade(store=store, index=index)
    files = {
        "meta.json": '{"sections":[{"slug":"body","content_hash":"a","chunks":[{"seq":0,"label":"Body"}]}]}',
        "body/0000.txt": "quotamarker",
    }
    try:
        assert (
            facade.import_dir(pot_id="p", slug="guide", files=files).manifest.revision
            == 1
        )
        pending = index.pending_count(pot_id="p")
        assert pending > 0
        repeated = facade.import_dir(pot_id="p", slug="guide", files=files)
        assert repeated.index.pending_embeddings == pending
        assert facade.index_build(pot_id="p", wait=True).remaining == 0
        with monkeypatch.context() as patch:

            def fail_read(self, **kwargs):
                raise OSError("temporarily unavailable")

            patch.setattr(LocalResourceStore, "get_many", fail_read)
            with pytest.raises(OSError, match="temporarily unavailable"):
                facade.index_rebuild(pot_id="p", doc="guide")
        assert (
            facade.import_dir(pot_id="p", slug="guide", files=files).manifest.revision
            == 1
        )
        assert index.pending_count(pot_id="p") == 0
        assert index.embedder.calls == 1
        assert index.search(pot_id="p", query="quotamarker").hits[0].revision == 1
        [rebuilt] = facade.index_rebuild(pot_id="p", doc="guide")
        assert rebuilt.pending_embeddings > 0
    finally:
        index.close()


@pytest.mark.parametrize("embeddings_enabled", [False, True])
def test_wait_deletes_all_tombstones_across_multiple_budgets(
    tmp_path, embeddings_enabled
):
    index = make_index(tmp_path)
    import_doc(index)
    index.drain()
    collection = index.collection
    index.drop_document(pot_id="p", slug="guide")
    if not embeddings_enabled:
        index.embedder = None
    facade = ResourceFacade(store=None, index=index)

    report = facade.index_build(pot_id="p", budget=2, wait=True)

    assert report.remaining == 0
    assert report.embedded == 0
    assert not index.transport.collections[collection]


def test_wait_returns_when_qdrant_cannot_make_progress(tmp_path):
    index = make_index(tmp_path)
    import_doc(index)
    index.transport.offline = True
    facade = ResourceFacade(store=None, index=index)

    report = facade.index_build(pot_id="p", budget=2, wait=True)

    assert report.remaining == 5
    assert report.detail
    assert report.processed == 0
    assert not index.transport.upserts


def test_wait_finishes_terminal_skips_across_multiple_budgets(tmp_path):
    class InvalidEmbedder(Embedder):
        def embed(self, text):
            return [0, 0, 0]

    index = make_index(tmp_path, embedder=InvalidEmbedder())
    import_doc(index)
    facade = ResourceFacade(store=None, index=index)

    report = facade.index_build(pot_id="p", budget=2, wait=True)

    assert report.remaining == 0
    assert report.embedded == 0
    assert index.embedder.calls == 3
    assert not index.transport.upserts
    assert index.search(pot_id="p", query="ERR_QUOTA_EXCEEDED").hits


def test_replacement_reused_row_ids_cannot_match_old_vectors(tmp_path):
    index = make_index(tmp_path)
    import_doc(index)
    index.drain()
    before = set(index.transport.collections[index.collection])
    import_doc(index, text="replacement unrelated material")
    # Remote has all old points until the next drain, but SQLite invalidation
    # must make them ineligible immediately, even when row IDs are reused.
    result = index.search(pot_id="p", query="quota")
    assert result.semantic_candidates == 0
    assert index.pending_count() == 10
    assert index.drain().remaining == 0
    assert not before.intersection(index.transport.collections[index.collection])


def test_delete_lost_ack_is_durable_and_never_returns_removed_text(tmp_path):
    index = make_index(tmp_path)
    import_doc(index)
    index.drain()
    index.drop_document(pot_id="p", slug="guide")
    index.transport.lose_delete_ack = True
    assert index.drain().remaining == 5
    assert not index.search(pot_id="p", query="quota").hits
    assert index.drain().remaining == 0
    assert not index.transport.collections[index.collection]


def test_existing_sqlite_embeddings_migrate_without_reembedding(tmp_path):
    embedder = Embedder()
    old = SqliteFtsResourceIndex(home=tmp_path, embedder=embedder)
    import_doc(old)
    conn = old._connect()
    conn.execute(
        "UPDATE windows SET embedding=?,embedder=?,dimensions=?",
        (pack_vector([1, 0, 0]), embedder.name, 3),
    )
    conn.commit()
    old.close()
    index = make_index(tmp_path, embedder=embedder)
    report = index.drain()
    assert report.embedded == 0 and report.remaining == 0
    assert embedder.calls == 0
    assert len(index.transport.collections[index.collection]) == 5


def test_model_change_isolates_collections_and_old_process_cannot_write(tmp_path):
    first = make_index(tmp_path)
    import_doc(first)
    first.drain()
    old_collection = first.collection
    new_embedder = Embedder()
    new_embedder.name = "model-b"
    second = make_index(tmp_path, first.transport, new_embedder)
    second.status()
    assert second.collection != old_collection
    assert (
        first.drain().detail
        == "resource embedder changed; reopen the index; only lexical retrieval is available"
    )
    assert second.drain().remaining == 0
    assert not first.transport.collections[old_collection]
    assert second.search(pot_id="p", query="quota").semantic_candidates == 3


def test_embedding_snapshot_cannot_fill_a_replaced_window(tmp_path):
    index = make_index(tmp_path)
    import_doc(index)
    index.embedder.on_embed = lambda: import_doc(index, text="new replacement content")
    assert index.drain().embedded == 0
    assert index.pending_count() == 5
    assert index.drain().remaining == 0


def test_filters_and_namespaces_isolate_pots_documents_and_databases(tmp_path):
    remote = FakeQdrant()
    index = make_index(tmp_path / "one", remote)
    for pot, doc in [("p", "first"), ("p", "second"), ("other", "third")]:
        import_doc(index, pot=pot, doc=doc)
    index.drain()
    result = index.search(pot_id="p", doc="first", query="quota")
    assert result.semantic_candidates == 3
    assert {h.doc for h in result.hits} == {"first"}
    # A database's collection is its own, so the namespace is not a filter.
    assert remote.queries[-1][0] == {"pot_id": "p", "doc": "first"}
    other = make_index(tmp_path / "two", remote)
    import_doc(other)
    other.drain()
    assert index.collection != other.collection
    assert all(
        set(p["payload"]) == {"namespace", "pot_id", "doc"}
        for points in remote.collections.values()
        for p in points.values()
    )


def test_stale_top_results_are_paged_until_valid_points_are_found(tmp_path):
    index = make_index(tmp_path)
    # 65 old documents force more than one remote page after replacement.
    for n in range(65):
        import_doc(index, doc=f"old-{n}")
    while index.pending_count():
        index.drain()
    for n in range(65):
        index.drop_document(pot_id="p", slug=f"old-{n}")
    import_doc(index, doc="current")
    # Fill the new points directly to retain the deliberately stale remote set.
    conn = index._connect()
    index._drain_batch(conn, pot_id=None, size=64)
    from potpie_context_engine.adapters.outbound.resources.index import (
        qdrant_sync as sync,
    )

    sync.prepare_points(
        conn,
        collection=index.collection,
        destination=index.destination,
        model="test-v1",
        dimensions=3,
        pot_id=None,
        size=64,
    )
    sync.publish(
        conn,
        index.transport,
        collection=index.collection,
        namespace=index._namespace,
        model="test-v1",
        dimensions=3,
        pot_id=None,
        size=64,
    )
    result = index.search(pot_id="p", query="quota")
    assert result.semantic_candidates == 3
    assert len(index.transport.queries) >= 2


def test_two_writers_share_point_identity_and_do_not_duplicate_publications(tmp_path):
    remote = FakeQdrant()
    first = make_index(tmp_path, remote)
    import_doc(first)
    second = make_index(tmp_path, remote)
    second.status()
    errors = []

    def run(index):
        try:
            index.drain()
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=run, args=(index,)) for index in (first, second)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)
    assert not errors
    assert all(not t.is_alive() for t in threads)
    assert first.pending_count() == 0
    assert len(remote.collections[first.collection]) == 5
    assert first._namespace == second._namespace


def test_drain_budget_bounds_embedding_and_publication(tmp_path):
    index = make_index(tmp_path)
    import_doc(index)
    report = index.drain(budget=2)
    assert report.embedded == 2 and report.remaining == 3
    assert len(index.transport.collections[index.collection]) == 2
    assert index.drain(budget=0).remaining == 3


def test_switching_stores_republishes_what_each_store_missed(tmp_path):
    service, embedded = FakeQdrant(), FakeQdrant()
    embedder = Embedder()

    def open_index(url, remote):
        return QdrantHybridResourceIndex(
            home=tmp_path, transport=remote, embedder=embedder, qdrant_url=url
        )

    first = open_index("http://qdrant.example", service)
    import_doc(first, doc="a")
    assert first.drain().remaining == 0
    first.close()
    offline = open_index(None, embedded)
    import_doc(offline, doc="b")
    assert offline.drain().remaining == 0
    offline.close()
    calls = embedder.calls
    back = open_index("http://qdrant.example/", service)
    assert back.pending_count() > 0
    assert back.drain().remaining == 0
    assert embedder.calls == calls
    assert back.search(pot_id="p", doc="b", query="quota").semantic_candidates == 3


def test_unwritable_embedded_store_keeps_lexical_search(tmp_path):
    (tmp_path / "index").mkdir()
    (tmp_path / "index" / "qdrant").write_text("not a directory")
    index = QdrantHybridResourceIndex(
        home=tmp_path, embedder=Embedder(), qdrant_url=None
    )
    import_doc(index)
    result = index.search(pot_id="p", query="quota")
    assert result.match_mode == "lexical" and result.hits
    assert "cannot be opened" in index.status().detail
    index.close()


@pytest.mark.parametrize(
    ("before", "after"),
    [("http://qdrant.example", None), (None, "http://qdrant.example")],
    ids=["service-to-embedded", "embedded-to-service"],
)
def test_deletions_wait_for_the_store_that_holds_the_vectors(tmp_path, before, after):
    stores = {before: FakeQdrant(), after: FakeQdrant()}

    def open_index(url):
        return QdrantHybridResourceIndex(
            home=tmp_path, transport=stores[url], embedder=Embedder(), qdrant_url=url
        )

    first = open_index(before)
    import_doc(first)
    assert first.drain().remaining == 0
    held = first.collection
    first.close()
    second = open_index(after)
    assert second.drain().remaining == 0
    second.drop_document(pot_id="p", slug="guide")
    assert second.drain().remaining == 0
    assert not stores[after].collections[second.collection]
    # The previous store was never asked, so its deletion is not acknowledged.
    assert len(stores[before].collections[held]) == 5
    second.embedder = None
    assert second.drain().remaining == 0
    assert len(stores[before].collections[held]) == 5
    second.close()

    back = open_index(before)
    assert back.pending_count() == 5
    assert back.drain().remaining == 0
    assert not stores[before].collections[held]
    back.close()


def test_unreadable_embedded_shard_keeps_keyword_search(tmp_path, monkeypatch):
    # Simulate the denial: chmod does not bind root, and Windows ARM has no Edge.
    real_stat = os.stat

    def stat(path, *args, **kwargs):
        if os.path.basename(path) == "edge_config.json":
            raise PermissionError(errno.EACCES, "Permission denied", path)
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", stat)
    index = QdrantHybridResourceIndex(
        home=tmp_path, embedder=Embedder(), qdrant_url=None
    )
    import_doc(index)
    result = index.search(pot_id="p", query="quota")
    assert result.match_mode == "lexical" and result.hits
    assert "cannot be read" in index.status().detail
    index.close()


def test_shard_recovery_writes_sqlite_outside_the_shard_lock(tmp_path):
    """Recovery and cleanup must take SQLite, then the shard mutex.

    Cleanup holds the SQLite writer lock while deleting from the shard. If
    recovery held the shard mutex while waiting for SQLite, each would wait
    for the other until SQLite's busy timeout.
    """
    root, db = tmp_path / "qdrant", tmp_path / "index.sqlite3"
    recovering, cleaning = QdrantEmbedded(root), QdrantEmbedded(root)
    cleanup = sqlite3.connect(db, isolation_level=None, check_same_thread=False)
    cleanup.execute("CREATE TABLE marks(x)")
    recovered = threading.Event()

    def on_missing():
        recovered.set()
        conn = sqlite3.connect(db, timeout=10)
        conn.execute("INSERT INTO marks VALUES(1)")
        conn.commit()
        conn.close()

    cleanup.execute("BEGIN IMMEDIATE")
    try:

        def recover():
            try:
                recovering.ensure_collection("shard", 3, on_missing=on_missing)
            except QdrantError:
                pass  # No Edge on this platform; only the lock order matters.

        recovery = threading.Thread(target=recover)
        recovery.start()
        assert recovered.wait(5)
        deletion = threading.Thread(
            target=cleaning.delete,
            args=("shard", ["00000000-0000-0000-0000-000000000001"]),
        )
        deletion.start()
        deletion.join(2)
        assert not deletion.is_alive()
    finally:
        cleanup.execute("COMMIT")
    recovery.join(10)
    assert not recovery.is_alive()
    assert cleanup.execute("SELECT COUNT(*) FROM marks").fetchone()[0] == 1
    cleanup.close()
    cleaning.close()
    recovering.close()


def test_store_compacts_once_after_writes_settle(tmp_path):
    index = make_index(tmp_path)
    import_doc(index)
    assert index.drain(budget=2).remaining == 3
    assert index.transport.optimizes == 0
    assert index.drain().remaining == 0
    assert index.transport.optimizes == 1
    index.drain()
    assert index.transport.optimizes == 1
    index.drop_document(pot_id="p", slug="guide")
    index.drain()
    assert index.transport.optimizes == 2


def test_zero_and_invalid_vectors_do_not_publish_bad_cosine_points(tmp_path):
    index = make_index(tmp_path)
    import_doc(index)
    conn = index._connect()
    conn.execute(
        "UPDATE windows SET embedding=?,embedder=?,dimensions=?",
        (pack_vector([0, 0, 0]), "test-v1", 3),
    )
    conn.commit()
    assert index.drain().remaining == 0
    assert not index.transport.collections[index.collection]
    conn.execute("UPDATE windows SET embedding=?", (pack_vector([float("nan"), 0, 0]),))
    conn.commit()
    report = index.drain()
    assert report.remaining == 0 and report.detail is None
    assert not index.transport.collections[index.collection]
    assert (
        conn.execute("SELECT COUNT(*) FROM qdrant_points WHERE synced=2").fetchone()[0]
        == 5
    )


def test_search_keeps_a_read_snapshot_while_another_connection_replaces_document(
    tmp_path, monkeypatch
):
    index = make_index(tmp_path)
    import_doc(index)
    index.drain()
    writer = make_index(tmp_path, index.transport)
    writer._connect().execute("PRAGMA busy_timeout=50")
    query = index.transport.query

    def replace_during_query(*args):
        hits = query(*args)
        import_doc(writer, text="new unrelated replacement")
        return hits

    monkeypatch.setattr(index.transport, "query", replace_during_query)
    result = index.search(pot_id="p", query="quota")
    assert result.semantic_candidates == 3
    assert {hit.revision for hit in result.hits} == {1}
    assert not index._connect().in_transaction
    assert (
        writer._connect().execute("SELECT MIN(revision) FROM chunks").fetchone()[0] == 2
    )


def test_search_reads_while_another_connection_holds_writer_transaction(tmp_path):
    index = make_index(tmp_path)
    import_doc(index)
    index.drain()
    index._connect().execute("PRAGMA busy_timeout=50")
    writer = make_index(tmp_path, index.transport)
    conn = writer._connect()
    conn.execute("BEGIN IMMEDIATE")
    try:
        result = index.search(pot_id="p", query="quota")
    finally:
        conn.rollback()
    assert result.hits and result.semantic_candidates == 3
    assert result.detail is None


def test_busy_stale_cleanup_preserves_search_and_retries_after_snapshot(tmp_path):
    index = make_index(tmp_path)
    import_doc(index, doc="old")
    index.drain()
    delayed = dict(index.transport.collections[index.collection])
    index.drop_document(pot_id="p", slug="old")
    index.drain()
    import_doc(index, doc="current")
    index.drain()
    index.transport.collections[index.collection].update(delayed)
    writer = make_index(tmp_path, index.transport)
    conn = writer._connect()
    conn.execute("BEGIN IMMEDIATE")
    try:
        result = index.search(pot_id="p", query="quota")
        assert result.semantic_candidates == 3
        assert {hit.doc for hit in result.hits} == {"current"}
        assert index.pending_count() == 0
        assert index._stale_point_ids == set(delayed)
    finally:
        conn.rollback()
    assert index._connect().execute("PRAGMA busy_timeout").fetchone()[0] == 30000
    assert index.search(pot_id="p", query="quota").semantic_candidates == 3
    assert index.pending_count() == 5
    assert not index._stale_point_ids
    assert index.drain().remaining == 0


@pytest.mark.parametrize("failure", ["raises", "short", "long", "malformed"])
def test_bad_batch_falls_back_to_individual_embeddings(tmp_path, failure):
    class BrokenBatch(Embedder):
        def embed_many(self, texts):
            self.calls += 1
            vectors = [self.embed(text) for text in texts]
            if failure == "raises":
                raise RuntimeError("batch unavailable")
            if failure == "short":
                return vectors[:-1]
            if failure == "long":
                return vectors + [vectors[0]]
            return [None, *vectors[1:]]

    index = make_index(tmp_path, embedder=BrokenBatch())
    import_doc(index)
    report = index.drain()
    assert report.embedded == 5 and report.remaining == 0 and report.detail is None
    assert len(index.transport.collections[index.collection]) == 5


@pytest.mark.parametrize(
    "invalid", [None, [1], [float("nan"), 0, 0], [float("inf"), 0, 0], [0, 0, 0]]
)
def test_invalid_individual_vectors_are_skipped_durably_without_blocking_good_rows(
    tmp_path, invalid
):
    class InvalidInput(Embedder):
        def embed(self, text):
            return invalid if "unembeddable" in text else super().embed(text)

    embedder = InvalidInput()
    index = make_index(tmp_path, embedder=embedder)
    import_doc(index, doc="bad", text="unembeddable")
    import_doc(index, doc="good")
    report = index.drain()
    assert report.embedded == 5 and report.remaining == 0 and report.detail is None
    assert len(index.transport.collections[index.collection]) == 5
    assert (
        index._connect()
        .execute(
            "SELECT COUNT(*) FROM qdrant_windows WHERE skipped_collection=?",
            (index.collection,),
        )
        .fetchone()[0]
        == 5
    )
    remote = index.transport
    index.close()
    resumed = make_index(tmp_path, remote, embedder)
    assert resumed.drain().remaining == 0
    assert embedder.calls == 1
    assert resumed.search(pot_id="p", query="unembeddable", doc="bad").hits
    import_doc(resumed, doc="bad", text="valid replacement")
    report = resumed.drain()
    assert report.embedded == 5 and report.remaining == 0
    assert len(remote.collections[resumed.collection]) == 10


def test_skipped_inputs_retry_after_model_change_even_when_switching_back(tmp_path):
    class InvalidEmbedder(Embedder):
        def embed(self, text):
            return [float("nan"), 0, 0]

    index = make_index(tmp_path, embedder=InvalidEmbedder())
    import_doc(index)
    assert index.drain().remaining == 0
    remote = index.transport
    index.close()
    different = Embedder()
    different.name = "model-b"
    switched = make_index(tmp_path, remote, different)
    assert switched.pending_count() == 5
    switched.close()
    original = make_index(tmp_path, remote)
    assert original.pending_count() == 5
    report = original.drain()
    assert report.embedded == 5 and report.remaining == 0


def test_retryable_failures_do_not_hide_later_batches_or_discard_successes(tmp_path):
    class TransientFailure(Embedder):
        failing = True

        def embed(self, text):
            if self.failing and "unembeddable" in text:
                raise RuntimeError("model temporarily unavailable for this input")
            return super().embed(text)

    embedder = TransientFailure()
    index = make_index(tmp_path, embedder=embedder)
    # A whole leading batch fails, followed by another bad row and valid rows.
    for number in range(13):
        import_doc(index, doc=f"bad-{number}", text="unembeddable")
    import_doc(index, doc="good")
    report = index.drain(budget=70)
    assert report.embedded == 5 and report.remaining == 65
    assert report.batches == 2 and "embedding failed" in report.detail
    assert len(index.transport.collections[index.collection]) == 5
    remote = index.transport
    index.close()
    embedder.failing = False
    resumed = make_index(tmp_path, remote, embedder)
    report = resumed.drain(budget=70)
    assert report.embedded == 65 and report.remaining == 0 and report.detail is None
    assert len(remote.collections[resumed.collection]) == 70


def test_skipped_embeddings_consume_the_drain_attempt_budget(tmp_path):
    class InvalidEmbedder(Embedder):
        def embed(self, text):
            return [float("nan"), 0, 0]

    index = make_index(tmp_path, embedder=InvalidEmbedder())
    import_doc(index)
    report = index.drain(budget=2)
    assert report.embedded == 0 and report.remaining == 3 and report.batches == 1
    assert index.drain(budget=3).remaining == 0


@pytest.mark.parametrize(
    "blob",
    [b"x", pack_vector([1]), pack_vector([float("nan"), 0, 0]), pack_vector([0, 0, 0])],
)
def test_corrupt_cached_vector_does_not_block_publication_and_can_be_repaired(
    tmp_path, blob
):
    index = make_index(tmp_path)
    import_doc(index)
    conn = index._connect()
    conn.execute(
        "UPDATE windows SET embedding=?,embedder=?,dimensions=?",
        (pack_vector([1, 0, 0]), "test-v1", 3),
    )
    window_id = conn.execute("SELECT MIN(id) FROM windows").fetchone()[0]
    conn.execute("UPDATE windows SET embedding=? WHERE id=?", (blob, window_id))
    conn.commit()
    report = index.drain()
    assert report.embedded == 0 and report.remaining == 0 and report.detail is None
    assert len(index.transport.collections[index.collection]) == 4
    assert (
        conn.execute(
            "SELECT synced FROM qdrant_points WHERE window_id=?", (window_id,)
        ).fetchone()[0]
        == 2
    )
    # Recreating the collection must keep terminal skipped points out of work.
    del index.transport.collections[index.collection]
    assert index.drain().remaining == 0
    assert len(index.transport.collections[index.collection]) == 4
    assert (
        conn.execute(
            "SELECT synced FROM qdrant_points WHERE window_id=?", (window_id,)
        ).fetchone()[0]
        == 2
    )
    conn.execute(
        "UPDATE windows SET embedding=? WHERE id=?",
        (pack_vector([1, 0, 0]), window_id),
    )
    conn.commit()
    assert index.drain().remaining == 0
    assert len(index.transport.collections[index.collection]) == 5
    assert index.embedder.calls == 0


def test_incomplete_projection_schema_is_rejected(tmp_path):
    index = make_index(tmp_path)
    import_doc(index)
    index.drain()
    conn = index._connect()
    # Model the schema shipped before durable per-window skip state existed.
    conn.execute("DROP TRIGGER qdrant_skipped_vector_change")
    conn.execute("DROP INDEX qdrant_windows_skipped")
    conn.execute("ALTER TABLE qdrant_windows DROP COLUMN skipped_collection")
    conn.commit()
    remote = index.transport
    index.close()
    import sqlite3

    with pytest.raises(sqlite3.DatabaseError, match="schema"):
        make_index(tmp_path, remote)._connect()


def test_late_upsert_after_successful_delete_cannot_hide_live_results(tmp_path):
    index = make_index(tmp_path)
    for n in range(41):
        import_doc(index, doc=f"old-{n}", text="quota")
    index.drain()
    delayed = dict(index.transport.collections[index.collection])
    for n in range(41):
        index.drop_document(pot_id="p", slug=f"old-{n}")
    assert index.drain().remaining == 0
    import_doc(index, doc="current", text="current material")
    index.drain()
    # Model a remote request accepted before a timeout but applied after the
    # client's subsequent delete was already acknowledged.
    index.transport.collections[index.collection].update(delayed)
    result = index.search(pot_id="p", query="quota", limit=1)
    assert result.semantic_candidates == 3
    assert index.pending_count() == 205
    assert index.drain().remaining == 0
    assert len(index.transport.collections[index.collection]) == 5


def test_disabling_embedder_still_drains_deletion_obligations(tmp_path):
    index = make_index(tmp_path)
    import_doc(index)
    index.drain()
    remote, collection = index.transport, index.collection
    index.close()
    cleanup = QdrantHybridResourceIndex(home=tmp_path, transport=remote, embedder=None)
    assert cleanup.drain_when_unavailable
    cleanup.drop_document(pot_id="p", slug="guide")
    assert cleanup.pending_count() == 5
    assert cleanup.drain().remaining == 0
    assert not remote.collections[collection]
    result = cleanup.search(pot_id="p", query="quota")
    assert result.match_mode == "lexical"
    assert "no valid embedder" in result.detail


def test_fresh_index_without_embedder_needs_no_service_or_worker(tmp_path):
    remote = FakeQdrant()
    remote.offline = True
    index = QdrantHybridResourceIndex(home=tmp_path, transport=remote, embedder=None)
    assert not index.drain_when_unavailable
    assert index.drain().remaining == 0
    assert index.drain().detail is None
    assert not remote.collections


def test_failed_projection_initialization_is_retried_on_next_open(
    tmp_path, monkeypatch
):
    from potpie_context_engine.adapters.outbound.resources.index import qdrant_sync

    index = make_index(tmp_path)
    initialize = qdrant_sync.initialize
    attempted = []

    def fail_once(conn):
        attempted.append(conn)
        if len(attempted) == 1:
            raise sqlite3.OperationalError("database is locked")
        return initialize(conn)

    monkeypatch.setattr(qdrant_sync, "initialize", fail_once)
    assert index._try_connect() is None
    assert index._conn is None
    # The failed handle must also be released, so retries do not leak handles
    # or retain a transaction that blocks the next connection's initialization.
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        attempted[0].execute("SELECT 1")
    import_doc(index)
    assert len(attempted) == 2 and index._namespace
    assert index._open_error is None
    assert index.drain().remaining == 0
    assert index.search(pot_id="p", query="quota").semantic_candidates == 3


def test_changed_revision_embeds_only_the_text_that_changed(tmp_path):
    class Recording(Embedder):
        def __init__(self):
            super().__init__()
            self.texts = []

        def embed_many(self, texts):
            self.texts.extend(texts)
            return super().embed_many(texts)

    index = make_index(tmp_path, embedder=Recording())
    import_doc(index)
    index.drain()
    index.embedder.texts.clear()
    manifest, chunks = build_conformance_document(pot_id="p", doc="guide")
    edited = "The damages cap excludes third-party patent claims."
    chunks = tuple(
        dataclasses.replace(
            chunk,
            revision=2,
            **({"text": edited, "chars": len(edited)} if chunk.seq == 1 else {}),
        )
        for chunk in chunks
    )
    index.sync_document(
        pot_id="p",
        manifest=dataclasses.replace(manifest, revision=2),
        chunks=chunks,
        current_revision=lambda: 2,
    )
    assert index.drain().remaining == 0
    assert index.embedder.texts == [edited]
    # The kept vectors answer for the new revision's chunks, not the old one's.
    result = index.search(pot_id="p", query="quota")
    assert result.semantic_candidates == 3
    assert {hit.revision for hit in result.hits} == {2}
    assert len(index.transport.collections[index.collection]) == 5
    # An explicit rebuild still computes every vector again.
    index.embedder.texts.clear()
    index.sync_document(
        pot_id="p",
        manifest=dataclasses.replace(manifest, revision=2),
        chunks=chunks,
        current_revision=lambda: 2,
        rebuild=True,
    )
    assert index.drain().remaining == 0
    assert len(index.embedder.texts) == 5


def test_keyword_search_stays_inside_a_pot_whose_id_prefixes_another(tmp_path):
    index = make_index(tmp_path)
    # "team" is the first token of "team-a", so the pot phrase matches both.
    import_doc(index, pot="team", doc="mine")
    import_doc(index, pot="team-a", doc="theirs")
    import_doc(index, pot="---", doc="unnamed")
    assert {h.doc for h in index.search(pot_id="team", query="quota").hits} == {"mine"}
    assert {h.doc for h in index.search(pot_id="team-a", query="quota").hits} == {
        "theirs"
    }
    # A pot id with no indexable token still finds its own documents.
    assert {h.doc for h in index.search(pot_id="---", query="quota").hits} == {
        "unnamed"
    }


def test_search_does_not_wait_for_a_writer_in_the_same_process(tmp_path):
    index = make_index(tmp_path)
    import_doc(index)
    index.drain()
    index.search(pot_id="p", query="quota")
    held = threading.Event()
    release = threading.Event()

    def hold_the_write_lock():
        with index._lock:
            held.set()
            release.wait(timeout=5)

    writer = threading.Thread(target=hold_the_write_lock)
    writer.start()
    try:
        assert held.wait(timeout=5)
        found = []
        reader = threading.Thread(
            target=lambda: found.append(index.search(pot_id="p", query="quota"))
        )
        reader.start()
        reader.join(timeout=2)
        assert found and found[0].hits and found[0].semantic_candidates == 3
    finally:
        release.set()
        writer.join(timeout=5)


def pot_postings(conn, pot):
    """The name of the postings table a pot has to itself."""
    (key,) = conn.execute("SELECT key FROM fts_pots WHERE pot_id=?", (pot,)).fetchone()
    return f"chunks_fts_p{key}"


@pytest.mark.parametrize("pot_column", [False, True])
def test_an_index_with_one_postings_table_is_split_by_pot_on_open(tmp_path, pot_column):
    index = make_index(tmp_path)
    import_doc(index, pot="p", doc="guide")
    import_doc(index, pot="other", doc="theirs")
    conn = index._connect()
    # The postings as earlier versions wrote them: every pot in one table,
    # with or without a pot column.
    for pot in ("p", "other"):
        conn.execute(f"DROP TABLE {pot_postings(conn, pot)}")
    conn.execute("DELETE FROM fts_pots")
    conn.execute("DELETE FROM meta WHERE key='postings'")
    conn.execute("DROP TABLE chunks_fts")
    conn.execute(
        "CREATE VIRTUAL TABLE chunks_fts USING fts5(text, label, section_title, "
        + ("pot_id, " if pot_column else "")
        + "content='chunks', content_rowid='id', tokenize=\"unicode61 tokenchars '_'\")"
    )
    conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild')")
    conn.commit()
    remote = index.transport
    index.close()
    upgraded = make_index(tmp_path, remote)
    result = upgraded.search(pot_id="p", query="ERR_QUOTA_EXCEEDED")
    assert [hit.doc for hit in result.hits] == ["guide"]
    assert "ERR_QUOTA_EXCEEDED" in result.hits[0].snippet
    # Each pot's table holds that pot's three chunks and no other's.
    conn = upgraded._connect()
    for pot in ("p", "other"):
        table = pot_postings(conn, pot)
        assert conn.execute(f"SELECT COUNT(*) FROM {table}_docsize").fetchone()[0] == 3
    # Replacing a document retires its upgraded postings cleanly.
    import_doc(upgraded, pot="p", doc="guide", text="nothing about limits here")
    assert not upgraded.search(pot_id="p", query="ERR_QUOTA_EXCEEDED").hits


def test_pots_sharing_a_postings_table_are_isolated_and_stay_in_it(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(sqlite_fts, "MAX_POT_POSTINGS_TABLES", 1)
    index = make_index(tmp_path)
    import_doc(index, pot="first", doc="takes-the-table")
    # "team blue" starts with the tokens of "team", so the pot phrase of a
    # search in "team" matches its rows too, and they score higher.
    import_doc(index, pot="team", doc="ours", text="the zebra alarm rings at noon")
    for number in range(20):
        import_doc(index, pot="team blue", doc=f"theirs-{number}", text="zebra")

    conn = index._connect()
    assert [row[0] for row in conn.execute("SELECT pot_id FROM fts_pots")] == ["first"]
    found = index.search(pot_id="team", query="zebra", limit=1)
    assert [hit.doc for hit in found.hits] == ["ours"]
    assert found.lexical_candidates == 3

    # A freed table goes to a pot with no rows yet. "team" has rows in the
    # shared table, so its next document joins them there.
    def lexical_docs(pot):
        hits = index.search(pot_id=pot, query="zebra").hits
        return {hit.doc for hit in hits if hit.lexical_rank}

    index.purge_pot("first")
    import_doc(index, pot="team", doc="more", text="a second zebra note")
    import_doc(index, pot="late", doc="arrives", text="zebra for the late pot")
    assert lexical_docs("team") == {"ours", "more"}
    assert lexical_docs("late") == {"arrives"}
    assert pot_postings(index._connect(), "late")
    assert not lexical_docs("first")
    import_doc(index, pot="team", doc="ours", text="nothing relevant")
    assert lexical_docs("team") == {"more"}


def test_rebuilding_postings_refills_each_pot_from_its_own_chunks(tmp_path):
    index = make_index(tmp_path)
    import_doc(index, pot="p", doc="guide")
    import_doc(index, pot="other", doc="theirs")
    conn = index._connect()
    table = pot_postings(conn, "p")
    conn.execute(f"INSERT INTO {table}({table}) VALUES('delete-all')")
    conn.commit()
    assert not index.search(pot_id="p", query="ERR_QUOTA_EXCEEDED").lexical_candidates

    index.rebuild_postings()

    found = index.search(pot_id="p", query="ERR_QUOTA_EXCEEDED")
    assert found.lexical_candidates == 1 and found.hits[0].doc == "guide"
    # FTS5's own 'rebuild' would have indexed both pots' six chunks here.
    assert conn.execute(f"SELECT COUNT(*) FROM {table}_docsize").fetchone()[0] == 3


def test_a_stale_posting_cannot_return_another_pots_chunk(tmp_path):
    index = make_index(tmp_path)
    import_doc(index, pot="p", doc="guide")
    import_doc(index, pot="other", doc="theirs", text="ERR_QUOTA_EXCEEDED secret")
    conn = index._connect()
    (foreign,) = conn.execute("SELECT id FROM chunks WHERE pot_id='other'").fetchone()
    # A posting a failed delete left in p's table, whose chunk id now belongs
    # to another pot.
    conn.execute(
        f"INSERT INTO {pot_postings(conn, 'p')}(rowid, text, label, section_title) "
        "VALUES(?, 'ERR_QUOTA_EXCEEDED ERR_QUOTA_EXCEEDED', '', '')",
        (foreign,),
    )
    conn.commit()
    found = index.search(pot_id="p", query="ERR_QUOTA_EXCEEDED")
    assert found.lexical_candidates == 1
    assert {hit.doc for hit in found.hits} == {"guide"}


def test_rows_fetched_packed_or_one_at_a_time_give_the_same_hits(tmp_path, monkeypatch):
    index = make_index(tmp_path)
    # Text a JSON round trip could change: quotes, escapes, control characters,
    # characters outside the BMP, and an integer beyond a double's precision.
    awkward = (
        'quota "quoted" back\\slash \x01\x00 tab\t é 日本 \U0001f600 9007199254740993'
    )
    for number in range(6):
        import_doc(index, doc=f"doc-{number}", text=f"{awkward} {'quota ' * number}")
    index.drain()
    # Packed when this SQLite can pack rows; on a build without JSON both
    # searches read plain rows, and the plain-row checks below still run.
    default = index.search(pot_id="p", query="quota slash")
    monkeypatch.setattr(sqlite_fts, "_packs_rows", lambda: False)
    plain = index.search(pot_id="p", query="quota slash")
    assert default == plain
    assert plain.hits and plain.match_mode == "hybrid"
    assert len({hit.doc for hit in plain.hits}) == 6


@pytest.mark.skipif(
    not sqlite_fts._packs_rows(), reason="this SQLite cannot pack rows as JSON"
)
@pytest.mark.parametrize("tables", [0, 256])
def test_lexical_rank_does_not_depend_on_the_order_packed_rows_come_back(
    tmp_path, monkeypatch, tables
):
    monkeypatch.setattr(sqlite_fts, "MAX_POT_POSTINGS_TABLES", tables)
    index = make_index(tmp_path)
    for number in range(6):
        import_doc(index, doc=f"doc-{number}", text="zebra " * (number + 1) + "filler")

    def ranked():
        hits = index.search(pot_id="p", query="zebra").hits
        return [(hit.resource_id, hit.lexical_rank) for hit in hits]

    expected = ranked()
    assert len(expected) > 6
    # SQLite promises no order for the rows an aggregate reads, and 3.40
    # reverses them under PRAGMA reverse_unordered_selects. Reverse them here.
    decode = sqlite_fts.json.loads
    monkeypatch.setattr(
        sqlite_fts.json, "loads", lambda text: list(reversed(decode(text)))
    )
    assert ranked() == expected


def test_an_empty_index_with_one_postings_table_gains_the_pot_column(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(sqlite_fts, "MAX_POT_POSTINGS_TABLES", 0)
    index = make_index(tmp_path)
    conn = index._connect()
    conn.execute("DELETE FROM meta WHERE key='postings'")
    conn.execute("DROP TABLE chunks_fts")
    conn.execute(
        "CREATE VIRTUAL TABLE chunks_fts USING fts5(text, label, section_title, "
        "content='chunks', content_rowid='id', tokenize=\"unicode61 tokenchars '_'\")"
    )
    conn.commit()
    remote = index.transport
    index.close()
    upgraded = make_index(tmp_path, remote)
    import_doc(upgraded, pot="p", doc="guide")
    found = upgraded.search(pot_id="p", query="ERR_QUOTA_EXCEEDED")
    assert found.lexical_candidates == 1 and found.hits[0].doc == "guide"


def test_a_vector_written_behind_the_drain_is_published_beside_skipped_windows(
    tmp_path,
):
    class InvalidInput(Embedder):
        def embed(self, text):
            return None if "unembeddable" in text else super().embed(text)

    index = make_index(tmp_path, embedder=InvalidInput())
    import_doc(index, doc="bad", text="unembeddable")
    import_doc(index, doc="good")
    assert index.drain().remaining == 0
    points = index.transport.collections[index.collection]
    assert len(points) == 5
    # Another process repairs one vector. Its window lies behind everything
    # this index has given a point, among windows that will never have one.
    conn = index._connect()
    window_id = conn.execute(
        "SELECT MIN(id) FROM windows WHERE embedding IS NOT NULL"
    ).fetchone()[0]
    conn.execute(
        "UPDATE windows SET embedding=? WHERE id=?",
        (pack_vector([0.5, 1.0, 0.5]), window_id),
    )
    conn.commit()
    assert index.pending_count() == 2  # the window and its old point's tombstone
    assert index.drain().remaining == 0
    assert len(points) == 5
    assert [0.5, 1.0, 0.5] in [point["vector"] for point in points.values()]


def test_searches_take_turns_in_arrival_order_while_a_document_is_imported(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(qdrant_hybrid, "IMPORT_GAP_SECONDS", 0.05)
    # Only embedded Qdrant limits searches; CI may point the env at a service.
    monkeypatch.delenv("CONTEXT_ENGINE_QDRANT_URL", raising=False)
    remote = FakeQdrant()
    index = make_index(tmp_path, remote)
    import_doc(index)
    index.drain()
    entered, leave = threading.Semaphore(0), threading.Semaphore(0)
    admitted, answered = [], []
    answer = remote.query

    def query(*args, **kwargs):
        admitted.append(threading.current_thread().name)
        entered.release()
        leave.acquire(timeout=10)
        return answer(*args, **kwargs)

    remote.query = query
    manifest, chunks = build_conformance_document(pot_id="p", doc="next")
    importing, finish = threading.Event(), threading.Event()

    def revision():
        importing.set()
        finish.wait(10)
        return manifest.revision

    importer = threading.Thread(
        target=index.index_document,
        kwargs={
            "pot_id": "p",
            "manifest": manifest,
            "chunks": chunks,
            "current_revision": revision,
        },
    )
    importer.start()
    assert importing.wait(10)
    callers = [
        threading.Thread(
            target=lambda: answered.append(index.search(pot_id="p", query="quota")),
            name=f"caller-{number}",
        )
        for number in range(4)
    ]
    try:
        for caller in callers[:2]:
            caller.start()
            assert entered.acquire(timeout=10)
        for waiting, caller in enumerate(callers[2:], start=1):
            caller.start()
            for _ in range(1000):
                if len(index._priority._queued) == waiting:
                    break
                threading.Event().wait(0.01)
        # Two searches run beside the import; the other two wait for a turn.
        assert not entered.acquire(timeout=0.2)
        assert admitted == ["caller-0", "caller-1"]
        leave.release()
        assert entered.acquire(timeout=10)
        assert admitted[2] == "caller-2"
        # Once the import is over nobody waits, even behind searches that hang.
        finish.set()
        importer.join(10)
        assert not importer.is_alive()
        # Well inside the ten seconds after which a held search lets go.
        assert entered.acquire(timeout=1)
        assert admitted[3] == "caller-3"
    finally:
        finish.set()
        for _ in range(16):
            leave.release()
        importer.join(10)
        for caller in callers:
            caller.join(10)
    assert len(answered) == 4
    assert all(result.match_mode == "hybrid" for result in answered)


def test_remote_writes_hold_neither_the_index_lock_nor_a_sqlite_writer(tmp_path):
    index = make_index(tmp_path)
    import_doc(index)
    upsert, delete = index.transport.upsert, index.transport.delete
    observed = []

    def unblocked():
        acquired = []

        def try_lock():
            acquired.append(index._lock.acquire(timeout=0))
            if acquired[0]:
                index._lock.release()

        thread = threading.Thread(target=try_lock)
        thread.start()
        thread.join()
        other = sqlite3.connect(index.path, timeout=0)
        try:
            other.execute("BEGIN IMMEDIATE")
            other.rollback()
            observed.append(acquired[0])
        except sqlite3.OperationalError:
            observed.append(False)
        finally:
            other.close()

    def checked_upsert(collection, points):
        unblocked()
        upsert(collection, points)

    def checked_delete(collection, point_ids):
        unblocked()
        delete(collection, point_ids)

    index.transport.upsert = checked_upsert
    index.transport.delete = checked_delete
    assert index.drain().remaining == 0
    index.drop_document(pot_id="p", slug="guide")
    assert index.drain().remaining == 0
    assert observed == [True, True]


def test_delete_during_upload_is_requested_again(tmp_path):
    index = make_index(tmp_path)
    import_doc(index)
    remote = index.transport
    upsert = remote.upsert

    def delete_first(collection, points):
        # The document is deleted and its tombstones acknowledged before the
        # upload lands, so the upload resurrects points SQLite has retired.
        remote.upsert = upsert
        index.drop_document(pot_id="p", slug="guide")
        assert index.drain().remaining == 0
        upsert(collection, points)

    remote.upsert = delete_first
    index.drain()
    assert len(remote.collections[index.collection]) == 5
    assert index.pending_count() == 5
    assert index.drain().remaining == 0
    assert not remote.collections[index.collection]


def test_search_does_not_probe_a_healthy_store(tmp_path):
    index = make_index(tmp_path)
    import_doc(index)
    index.drain()
    remote = index.transport
    probes = []
    ensure = remote.ensure_collection
    remote.ensure_collection = lambda *a, **k: probes.append(1) or ensure(*a, **k)
    index._health_checked = float("-inf")  # The last probe was long ago.
    for _ in range(3):
        assert index.search(pot_id="p", query="quota").semantic_candidates == 3
    assert probes == []
    index.drain()
    assert probes == [1]


def test_failed_upload_still_requests_delete_of_points_removed_meanwhile(tmp_path):
    index = make_index(tmp_path)
    import_doc(index)
    remote = index.transport
    upsert = remote.upsert

    def delete_then_apply_and_time_out(collection, points):
        remote.upsert = upsert
        index.drop_document(pot_id="p", slug="guide")
        assert index.drain().remaining == 0
        remote.lose_upsert_ack = True
        upsert(collection, points)

    remote.upsert = delete_then_apply_and_time_out
    assert index.drain().detail
    assert len(remote.collections[index.collection]) == 5
    assert index.pending_count() == 5
    assert index.drain().remaining == 0
    assert not remote.collections[index.collection]


def test_invalid_service_url_keeps_lexical_search(tmp_path):
    index = QdrantHybridResourceIndex(
        home=tmp_path, qdrant_url="ftp://localhost:6333", embedder=Embedder()
    )
    import_doc(index)
    assert not index.capabilities().semantic
    assert index.search(pot_id="p", query="ERR_QUOTA_EXCEEDED").hits
    assert index.status().ready


@pytest.mark.parametrize("overlap", [None, "open", "upload"])
def test_upload_interrupted_after_landing_is_reconciled_on_restart(tmp_path, overlap):
    index = make_index(tmp_path)
    import_doc(index)
    remote = index.transport
    upsert = remote.upsert

    def delete_land_then_stop(collection, points):
        remote.upsert = upsert
        if overlap == "upload":
            # Another worker uploads and acknowledges the same points first.
            assert make_index(tmp_path, remote).drain().remaining == 0
        index.drop_document(pot_id="p", slug="guide")
        assert index.drain().remaining == 0
        if overlap == "open":
            # Another instance opens and drains before this upload is sent.
            assert make_index(tmp_path, remote).drain().remaining == 0
        upsert(collection, points)
        # The process stops before it can record the result.
        index._conn.close()

    remote.upsert = delete_land_then_stop
    with pytest.raises(sqlite3.ProgrammingError):
        index.drain()
    assert len(remote.collections[index.collection]) == 5

    restarted = make_index(tmp_path, remote)
    assert restarted.pending_count() == 5
    assert restarted.drain().remaining == 0
    assert not remote.collections[restarted.collection]


def test_open_keeps_records_of_uploads_that_may_not_be_sent_yet(tmp_path):
    # A worker can pause between recording an attempt and sending it, so
    # opening the index must never clear a record that was not acknowledged.
    index = make_index(tmp_path)
    import_doc(index)
    index.drain()
    conn = index._connect()
    conn.execute(
        "INSERT INTO qdrant_upload_attempts(attempt,point_id) VALUES(?,?)",
        ("paused", "unsent"),
    )
    conn.commit()
    index.close()
    make_index(tmp_path, index.transport)._connect()
    rows = sqlite3.connect(index.path).execute(
        "SELECT attempt FROM qdrant_upload_attempts"
    )
    assert [row[0] for row in rows] == ["paused"]


@pytest.mark.parametrize("upload_fails", [True, False])
def test_unrecorded_upload_outcome_is_retried_by_the_next_drain(tmp_path, upload_fails):
    index = make_index(tmp_path)
    import_doc(index)
    remote = index.transport
    upsert = remote.upsert
    conn = index._connect()
    conn.execute("PRAGMA busy_timeout=0")
    blocker = sqlite3.connect(index.path, timeout=0)

    def delete_land_fail_while_busy(collection, points):
        remote.upsert = upsert
        index.drop_document(pot_id="p", slug="guide")
        assert index.drain().remaining == 0
        remote.lose_upsert_ack = upload_fails
        # Another writer holds SQLite, so the outcome cannot be recorded.
        blocker.execute("BEGIN IMMEDIATE")
        upsert(collection, points)

    remote.upsert = delete_land_fail_while_busy
    try:
        if upload_fails:
            assert index.drain().detail
        else:
            # The pass reports the busy database after a landed upload.
            with pytest.raises(sqlite3.OperationalError):
                index.drain()
    finally:
        blocker.rollback()
        blocker.close()
    assert len(remote.collections[index.collection]) == 5
    assert index.pending_count() > 0
    assert index.drain().remaining == 0
    assert not remote.collections[index.collection]


def test_a_tombstone_rearmed_while_its_delete_is_in_flight_stays_pending(tmp_path):
    index = make_index(tmp_path)
    import_doc(index)
    index.drain()
    index.drop_document(pot_id="p", slug="guide")
    delete = index.transport.delete

    def delete_then_rearm(collection, point_ids):
        delete(collection, point_ids)
        # A late upload may have brought one point back since the delete left.
        conn = index._connect()
        with index._lock, qdrant_sync.write_transaction(conn):
            qdrant_sync.rearm_deletes(conn, point_ids[:1])

    index.transport.delete = delete_then_rearm
    assert index.drain().remaining == 1
    index.transport.delete = delete
    assert index.drain().remaining == 0


def test_a_query_term_does_not_match_the_pot_id_in_a_shared_table(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(sqlite_fts, "MAX_POT_POSTINGS_TABLES", 0)
    index = make_index(tmp_path)
    import_doc(index, pot="alpha-team", text="hello from the release notes")

    assert not index.search(pot_id="alpha-team", query="alpha").hits
    assert index.search(pot_id="alpha-team", query="hello").hits


def test_points_acknowledged_before_a_failed_upload_count_as_progress(tmp_path):
    index = make_index(tmp_path)
    for i in range(14):  # 70 windows: more than one 64-point upload
        import_doc(index, doc=f"d{i}")
    upsert = index.transport.upsert

    def refuse(collection, points):
        raise QdrantError("Qdrant request timed out")

    # Embed everything, publish nothing.
    index.transport.upsert = refuse
    index.drain(budget=1000)
    uploads = []

    def fail_second(collection, points):
        uploads.append(len(points))
        if len(uploads) > 1:
            raise QdrantError("Qdrant request timed out")
        upsert(collection, points)

    index.transport.upsert = fail_second
    report = index.drain(budget=1000)

    assert uploads[0] == 64
    assert report.processed == 64
    assert report.detail and report.remaining == 6


def test_windows_embedded_after_later_ones_were_published_are_published(
    tmp_path, monkeypatch
):
    class TransientFailure(Embedder):
        failing = True

        def embed(self, text):
            if self.failing and "unembeddable" in text:
                raise RuntimeError("model temporarily unavailable for this input")
            return super().embed(text)

    embedder = TransientFailure()
    index = make_index(tmp_path, embedder=embedder)
    import_doc(index, doc="late", text="unembeddable")
    import_doc(index, doc="early")
    assert index.drain(budget=10).remaining == 5
    embedder.failing = False

    # The same index, so the drain resumes after the windows it published.
    # Embedding the late windows lowers its mark, so this pass reaches them
    # without the full-window rescan.
    rescans = []
    forget = QdrantHybridResourceIndex._forget_mark
    monkeypatch.setattr(
        QdrantHybridResourceIndex,
        "_forget_mark",
        lambda self, pot_id: rescans.append(pot_id) or forget(self, pot_id),
    )
    report = index.drain(budget=5)

    assert report.embedded == 5 and report.remaining == 0
    assert len(index.transport.collections[index.collection]) == 10
    assert not rescans


def test_an_open_index_reports_a_model_another_adapter_switched(tmp_path):
    index = make_index(tmp_path)
    import_doc(index)
    index.drain()
    assert index.capabilities().semantic

    class Other(Embedder):
        name = "other-v1"

    # Opening with another model records it in the shared database.
    make_index(tmp_path, index.transport, Other()).search(pot_id="p", query="quota")

    assert not index.capabilities().semantic
    assert "embedder changed" in index.status(pot_id="p").detail
    result = index.search(pot_id="p", query="quota")
    assert result.match_mode == "lexical" and not result.semantic_candidates


def test_keyword_search_finds_text_in_a_shared_table_pot_whose_id_has_a_nul(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(sqlite_fts, "MAX_POT_POSTINGS_TABLES", 0)
    index = make_index(tmp_path)
    import_doc(index, pot="team\x00blue", text="the zebra alarm rings at noon")
    import_doc(index, pot="team", text="zebra elsewhere")

    hits = index.search(pot_id="team\x00blue", query="alarm").hits

    assert hits and {hit.snippet for hit in hits} == {"the zebra alarm rings at noon"}


def test_a_stranded_vector_is_published_while_another_window_fails_to_embed(
    tmp_path,
):
    class TransientFailure(Embedder):
        def embed(self, text):
            if "unembeddable" in text:
                raise RuntimeError("model temporarily unavailable for this input")
            return super().embed(text)

    index = make_index(tmp_path, embedder=TransientFailure())
    import_doc(index, doc="late", text="unembeddable")
    import_doc(index, doc="early")
    index.drain(budget=10)
    published = len(index.transport.collections[index.collection])
    assert published == 5
    # A window behind the drain's mark loses its point, leaving a vector the
    # drain's own pass never reaches, as a repair in another process would.
    conn = index._connect()
    with index._lock, qdrant_sync.write_transaction(conn):
        conn.execute(
            "DELETE FROM qdrant_points WHERE window_id="
            "(SELECT MIN(window_id) FROM qdrant_points)"
        )
    index.transport.collections[index.collection].clear()

    # Every embedding attempt goes to the failing windows.
    report = index.drain(budget=5)

    assert report.detail and "embedding failed" in report.detail
    assert len(index.transport.collections[index.collection]) == 1


def test_unresolved_top_hits_do_not_end_paging_before_live_ones(tmp_path):
    index = make_index(tmp_path)
    import_doc(index)
    index.drain()
    points = index.transport.collections[index.collection]
    live = dict(points)
    template = next(iter(live.values()))
    # Points this snapshot cannot resolve, ranked above every live point: a
    # drain publishing after the snapshot, or stale points.
    points.clear()
    for number in range(3000):
        points[f"unresolved-{number}"] = {
            **template,
            "id": f"unresolved-{number}",
            "vector": [1.0, 1.0, 0.5],
        }
    points.update(live)

    result = index.search(pot_id="p", query="quota")

    assert result.semantic_candidates == 3


def test_dropping_a_pots_last_document_gives_its_table_to_the_next_pot(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(sqlite_fts, "MAX_POT_POSTINGS_TABLES", 1)
    index = make_index(tmp_path)
    import_doc(index, pot="tiny", doc="only")
    index.drop_document(pot_id="tiny", slug="only")
    import_doc(index, pot="big", doc="first", text="zebra")

    assert pot_postings(index._connect(), "big")
    hits = index.search(pot_id="big", query="zebra").hits
    assert {hit.doc for hit in hits} == {"first"}


def test_an_earlier_versions_rebuild_after_the_split_is_split_again(tmp_path):
    index = make_index(tmp_path)
    import_doc(index, doc="guide")
    remote = index.transport
    conn = index._connect()
    # An earlier version rebuilds its own shared table, keeping the marker,
    # then rewrites a document there, past the pot's own table.
    conn.execute("DROP TABLE chunks_fts")
    conn.execute(
        "CREATE VIRTUAL TABLE chunks_fts USING fts5(text, label, section_title, "
        "content='chunks', content_rowid='id', tokenize=\"unicode61 tokenchars '_'\")"
    )
    conn.execute("UPDATE chunks SET text='the walrus replaced every limit'")
    conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild')")
    conn.commit()
    index.close()

    upgraded = make_index(tmp_path, remote)

    found = upgraded.search(pot_id="p", query="walrus")
    assert found.lexical_candidates and all(hit.doc == "guide" for hit in found.hits)
    conn = upgraded._connect()
    for table in (pot_postings(conn, "p"), "chunks_fts"):
        conn.execute(f"INSERT INTO {table}({table}) VALUES('integrity-check')")
