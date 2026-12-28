"""ResourceIndexPort capability conformance.

Every index profile satisfies the same contract, and the suite gates each
assertion on the capability the profile *declares* — so ``none`` passes by
honestly answering nothing and ``qdrant_hybrid`` passes by actually retrieving.
New profiles drop into ``RUNNABLE_PROFILES``.

The suite deliberately runs ``qdrant_hybrid`` twice: once as configured, and
once with the embedder switched off. The second run is the labeled-degradation
case, which is the one that regresses silently — a hybrid profile that quietly
becomes lexical looks identical from the outside until recall is measured.
"""

from __future__ import annotations

import copy
import json
import os
import re
import sqlite3
from dataclasses import replace

import pytest

from potpie_context_engine.adapters.outbound.resources.index import (
    KNOWN_PROFILES,
    build_resource_index,
    default_resource_index_profile,
)
from potpie_context_engine.core.ports.resource_index import (
    MATCH_MODE_DISABLED,
    ResourceIndexError,
)
from potpie_context_engine.core.ports.resource_store import format_resource_id
from potpie_context_engine.testing.conformance import (
    build_conformance_document,
    run_resource_index_conformance,
)

RUNNABLE_PROFILES = ["qdrant_hybrid", "sqlite_fts", "none"]


def _stale_documents(facade, pot_id="p"):
    """How many indexed documents ``resource index status`` reports as stale."""
    detail = facade.index_status(pot_id=pot_id).detail or ""
    found = re.search(r"(\d+) indexed document\(s\) were deleted or changed", detail)
    return int(found.group(1)) if found else 0


@pytest.mark.parametrize("profile", RUNNABLE_PROFILES)
def test_resource_index_conformance(profile, tmp_path):
    def create_index():
        index = build_resource_index(profile, home=tmp_path / profile)
        if profile in {"qdrant_hybrid"} and os.getenv("POTPIE_REQUIRE_QDRANT") == "1":
            assert index.capabilities().semantic, index.status().detail
        return index

    run_resource_index_conformance(create_index)


def test_hybrid_without_an_embedder_degrades_in_a_labeled_way(tmp_path):
    """No embedder must mean "lexical, and here is why" — never silent hybrid."""
    # Constructed directly: ``build_resource_index`` fills in the bundled
    # embedder when none is passed, which is the right default and the wrong
    # thing for this test.
    from potpie_context_engine.adapters.outbound.resources.index.qdrant_hybrid import (
        QdrantHybridResourceIndex,
    )

    index = QdrantHybridResourceIndex(home=tmp_path, embedder=None)
    caps = index.capabilities()
    assert caps.lexical is True
    assert caps.semantic is False and caps.hybrid is False
    assert caps.match_mode() == "lexical"

    manifest, chunks = build_conformance_document()
    report = index.index_document(pot_id="p", manifest=manifest, chunks=chunks)
    # Nothing is pending, because nothing will ever embed it. Reporting a
    # backlog here would send a caller to wait on a drain that cannot run.
    assert report.pending_embeddings == 0

    found = index.search(pot_id="p", query="ERR_QUOTA_EXCEEDED", limit=5)
    assert found.hits and found.match_mode == "lexical"
    assert all(hit.similarity is None for hit in found.hits)

    drained = index.drain()
    # A successful cleanup-only pass is not an error. Availability diagnostics
    # belong to status; the worker uses drain.detail to back off failed work.
    assert drained.embedded == 0 and drained.remaining == 0

    status = index.status(pot_id="p")
    assert status.ready is True
    assert "embedder" in (status.detail or "")


def test_lexical_search_keeps_revision_when_a_writer_reimports(tmp_path, monkeypatch):
    from potpie_context_engine.adapters.outbound.resources.index.sqlite_fts import (
        SqliteFtsResourceIndex,
    )

    reader = SqliteFtsResourceIndex(home=tmp_path)
    writer = SqliteFtsResourceIndex(home=tmp_path)
    manifest, chunks = build_conformance_document(pot_id="p")
    original = tuple(
        replace(
            chunk,
            resource_id=format_resource_id(
                chunk.doc, chunk.section, chunk.seq, revision=1
            ),
        )
        for chunk in chunks
    )
    writer.index_document(pot_id="p", manifest=manifest, chunks=original)
    lexical = SqliteFtsResourceIndex._lexical_arm

    def replace_after_ranking(index, conn, **kwargs):
        ranked = lexical(index, conn, **kwargs)
        assert ranked
        body = "Updated operating guidance"
        replacement = tuple(
            replace(
                chunk,
                resource_id=format_resource_id(
                    chunk.doc, chunk.section, chunk.seq, revision=2
                ),
                text=body,
                chars=len(body),
                revision=2,
            )
            for chunk in original
        )
        writer.index_document(
            pot_id="p", manifest=replace(manifest, revision=2), chunks=replacement
        )
        return ranked

    try:
        with monkeypatch.context() as patch:
            patch.setattr(SqliteFtsResourceIndex, "_lexical_arm", replace_after_ranking)
            result = reader.search(pot_id="p", query="ERR_QUOTA_EXCEEDED")
            assert len(result.hits) == 1
            assert result.hits[0].revision == 1
            assert result.hits[0].resource_id.endswith("@rev1")
            assert "ERR_QUOTA_EXCEEDED" in result.hits[0].snippet
        assert not reader.search(pot_id="p", query="ERR_QUOTA_EXCEEDED").hits
        assert (
            reader.search(pot_id="p", query="operating guidance").hits[0].revision == 2
        )
    finally:
        reader.close()
        writer.close()


def test_none_profile_never_raises(tmp_path):
    """The disabled profile answers every method rather than failing a read."""
    index = build_resource_index("none", home=tmp_path)
    manifest, chunks = build_conformance_document()

    assert (
        index.index_document(pot_id="p", manifest=manifest, chunks=chunks).chunks == 0
    )
    result = index.search(pot_id="p", query="anything", limit=5)
    assert result.hits == () and result.match_mode == MATCH_MODE_DISABLED
    assert index.drop_document(pot_id="p", slug="q3-review") is False
    assert index.purge_pot("p") is False
    assert index.drain().embedded == 0
    assert index.status().ready is False


def test_delayed_index_write_cannot_replace_a_newer_revision(tmp_path):
    from potpie_context_engine.adapters.outbound.resources.index.sqlite_fts import (
        SqliteFtsResourceIndex,
    )

    earlier = SqliteFtsResourceIndex(home=tmp_path)
    later = SqliteFtsResourceIndex(home=tmp_path)
    manifest, chunks = build_conformance_document(pot_id="p")
    body = "replacementmarker"
    replacement = tuple(
        replace(chunk, revision=2, text=body, chars=len(body)) for chunk in chunks
    )
    try:
        later.index_document(
            pot_id="p", manifest=replace(manifest, revision=2), chunks=replacement
        )
        skipped = earlier.index_document(pot_id="p", manifest=manifest, chunks=chunks)
        assert skipped.detail == "newer revision 2 is already indexed"
        assert not later.search(pot_id="p", query="ERR_QUOTA_EXCEEDED").hits
        assert {hit.revision for hit in later.search(pot_id="p", query=body).hits} == {
            2
        }
    finally:
        earlier.close()
        later.close()


def test_rebuild_repairs_search_after_restoring_an_older_snapshot(
    tmp_path, monkeypatch
):
    from potpie_context_engine.adapters.outbound.resources import LocalResourceStore
    from potpie_context_engine.adapters.outbound.resources.index import (
        SqliteFtsResourceIndex,
    )
    from potpie_context_engine.application.services.resource_facade import (
        ResourceFacade,
    )
    from potpie_context_engine.core.ports.resource_store import ResourceStoreError

    store = LocalResourceStore(home=tmp_path)
    index = SqliteFtsResourceIndex(home=tmp_path)
    facade = ResourceFacade(store=store, index=index)
    files = {
        "meta.json": '{"sections":[{"slug":"body","content_hash":"a","chunks":[{"seq":0,"label":"Body"}]}]}',
        "body/0000.txt": "originalmarker",
    }

    def fail_index_cleanup(*_args, **_kwargs):
        raise OSError("index cleanup failed")

    try:
        facade.import_dir(pot_id="p", slug="guide", files=files)
        snapshot = store.export_snapshot(pot_id="p")
        replacement = {**files, "body/0000.txt": "replacementmarker"}
        second = facade.import_dir(pot_id="p", slug="guide", files=replacement)
        stale_hit = index.search(pot_id="p", query="replacementmarker").hits[0]
        stale_chunk = store.get(pot_id="p", resource_id=stale_hit.resource_id)
        assert stale_hit.revision == second.manifest.revision == 2

        with monkeypatch.context() as patch:
            patch.setattr(SqliteFtsResourceIndex, "drop_document", fail_index_cleanup)
            assert facade.delete(pot_id="p", slug="guide").removed
        with store.restore_snapshot(pot_id="p", payload=snapshot):
            pass
        assert store.current_manifest(pot_id="p", slug="guide").revision == 1
        with pytest.raises(ResourceStoreError) as exc:
            store.get(pot_id="p", resource_id=stale_hit.resource_id)
        assert exc.value.code == "resource_not_found"
        assert index.search(pot_id="p", query="replacementmarker").hits

        [rebuilt] = facade.index_rebuild(pot_id="p", doc="guide")
        assert rebuilt.chunks == 1
        assert not index.search(pot_id="p", query="replacementmarker").hits
        repaired = index.search(pot_id="p", query="originalmarker").hits[0]
        assert repaired.revision == 1
        assert (
            store.get(pot_id="p", resource_id=repaired.resource_id).text
            == "originalmarker"
        )

        # A write that already read revision 2 before deletion must not put it
        # back after the explicit repair, even though its revision is higher.
        for rebuild in (False, True):
            delayed = facade._write_index_document(
                pot_id="p",
                manifest=second.manifest,
                chunks=(stale_chunk,),
                rebuild=rebuild,
            )
            assert delayed.detail == "stored revision changed before indexing"
        assert not index.search(pot_id="p", query="replacementmarker").hits
        assert index.search(pot_id="p", query="originalmarker").hits[0] == repaired
    finally:
        index.close()


def test_unknown_profile_is_refused_not_defaulted():
    """A typo must fail loudly; silently working search would hide the setting."""
    with pytest.raises(ResourceIndexError) as excinfo:
        build_resource_index("sqlite_fts5")
    assert excinfo.value.code == "resource_index_profile_unknown"
    assert "sqlite_fts" in (excinfo.value.detail or "")


def test_profile_selection_prefers_env_then_config(monkeypatch, tmp_path):
    monkeypatch.setenv("CONTEXT_ENGINE_RESOURCE_INDEX", "sqlite_fts")
    assert default_resource_index_profile() == "sqlite_fts"
    # A blank value falls through rather than selecting an empty profile —
    # the same rule ``default_backend_profile`` applies.
    monkeypatch.setenv("CONTEXT_ENGINE_RESOURCE_INDEX", "   ")
    monkeypatch.setenv("CONTEXT_ENGINE_HOME", str(tmp_path))
    assert default_resource_index_profile() in KNOWN_PROFILES


def test_search_status_and_rebuild_catch_index_drift(tmp_path, monkeypatch):
    from potpie_context_engine.adapters.outbound.resources import LocalResourceStore
    from potpie_context_engine.adapters.outbound.resources.index import (
        SqliteFtsResourceIndex,
    )
    from potpie_context_engine.application.readers._common import ReadRequest
    from potpie_context_engine.application.readers.resources import ResourcesReader
    from potpie_context_engine.application.services.resource_facade import (
        ResourceFacade,
    )
    from potpie_context_engine.domain.ranking import RankingService

    store = LocalResourceStore(home=tmp_path)
    index = SqliteFtsResourceIndex(home=tmp_path)
    facade = ResourceFacade(store=store, index=index)
    reader = ResourcesReader(index=index, ranker=RankingService(), resource_store=store)

    def files(text):
        return {
            "meta.json": '{"sections":[{"slug":"body","content_hash":"'
            + text
            + '","chunks":[{"seq":0,"label":"Body"}]}]}',
            "body/0000.txt": f"driftmarker {text}",
        }

    def found():
        response = reader.read(ReadRequest(pot_id="p", query="driftmarker"))
        return sorted(item.candidate.payload["doc"] for item in response.items)

    def fail(*_args, **_kwargs):
        raise OSError("index unavailable")

    try:
        for doc in ("deleted", "changed", "kept"):
            facade.import_dir(pot_id="p", slug=doc, files=files("one"))
        with monkeypatch.context() as patch:
            patch.setattr(SqliteFtsResourceIndex, "drop_document", fail)
            patch.setattr(SqliteFtsResourceIndex, "sync_document", fail)
            assert facade.delete(pot_id="p", slug="deleted").removed
            facade.import_dir(pot_id="p", slug="changed", files=files("two"))
        # The index still holds both documents as they were.
        assert len(index.search(pot_id="p", query="driftmarker").hits) == 3
        assert found() == ["kept"]
        response = reader.read(ReadRequest(pot_id="p", query="driftmarker"))
        assert response.meta["stale_hits_dropped"] == 2
        assert _stale_documents(facade) == 2

        reports = facade.index_rebuild(pot_id="p")
        assert {r.doc for r in reports} == {"deleted", "changed", "kept"}
        assert index.documents(pot_id="p") == ("changed", "kept")
        assert _stale_documents(facade) == 0
        assert found() == ["changed", "kept"]
    finally:
        index.close()


def test_unreadable_store_does_not_hide_drift_or_empty_the_index(tmp_path, monkeypatch):
    from potpie_context_engine.adapters.outbound.resources import LocalResourceStore
    from potpie_context_engine.adapters.outbound.resources.index import (
        SqliteFtsResourceIndex,
    )
    from potpie_context_engine.application.readers._common import ReadRequest
    from potpie_context_engine.application.readers.resources import ResourcesReader
    from potpie_context_engine.application.services.resource_facade import (
        ResourceFacade,
    )
    from potpie_context_engine.core.ports.resource_store import ResourceStoreError
    from potpie_context_engine.domain.ranking import RankingService

    store = LocalResourceStore(home=tmp_path)
    index = SqliteFtsResourceIndex(home=tmp_path)
    facade = ResourceFacade(store=store, index=index)
    reader = ResourcesReader(index=index, ranker=RankingService(), resource_store=store)
    files = {
        "meta.json": '{"sections":[{"slug":"body","content_hash":"a",'
        '"chunks":[{"seq":0,"label":"Body"}]}]}',
        "body/0000.txt": "unreadablemarker",
    }
    current_manifest = LocalResourceStore.current_manifest
    current_version = LocalResourceStore.current_version

    def unreadable_b(self, *, pot_id, slug):
        if slug == "b-unreadable":
            raise ResourceStoreError("resource_manifest_invalid", "corrupt")
        return current_manifest(self, pot_id=pot_id, slug=slug)

    def unreadable_b_version(self, *, pot_id, slug):
        unreadable_b(self, pot_id=pot_id, slug=slug)
        return current_version(self, pot_id=pot_id, slug=slug)

    try:
        for doc in ("a-deleted", "b-unreadable", "c-kept"):
            facade.import_dir(pot_id="p", slug=doc, files=files)
        with monkeypatch.context() as patch:
            patch.setattr(
                SqliteFtsResourceIndex, "drop_document", lambda *a, **k: False
            )
            facade.delete(pot_id="p", slug="a-deleted")
        monkeypatch.setattr(LocalResourceStore, "current_manifest", unreadable_b)
        monkeypatch.setattr(LocalResourceStore, "current_version", unreadable_b_version)

        response = reader.read(ReadRequest(pot_id="p", query="unreadablemarker"))
        docs = sorted(item.candidate.payload["doc"] for item in response.items)
        assert docs == ["b-unreadable", "c-kept"]
        assert response.meta["stale_hits_dropped"] == 1
        assert "Rebuild this pot's resource index" in response.meta["warnings"][-1]
        status = facade.index_status(pot_id="p")
        assert "1 indexed document(s) were deleted or changed" in status.detail
        assert "could not be checked" in status.detail

        # A listing that fails returns nothing; only confirmed absence removes.
        monkeypatch.setattr(LocalResourceStore, "documents", lambda *a, **k: ())
        facade.index_rebuild(pot_id="p")
        assert index.documents(pot_id="p") == ("b-unreadable", "c-kept")
    finally:
        index.close()


def test_drift_check_and_cleanup_report_an_unavailable_index(tmp_path, monkeypatch):
    from potpie_context_engine.adapters.outbound.resources import LocalResourceStore
    from potpie_context_engine.adapters.outbound.resources.index import (
        SqliteFtsResourceIndex,
    )
    from potpie_context_engine.application.services.resource_facade import (
        ResourceFacade,
    )

    store = LocalResourceStore(home=tmp_path)
    index = SqliteFtsResourceIndex(home=tmp_path)
    facade = ResourceFacade(store=store, index=index)
    files = {
        "meta.json": '{"sections":[{"slug":"body","content_hash":"a",'
        '"chunks":[{"seq":0,"label":"Body"}]}]}',
        "body/0000.txt": "cleanupmarker",
    }
    try:
        facade.import_dir(pot_id="p", slug="gone", files=files)
        with monkeypatch.context() as patch:
            patch.setattr(
                SqliteFtsResourceIndex, "drop_document", lambda *a, **k: False
            )
            facade.delete(pot_id="p", slug="gone")
        # The document is re-imported after the rebuild first finds it gone
        # and before it drops the entry; the import must survive the rebuild.
        store_lacks = ResourceFacade._store_lacks
        calls = []

        def reimported_meanwhile(self, *, pot_id, slug):
            calls.append(slug)
            if len(calls) == 1:
                facade.import_dir(pot_id=pot_id, slug=slug, files=files)
                return True
            return store_lacks(self, pot_id=pot_id, slug=slug)

        with monkeypatch.context() as patch:
            patch.setattr(ResourceFacade, "_store_lacks", reimported_meanwhile)
            facade.index_rebuild(pot_id="p")
        assert len(calls) == 2
        assert index.documents(pot_id="p") == ("gone",)
        assert index.search(pot_id="p", query="cleanupmarker").hits
        facade.delete(pot_id="p", slug="gone")
        facade.import_dir(pot_id="p", slug="gone", files=files)
        with monkeypatch.context() as patch:
            patch.setattr(
                SqliteFtsResourceIndex, "drop_document", lambda *a, **k: False
            )
            facade.delete(pot_id="p", slug="gone")

        def unavailable(*_args, **_kwargs):
            raise sqlite3.OperationalError("no such table: documents")

        monkeypatch.setattr(SqliteFtsResourceIndex, "document_versions", unavailable)
        status = facade.index_status(pot_id="p")
        assert "could not be checked" in status.detail
        monkeypatch.undo()

        [report] = facade.index_rebuild(pot_id="p", doc="gone")
        assert report.detail.startswith("removed from the index")
        assert index.documents(pot_id="p") == ()
        # The emptied pot gives back its postings table, as a delete does.
        assert not index._connect().execute("SELECT 1 FROM fts_pots").fetchall()
    finally:
        index.close()


def test_unreadable_pot_directory_does_not_empty_the_index(tmp_path, monkeypatch):
    from potpie_context_engine.adapters.outbound.resources import LocalResourceStore
    from potpie_context_engine.adapters.outbound.resources.index import (
        SqliteFtsResourceIndex,
    )
    from potpie_context_engine.application.services.resource_facade import (
        ResourceFacade,
    )

    store = LocalResourceStore(home=tmp_path / "store")
    index = SqliteFtsResourceIndex(home=tmp_path / "index")
    facade = ResourceFacade(store=store, index=index)
    files = {
        "meta.json": '{"sections":[{"slug":"body","content_hash":"a",'
        '"chunks":[{"seq":0,"label":"Body"}]}]}',
        "body/0000.txt": "permissionmarker",
    }
    facade.import_dir(pot_id="p", slug="guide", files=files)
    pot_root = str(store._pot_root("p"))
    stat = os.stat

    def unreadable(path, *args, **kwargs):
        # What an unreadable pot directory does to every lookup inside it,
        # simulated so the test also runs as root and on Windows.
        if os.fspath(path).startswith(pot_root):
            raise PermissionError(13, "Permission denied", os.fspath(path))
        return stat(path, *args, **kwargs)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(os, "stat", unreadable)
            patch.setattr(LocalResourceStore, "documents", lambda *a, **k: ())
            try:
                facade.index_rebuild(pot_id="p")
            except Exception:  # noqa: BLE001 - failing loudly is acceptable
                pass
        assert index.documents(pot_id="p") == ("guide",)
    finally:
        index.close()


def test_rebuild_fails_when_the_index_cannot_open(tmp_path, monkeypatch):
    from potpie_context_engine.adapters.outbound.resources import LocalResourceStore
    from potpie_context_engine.adapters.outbound.resources.index import (
        SqliteFtsResourceIndex,
    )
    from potpie_context_engine.application.services.resource_facade import (
        ResourceFacade,
    )

    store = LocalResourceStore(home=tmp_path)
    index = SqliteFtsResourceIndex(home=tmp_path)
    facade = ResourceFacade(store=store, index=index)
    files = {
        "meta.json": '{"sections":[{"slug":"body","content_hash":"a",'
        '"chunks":[{"seq":0,"label":"Body"}]}]}',
        "body/0000.txt": "closedmarker",
    }
    try:
        facade.import_dir(pot_id="p", slug="gone", files=files)
        with monkeypatch.context() as patch:
            patch.setattr(
                SqliteFtsResourceIndex, "drop_document", lambda *a, **k: False
            )
            facade.delete(pot_id="p", slug="gone")
        with monkeypatch.context() as patch:
            patch.setattr(SqliteFtsResourceIndex, "_try_connect", lambda self: None)
            with pytest.raises(ResourceIndexError) as exc:
                facade.index_rebuild(pot_id="p", doc="gone")
        assert exc.value.code == "resource_index_unavailable"
        assert index.documents(pot_id="p") == ("gone",)
    finally:
        index.close()


def test_restored_text_at_the_same_revision_is_stale(tmp_path, monkeypatch):
    from potpie_context_engine.adapters.outbound.resources import LocalResourceStore
    from potpie_context_engine.adapters.outbound.resources.index import (
        SqliteFtsResourceIndex,
    )
    from potpie_context_engine.application.readers._common import ReadRequest
    from potpie_context_engine.application.readers.resources import ResourcesReader
    from potpie_context_engine.application.services.resource_facade import (
        ResourceFacade,
    )
    from potpie_context_engine.domain.ranking import RankingService

    def files(text):
        return {
            "meta.json": '{"sections":[{"slug":"body","content_hash":"same",'
            '"chunks":[{"seq":0,"label":"Body"}]}]}',
            "body/0000.txt": f"restoremarker {text}",
        }

    other = LocalResourceStore(home=tmp_path / "other")
    other.import_dir(pot_id="p", slug="guide", files=files("newtext"))
    snapshot = other.export_snapshot(pot_id="p")

    store = LocalResourceStore(home=tmp_path / "store")
    index = SqliteFtsResourceIndex(home=tmp_path / "index")
    facade = ResourceFacade(store=store, index=index)
    reader = ResourcesReader(index=index, ranker=RankingService(), resource_store=store)
    try:
        facade.import_dir(pot_id="p", slug="guide", files=files("oldtext"))
        old_manifest = store.current_manifest(pot_id="p", slug="guide")
        old_chunks = store.get_many(
            pot_id="p",
            resource_ids=tuple(
                format_resource_id("guide", section.slug, ref.seq, revision=1)
                for section in old_manifest.sections
                for ref in section.chunks
            ),
        )
        with monkeypatch.context() as patch:
            patch.setattr(
                SqliteFtsResourceIndex, "drop_document", lambda *a, **k: False
            )
            facade.delete(pot_id="p", slug="guide")
        with store.restore_snapshot(pot_id="p", payload=snapshot):
            pass
        assert store.current_manifest(pot_id="p", slug="guide").revision == 1
        assert index.search(pot_id="p", query="oldtext").hits[0].revision == 1

        response = reader.read(ReadRequest(pot_id="p", query="oldtext"))
        assert response.items == ()
        assert response.meta["stale_hits_dropped"] == 1
        assert _stale_documents(facade) == 1

        # A rebuild that lands between the search and the store check must not
        # vouch for the old hit with the new text's fingerprint.
        search = SqliteFtsResourceIndex.search

        def rebuilt_after_search(self, **kwargs):
            result = search(self, **kwargs)
            facade.index_rebuild(pot_id="p")
            return result

        with monkeypatch.context() as patch:
            patch.setattr(SqliteFtsResourceIndex, "search", rebuilt_after_search)
            response = reader.read(ReadRequest(pot_id="p", query="oldtext"))
        assert response.items == ()
        assert response.meta["stale_hits_dropped"] == 1
        assert _stale_documents(facade) == 0
        assert not index.search(pot_id="p", query="oldtext").hits
        response = reader.read(ReadRequest(pot_id="p", query="newtext"))
        assert len(response.items) == 1

        # An import of the old text that was delayed past all of this must not
        # replace the restored text's projection at the same revision.
        facade._write_index_document(
            pot_id="p", manifest=old_manifest, chunks=old_chunks
        )
        assert index.search(pot_id="p", query="newtext").hits
        assert not index.search(pot_id="p", query="oldtext").hits

        # An archive whose fingerprint does not describe its text is refused.
        forged = copy.deepcopy(snapshot)
        meta = json.loads(forged["files"]["guide/meta.json"])
        meta["fingerprint"] = {"not": "a digest"}
        forged["files"]["guide/meta.json"] = json.dumps(meta)
        with pytest.raises(ValueError, match="fingerprint"):
            with LocalResourceStore(home=tmp_path / "forged").restore_snapshot(
                pot_id="p", payload=forged
            ):
                pass
    finally:
        index.close()


def test_reimporting_unchanged_text_keeps_a_manifest_without_fingerprint(tmp_path):
    from potpie_context_engine.adapters.outbound.resources import LocalResourceStore

    store = LocalResourceStore(home=tmp_path)
    files = {
        "meta.json": '{"sections":[{"slug":"body","content_hash":"a",'
        '"chunks":[{"seq":0,"label":"Body"}]}]}',
        "body/0000.txt": "legacymarker",
    }
    store.import_dir(pot_id="p", slug="guide", files=files)
    meta = store._pot_root("p") / "guide" / "meta.json"
    legacy = json.loads(meta.read_text(encoding="utf-8"))
    del legacy["fingerprint"]
    meta.write_text(json.dumps(legacy), encoding="utf-8")
    written = meta.read_bytes()

    manifest = store.import_dir(pot_id="p", slug="guide", files=files)
    assert manifest.revision == 1
    assert store.current_version(pot_id="p", slug="guide")[1] is None
    assert meta.read_bytes() == written


def test_pre_fingerprint_index_and_snapshot_are_checked_by_text(tmp_path, monkeypatch):
    from potpie_context_engine.adapters.outbound.resources import LocalResourceStore
    from potpie_context_engine.adapters.outbound.resources.index import (
        SqliteFtsResourceIndex,
    )
    from potpie_context_engine.application.readers._common import ReadRequest
    from potpie_context_engine.application.readers.resources import ResourcesReader
    from potpie_context_engine.application.services.resource_facade import (
        ResourceFacade,
    )
    from potpie_context_engine.domain.ranking import RankingService

    def files(text):
        return {
            "meta.json": '{"sections":[{"slug":"body","content_hash":"same",'
            '"chunks":[{"seq":0,"label":"Body"}]}]}',
            "body/0000.txt": f"legacymarker {text}",
        }

    def before_fingerprints(store, doc):
        meta = store._pot_root("p") / doc / "meta.json"
        data = json.loads(meta.read_text(encoding="utf-8"))
        del data["fingerprint"]
        meta.write_text(json.dumps(data), encoding="utf-8")

    # A snapshot taken before fingerprints existed, holding newtext at rev 1.
    other = LocalResourceStore(home=tmp_path / "other")
    other.import_dir(pot_id="p", slug="guide", files=files("newtext"))
    before_fingerprints(other, "guide")
    snapshot = other.export_snapshot(pot_id="p")

    store = LocalResourceStore(home=tmp_path / "store")
    index = SqliteFtsResourceIndex(home=tmp_path / "index")
    facade = ResourceFacade(store=store, index=index)
    reader = ResourcesReader(index=index, ranker=RankingService(), resource_store=store)
    try:
        facade.import_dir(pot_id="p", slug="guide", files=files("oldtext"))
        facade.import_dir(pot_id="p", slug="kept", files=files("keptext"))
        for doc in ("guide", "kept"):
            before_fingerprints(store, doc)
        # An index written before fingerprints existed.
        conn = index._connect()
        conn.execute("UPDATE documents SET fingerprint=NULL")
        conn.commit()

        # Unchanged legacy text stays searchable and is not reported.
        response = reader.read(ReadRequest(pot_id="p", query="keptext"))
        assert len(response.items) == 1
        assert response.meta["stale_hits_dropped"] == 0
        assert _stale_documents(facade) == 0

        with monkeypatch.context() as patch:
            patch.setattr(
                SqliteFtsResourceIndex, "drop_document", lambda *a, **k: False
            )
            facade.delete(pot_id="p", slug="guide")
        with store.restore_snapshot(pot_id="p", payload=snapshot):
            pass
        current, fingerprint = store.current_version(pot_id="p", slug="guide")
        assert (current.revision, fingerprint) == (1, None)

        response = reader.read(ReadRequest(pot_id="p", query="oldtext"))
        assert response.items == ()
        assert response.meta["stale_hits_dropped"] == 1
        assert _stale_documents(facade) == 1

        facade.index_rebuild(pot_id="p")
        assert _stale_documents(facade) == 0
        assert len(reader.read(ReadRequest(pot_id="p", query="newtext")).items) == 1
    finally:
        index.close()
