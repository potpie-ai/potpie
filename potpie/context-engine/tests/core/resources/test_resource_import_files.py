"""``files`` is the form of an import that crosses the wire.

A host — a daemon with another working directory, or a managed service on
another machine — never sees the caller's chunk directory. These tests pin the
two halves of the transport: reading a directory into ``files`` on the caller's
side, and materialising ``files`` back into a directory on the host's side,
with the keys treated as untrusted.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from potpie_context_engine.core.ports import resource_store as module
from potpie_context_engine.core.ports.resource_store import (
    RESOURCE_IMPORT_INVALID,
    RESOURCE_MANIFEST_INVALID,
    ResourceStoreError,
    import_source,
    read_import_files,
)


def _write_directory(root: Path) -> Path:
    root.mkdir(parents=True)
    (root / "meta.json").write_text(
        json.dumps({"sections": [{"slug": "body", "chunks": [{"seq": 0}]}]}),
        encoding="utf-8",
    )
    (root / "body").mkdir()
    (root / "body" / "0000.txt").write_text("alpha\n\nomega", encoding="utf-8")
    return root


def test_read_import_files_keys_every_file_by_posix_relative_path(tmp_path):
    files = read_import_files(_write_directory(tmp_path / "out"))

    assert set(files) == {"meta.json", "body/0000.txt"}
    assert files["body/0000.txt"] == "alpha\n\nomega"


def test_read_import_files_skips_hidden_entries(tmp_path):
    root = _write_directory(tmp_path / "out")
    (root / ".DS_Store").write_bytes(b"\x00\x01")
    (root / ".swp").mkdir()
    (root / ".swp" / "0000.txt").write_text("stale", encoding="utf-8")

    assert set(read_import_files(root)) == {"meta.json", "body/0000.txt"}


def test_read_import_files_refuses_links_outside_the_directory(tmp_path):
    root = _write_directory(tmp_path / "out")
    other = tmp_path / "out-other"
    other.mkdir()
    target = other / "separate.txt"
    target.write_text("separate source", encoding="utf-8")
    try:
        (root / "body" / "0001.txt").symlink_to(target)
    except OSError as exc:
        pytest.skip(f"cannot create file symlinks: {exc}")

    with pytest.raises(ResourceStoreError, match="points outside") as excinfo:
        read_import_files(root)
    assert excinfo.value.code == RESOURCE_IMPORT_INVALID


def test_read_import_files_keeps_links_within_the_directory(tmp_path):
    root = _write_directory(tmp_path / "out")
    try:
        (root / "body" / "0001.txt").symlink_to("0000.txt")
    except OSError as exc:
        pytest.skip(f"cannot create file symlinks: {exc}")

    assert read_import_files(root)["body/0001.txt"] == "alpha\n\nomega"


def test_read_import_files_refuses_a_file_that_is_not_utf8(tmp_path):
    root = _write_directory(tmp_path / "out")
    (root / "body" / "0001.txt").write_bytes(b"\xff\xfe not text")

    with pytest.raises(ResourceStoreError) as excinfo:
        read_import_files(root)
    assert excinfo.value.code == RESOURCE_IMPORT_INVALID
    assert "body/0001.txt" in str(excinfo.value)


def test_read_import_files_rejects_names_that_cannot_be_encoded(tmp_path, monkeypatch):
    root = _write_directory(tmp_path / "out")
    as_posix = Path.as_posix

    def path_with_invalid_byte(path):
        if path == Path("body/0000.txt"):
            return "body/unencodable-\udcff.txt"
        return as_posix(path)

    # Simulate a POSIX directory entry decoded with surrogateescape.
    monkeypatch.setattr(Path, "as_posix", path_with_invalid_byte)

    with pytest.raises(ResourceStoreError, match="file name is not UTF-8") as excinfo:
        read_import_files(root)
    assert excinfo.value.code == RESOURCE_IMPORT_INVALID


def test_read_import_files_refuses_a_missing_or_empty_directory(tmp_path):
    # Same code as a missing meta.json: the agent's repair is the same.
    with pytest.raises(ResourceStoreError) as missing:
        read_import_files(tmp_path / "nowhere")
    assert missing.value.code == RESOURCE_MANIFEST_INVALID

    (tmp_path / "empty").mkdir()
    with pytest.raises(ResourceStoreError) as empty:
        read_import_files(tmp_path / "empty")
    assert empty.value.code == RESOURCE_MANIFEST_INVALID


def test_read_import_files_refuses_a_tree_over_the_byte_cap(tmp_path, monkeypatch):
    root = tmp_path
    (root / "a.txt").write_text("abcd", encoding="utf-8")
    oversized = root / "b.txt"
    oversized.write_text("ééé", encoding="utf-8")
    monkeypatch.setattr(module, "RESOURCE_IMPORT_MAX_BYTES", 8)
    original_open = Path.open

    def fail_read(*_):
        pytest.fail("oversized file content was read")

    def open_file(path, *args, **kwargs):
        stream = original_open(path, *args, **kwargs)
        if path == oversized:
            stream.read = fail_read
        return stream

    monkeypatch.setattr(Path, "open", open_file)

    with pytest.raises(ResourceStoreError) as excinfo:
        read_import_files(root)
    assert excinfo.value.code == RESOURCE_IMPORT_INVALID
    assert "exceeds" in str(excinfo.value)


def test_read_import_files_accepts_exactly_the_byte_cap(tmp_path, monkeypatch):
    (tmp_path / "a.txt").write_bytes(b"ab\r\n")
    (tmp_path / "b.txt").write_text("éé", encoding="utf-8")
    monkeypatch.setattr(module, "RESOURCE_IMPORT_MAX_BYTES", 8)

    assert read_import_files(tmp_path) == {"a.txt": "ab\r\n", "b.txt": "éé"}


def test_read_import_files_refuses_a_file_that_grows_while_reading(
    tmp_path, monkeypatch
):
    path = tmp_path / "a.txt"
    path.write_bytes(b"abcd")
    original_open = Path.open

    def open_file(path, *args, **kwargs):
        stream = original_open(path, *args, **kwargs)
        read = stream.read

        def grow_then_read(size):
            with original_open(path, "ab") as writer:
                writer.write(b"ef")
            return read(size)

        stream.read = grow_then_read
        return stream

    monkeypatch.setattr(Path, "open", open_file)

    with pytest.raises(ResourceStoreError, match="changed while reading") as excinfo:
        read_import_files(tmp_path)
    assert excinfo.value.code == RESOURCE_IMPORT_INVALID


def test_import_source_round_trips_files_through_a_scratch_directory(tmp_path):
    files = read_import_files(_write_directory(tmp_path / "out"))

    with import_source(None, files) as root:
        scratch = root
        assert (root / "meta.json").read_text(encoding="utf-8") == files["meta.json"]
        assert (root / "body" / "0000.txt").read_text(
            encoding="utf-8"
        ) == "alpha\n\nomega"
        assert root != tmp_path / "out"
    assert not scratch.exists(), "the scratch directory must not outlive the block"


def test_import_source_keeps_wire_line_endings(tmp_path, monkeypatch):
    open_path = Path.open

    def open_with_windows_newlines(path, mode="r", *args, **kwargs):
        if mode == "w" and kwargs.get("newline") is None:
            kwargs["newline"] = "\r\n"
        return open_path(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_with_windows_newlines)
    text = "first\r\nsecond\nlast\r"

    with import_source(None, {"body/0000.txt": text}) as root:
        assert (root / "body" / "0000.txt").read_bytes() == text.encode("utf-8")


def test_import_source_hands_a_path_straight_through(tmp_path):
    root = _write_directory(tmp_path / "out")

    with import_source(root, None) as given:
        assert given == root
    assert root.exists()


def test_import_source_needs_exactly_one_form(tmp_path):
    with pytest.raises(ResourceStoreError) as neither:
        with import_source(None, None):
            pass
    assert neither.value.code == RESOURCE_IMPORT_INVALID

    with pytest.raises(ResourceStoreError) as both:
        with import_source(tmp_path, {"meta.json": "{}"}):
            pass
    assert both.value.code == RESOURCE_IMPORT_INVALID


@pytest.mark.parametrize(
    "name",
    [
        "../escape.txt",
        "/etc/passwd",
        "body/../../x.txt",
        "",
        " meta.json",
        "body\\0000.txt",
    ],
)
def test_import_source_refuses_a_key_that_leaves_the_scratch_directory(name, tmp_path):
    files = {"meta.json": "{}", name: "payload"}

    with pytest.raises(ResourceStoreError) as excinfo:
        with import_source(None, files):
            pass
    assert excinfo.value.code == RESOURCE_IMPORT_INVALID
    assert name.strip() in str(excinfo.value) or "invalid file name" in str(
        excinfo.value
    )
    assert not (tmp_path / "escape.txt").exists()


def test_import_source_refuses_a_non_text_value():
    with pytest.raises(ResourceStoreError) as excinfo:
        with import_source(None, {"meta.json": b"{}"}):  # type: ignore[dict-item]
            pass
    assert excinfo.value.code == RESOURCE_IMPORT_INVALID


@pytest.mark.parametrize("backend", ["local", "memory"])
def test_partial_pdf_reimports_use_the_canonical_skipped_pages(backend, tmp_path):
    from potpie_context_engine.adapters.outbound.resources import LocalResourceStore
    from potpie_context_engine.testing import InMemoryResourceStore

    store = (
        LocalResourceStore(home=tmp_path / "resources")
        if backend == "local"
        else InMemoryResourceStore()
    )

    def prepare(pages):
        manifest = {
            "skipped_pages": pages,
            "sections": [
                {
                    "slug": "body",
                    "content_hash": "same",
                    "chunks": [{"seq": 0, "label": "Page 2", "page": 2}],
                }
            ],
        }
        return store.prepare_import(
            pot_id="p",
            slug="guide",
            source_kind="pdf",
            files={"meta.json": json.dumps(manifest), "body/0000.txt": "Example text"},
        )

    assert prepare([3, 1])().revision == 1
    store.set_pending_review(
        pot_id="p",
        slug="guide",
        expected_revision=1,
        refs=("potpie://res/guide/body/0000@rev1",),
        sections=("body",),
        reason="test",
    )
    assert prepare([1, 3])().revision == 1
    assert prepare([3])().revision == 2
    for invalid in (None, "2", [True], [1.0], [0], [2001], [3, 3], [1] * 2_001):
        with pytest.raises(ResourceStoreError, match="skipped_pages") as excinfo:
            prepare(invalid)
        assert excinfo.value.code == RESOURCE_MANIFEST_INVALID
    assert prepare([3])().revision == 2
    assert prepare([])().revision == 3


@pytest.mark.parametrize("source_kind", ["pdf", "fixture-pdf-plugin"])
def test_partial_pdf_metadata_survives_revision_changes_and_snapshot_restore(
    tmp_path, source_kind
):
    from potpie_context_engine.adapters.outbound.resources.local_resource_store import (
        LocalResourceStore,
    )

    store = LocalResourceStore(home=tmp_path / "original")
    manifest = {
        "source_kind": source_kind,
        "skipped_pages": [1, 3],
        "sections": [
            {
                "slug": "body",
                "content_hash": "same",
                "chunks": [{"seq": 0, "label": "Page 2", "page": 2}],
            }
        ],
    }

    def upload():
        return store.import_dir(
            pot_id="p",
            slug="guide",
            files={"meta.json": json.dumps(manifest), "body/0000.txt": "Example text"},
        )

    assert upload().revision == 1
    assert upload().revision == 1
    store.set_pending_review(
        pot_id="p",
        slug="guide",
        expected_revision=1,
        refs=("potpie://res/guide/body/0000@rev1",),
        sections=("body",),
        reason="test",
    )
    assert json.loads(store.export_snapshot(pot_id="p")["files"]["guide/meta.json"])[
        "skipped_pages"
    ] == [1, 3]
    manifest["skipped_pages"] = [3]
    assert upload().revision == 2
    archive = store.export_snapshot(pot_id="p")
    assert json.loads(archive["files"]["guide/meta.json"])["skipped_pages"] == [3]
    assert json.loads(archive["files"]["guide/.versions/1/meta.json"])[
        "skipped_pages"
    ] == [1, 3]
    target = LocalResourceStore(home=tmp_path / "restored")
    with target.restore_snapshot(pot_id="p", payload=archive):
        pass
    assert target.export_snapshot(pot_id="p") == archive

    # Older stored manifests can carry metadata accepted by earlier versions.
    legacy_manifest = json.loads(archive["files"]["guide/meta.json"])
    legacy_manifest["skipped_pages"] = [3, 3]
    archive["files"]["guide/meta.json"] = json.dumps(legacy_manifest)
    with target.restore_snapshot(pot_id="legacy", payload=archive):
        pass
    assert target.export_snapshot(pot_id="legacy") == archive


def test_an_aborted_import_leaves_a_restored_archive_of_the_live_revision_intact(
    tmp_path, monkeypatch
):
    from potpie_context_engine.adapters.outbound.resources import (
        local_resource_store,
    )

    source = local_resource_store.LocalResourceStore(home=tmp_path / "source")

    def upload(store, text):
        manifest = {
            "sections": [{"slug": "body", "chunks": [{"seq": 0, "label": "Body"}]}]
        }
        return store.import_dir(
            pot_id="p",
            slug="guide",
            files={"meta.json": json.dumps(manifest), "body/0000.txt": text},
        )

    upload(source, "one")
    upload(source, "two")
    archive = source.export_snapshot(pot_id="p")
    # A restored snapshot may already archive the live revision 2.
    files = archive["files"]
    files["guide/.versions/2/meta.json"] = files["guide/meta.json"]
    files["guide/.versions/2/body/0000.txt"] = "archived two"
    target = local_resource_store.LocalResourceStore(home=tmp_path / "target")
    with target.restore_snapshot(pot_id="p", payload=archive):
        pass

    def abort(**_):
        raise RuntimeError("import aborted before the swap")

    monkeypatch.setattr(local_resource_store, "_swap_into_place", abort)
    with pytest.raises(RuntimeError):
        upload(target, "three")

    files = target.export_snapshot(pot_id="p")["files"]
    assert files["guide/.versions/2/body/0000.txt"] == "archived two"
