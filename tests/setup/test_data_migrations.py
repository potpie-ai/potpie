"""Upgrading a Potpie home: backup first, restore on failure, refuse newer data."""

# ruff: noqa: S101 - pytest unit tests use assertions intentionally.

from __future__ import annotations

import json

import pytest

from potpie.setup import data_migrations
from potpie.setup.data_migrations import (
    CURRENT_FORMAT,
    DataMigrationError,
    Migration,
    migrate_home,
    read_format,
)


def _old_home(tmp_path):
    """A home a release up to 2.0.2 left: data, but no format file."""
    home = tmp_path / ".potpie"
    (home / "context_graph").mkdir(parents=True)
    (home / "context_graph" / "falkordb.db").write_bytes(b"graph")
    (home / "pots.json").write_text('{"pots": {}}')
    (home / "logs").mkdir()
    return home


def _snapshot(home):
    return {
        str(path.relative_to(home)): path.read_bytes()
        for path in sorted(home.rglob("*"))
        if path.is_file()
        and path.parts[len(home.parts)] not in {"backups", "logs"}
        and not path.name.endswith(".lock")
    }


def test_an_old_home_is_backed_up_then_upgraded(tmp_path, monkeypatch):
    home = _old_home(tmp_path)
    before = _snapshot(home)

    def rewrite(path):
        (path / "pots.json").write_text('{"pots": {}, "upgraded": true}')
        return "rewrote pots"

    monkeypatch.setattr(
        data_migrations, "MIGRATIONS", (Migration(CURRENT_FORMAT, "x", rewrite),)
    )
    report = migrate_home(home)

    assert report.applied == ("rewrote pots",)
    assert report.from_format == 1
    assert read_format(home) == CURRENT_FORMAT
    assert json.loads((home / "pots.json").read_text())["upgraded"] is True
    assert _snapshot(report.backup) == before
    # Already current: nothing runs, and no new backup is taken.
    assert migrate_home(home).applied == ()
    assert len(list((home / "backups").iterdir())) == 1


def test_a_failed_upgrade_leaves_the_home_as_it_was(tmp_path, monkeypatch):
    home = _old_home(tmp_path)
    before = _snapshot(home)

    def half_done(path):
        (path / "pots.json").write_text("{}")
        (path / "context_graph" / "falkordb.db").unlink()
        (path / "context_graph" / "new.db").write_bytes(b"partial")
        raise RuntimeError("disk said no")

    monkeypatch.setattr(
        data_migrations, "MIGRATIONS", (Migration(CURRENT_FORMAT, "x", half_done),)
    )
    with pytest.raises(DataMigrationError, match="disk said no.*restored"):
        migrate_home(home)

    assert _snapshot(home) == before
    assert read_format(home) is None


def test_data_from_a_newer_release_is_refused_untouched(tmp_path):
    home = _old_home(tmp_path)
    (home / "format.json").write_text(
        json.dumps({"format": CURRENT_FORMAT + 1, "written_by": "potpie 9.0.0"})
    )
    before = _snapshot(home)

    with pytest.raises(DataMigrationError, match="potpie 9.0.0"):
        migrate_home(home)

    assert _snapshot(home) == before
    assert not (home / "backups").exists()


def test_a_new_home_starts_at_the_current_format(tmp_path):
    home = tmp_path / ".potpie"

    assert migrate_home(home).applied == ()
    assert read_format(home) == CURRENT_FORMAT


def test_a_failed_restore_reports_both_errors_and_the_backup(tmp_path, monkeypatch):
    home = _old_home(tmp_path)

    def broken(path):
        raise RuntimeError("migration broke")

    def restore_fails(home, backup):
        raise OSError("restore broke")

    monkeypatch.setattr(
        data_migrations, "MIGRATIONS", (Migration(CURRENT_FORMAT, "x", broken),)
    )
    monkeypatch.setattr(data_migrations, "_restore", restore_fails)
    with pytest.raises(DataMigrationError) as raised:
        migrate_home(home)

    message = str(raised.value)
    assert "migration broke" in message and "restore broke" in message
    assert str(home / "backups") in message
    assert "unchanged" not in message


def test_a_graph_outside_the_home_is_refused_before_it_is_opened(tmp_path, monkeypatch):
    home = _old_home(tmp_path)
    outside = tmp_path / "elsewhere" / "falkordb.db"
    outside.parent.mkdir()
    outside.write_bytes(b"graph")
    monkeypatch.setenv("CONTEXT_ENGINE_FALKORDB_LITE_PATH", str(outside))
    monkeypatch.setattr(
        data_migrations,
        "MIGRATIONS",
        (Migration(CURRENT_FORMAT, "x", data_migrations._falkordb_record_ids),),
    )

    with pytest.raises(DataMigrationError, match="outside"):
        migrate_home(home)

    assert outside.read_bytes() == b"graph"
    assert read_format(home) is None
