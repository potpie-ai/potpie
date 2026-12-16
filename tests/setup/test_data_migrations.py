"""Upgrading a Potpie home: backup first, restore on failure, refuse newer data."""

# ruff: noqa: S101 - pytest unit tests use assertions intentionally.

from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest
from potpie_context_engine.core.lifecycle import FAILED

from potpie.setup import data_migrations
from potpie.setup.data_migrations import (
    CURRENT_FORMAT,
    DataMigrationError,
    GraphServerRunning,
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


def _OWNS_ALL(_home):
    return ("pots.json", "context_graph")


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
        data_migrations,
        "MIGRATIONS",
        (Migration(CURRENT_FORMAT, "x", half_done, owns=_OWNS_ALL),),
    )
    with pytest.raises(DataMigrationError, match="disk said no.*restored"):
        migrate_home(home)

    assert _snapshot(home) == before
    assert read_format(home) is None


def test_a_rollback_does_not_bring_back_a_clean_exit_in_progress(tmp_path, monkeypatch):
    # An older daemon stops its graph server at interpreter exit, removing the
    # server's settings file last. A backup taken before that would put the
    # file back on a rollback, where it reads as a crash nothing clears.
    from potpie_context_engine.adapters.outbound.graph import falkordb_writer

    home = _old_home(tmp_path)
    settings = home / "context_graph" / "falkordb.db.settings"
    settings.write_text(json.dumps({"pidfile": str(tmp_path / "gone.pid")}))

    def exit_finishes(_seconds):
        settings.unlink(missing_ok=True)

    monkeypatch.setattr(
        falkordb_writer,
        "time",
        SimpleNamespace(monotonic=time.monotonic, sleep=exit_finishes),
    )

    def fails(_home):
        raise RuntimeError("repair failed")

    monkeypatch.setattr(
        data_migrations,
        "MIGRATIONS",
        (Migration(CURRENT_FORMAT, "x", fails, owns=_OWNS_ALL, graph_server=True),),
    )
    with pytest.raises(DataMigrationError, match="repair failed.*restored"):
        migrate_home(home)

    assert not settings.exists()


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

    def restore_fails(*_args):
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


def _graph_outside(home, tmp_path, where):
    """Point the graph somewhere the backup does not copy; return that file."""
    if where == "outside":
        graph = tmp_path / "elsewhere" / "falkordb.db"
        graph.parent.mkdir()
        graph.write_bytes(b"graph")
        return graph, graph
    if where == "logs":
        graph = home / "logs" / "falkordb.db"
        graph.write_bytes(b"graph")
        return graph, graph
    # The backup copies a symlinked appendonlydir as the link, not its files.
    real = tmp_path / "elsewhere" / "appendonlydir"
    real.mkdir(parents=True)
    (real / "falkordb.aof.1.incr.aof").write_bytes(b"graph")
    (home / "context_graph" / "appendonlydir").symlink_to(real)
    return home / "context_graph" / "falkordb.db", real / "falkordb.aof.1.incr.aof"


@pytest.mark.parametrize("where", ["outside", "logs", "symlinked_aof"])
def test_a_graph_the_backup_misses_is_refused_before_it_is_opened(
    tmp_path, monkeypatch, where
):
    home = _old_home(tmp_path)
    (home / "logs" / "potpied.log").write_text("keep me")
    graph, data = _graph_outside(home, tmp_path, where)
    monkeypatch.setenv("CONTEXT_ENGINE_FALKORDB_LITE_PATH", str(graph))

    # The real migration list: the refusal must come before any backup or rollback.
    with pytest.raises(DataMigrationError, match="does not cover"):
        migrate_home(home)

    assert data.read_bytes() == b"graph"
    assert (home / "logs" / "potpied.log").read_text() == "keep me"
    assert not (home / "backups").exists()
    assert read_format(home) is None


def test_a_graph_server_that_attaches_mid_upgrade_blocks_the_restore(
    tmp_path, monkeypatch
):
    from potpie_context_engine.adapters.outbound.graph import falkordb_writer

    home = _old_home(tmp_path)
    monkeypatch.setenv(
        "CONTEXT_ENGINE_FALKORDB_LITE_PATH", str(home / "context_graph" / "falkordb.db")
    )
    attached = []
    monkeypatch.setattr(
        falkordb_writer, "embedded_server_is_running", lambda _path: bool(attached)
    )

    def attach_then_fail(path):
        (path / "pots.json").write_text("{}")
        attached.append(True)  # another process's server opens the graph now
        raise RuntimeError("migration broke")

    monkeypatch.setattr(
        data_migrations,
        "MIGRATIONS",
        (Migration(CURRENT_FORMAT, "x", attach_then_fail, graph_server=True),),
    )
    with pytest.raises(DataMigrationError) as raised:
        migrate_home(home)

    message = str(raised.value)
    assert "FalkorDB Lite server" in message and "by hand" in message
    # Nothing was replaced under the live server, and the backup is whole.
    assert (home / "pots.json").read_text() == "{}"
    (backup,) = (home / "backups").iterdir()
    assert (backup / "pots.json").read_text() == '{"pots": {}}'


def test_the_graph_repaired_is_the_one_in_the_home_given(tmp_path, monkeypatch):
    from potpie_context_engine.adapters.outbound.graph import (
        falkordb_record_ids,
        falkordb_writer,
    )

    home = _old_home(tmp_path)
    other = tmp_path / "other-home"
    other.mkdir()
    monkeypatch.setenv("CONTEXT_ENGINE_HOME", str(other))
    monkeypatch.delenv("CONTEXT_ENGINE_FALKORDB_LITE_PATH", raising=False)
    monkeypatch.delenv("FALKORDB_LITE_PATH", raising=False)
    opened = []
    monkeypatch.setattr(
        falkordb_writer,
        "build_falkordb_database",
        lambda settings: opened.append(settings.falkordb_lite_path()),
    )
    monkeypatch.setattr(
        falkordb_record_ids,
        "backfill_record_ids",
        lambda _db, _graph: falkordb_record_ids.RecordIdBackfill(),
    )
    monkeypatch.setattr(
        data_migrations,
        "MIGRATIONS",
        (Migration(CURRENT_FORMAT, "x", data_migrations._falkordb_record_ids),),
    )

    migrate_home(home)

    assert opened == [str(home / "context_graph" / "falkordb.db")]


def test_a_graph_server_another_process_runs_stops_the_upgrade(tmp_path, monkeypatch):
    from potpie_context_engine.adapters.outbound.graph import falkordb_writer

    home = _old_home(tmp_path)
    before = _snapshot(home)
    monkeypatch.setattr(falkordb_writer, "embedded_server_is_running", lambda _p: True)

    with pytest.raises(GraphServerRunning):
        migrate_home(home)
    # Setup must stop here: unlike a daemon, no restart will upgrade it later.
    assert data_migrations.HomeMigrator(home).migrate().state == FAILED

    assert _snapshot(home) == before
    assert not (home / "backups").exists()


def test_a_symlinked_store_is_still_a_link_after_a_failed_upgrade(
    tmp_path, monkeypatch
):
    home = _old_home(tmp_path)
    real = tmp_path / "elsewhere" / "pots.json"
    real.parent.mkdir()
    real.write_text('{"pots": {"a": {}}}')
    (home / "pots.json").unlink()
    (home / "pots.json").symlink_to(real)

    def broken(path):
        raise RuntimeError("migration broke")

    monkeypatch.setattr(
        data_migrations,
        "MIGRATIONS",
        (Migration(CURRENT_FORMAT, "x", broken, owns=_OWNS_ALL),),
    )
    with pytest.raises(DataMigrationError, match="restored"):
        migrate_home(home)

    assert (home / "pots.json").is_symlink()
    assert (home / "pots.json").resolve() == real.resolve()


def test_a_retry_in_the_same_second_gets_its_own_backup(tmp_path, monkeypatch):
    home = _old_home(tmp_path)
    attempts = []

    def fails_once(path):
        attempts.append(True)
        if len(attempts) == 1:
            raise RuntimeError("first attempt broke")
        return "done"

    monkeypatch.setattr(
        data_migrations, "MIGRATIONS", (Migration(CURRENT_FORMAT, "x", fails_once),)
    )
    with pytest.raises(DataMigrationError):
        migrate_home(home)
    report = migrate_home(home)

    assert report.applied == ("done",)
    assert len(list((home / "backups").iterdir())) == 2


@pytest.mark.parametrize(
    ("target", "via"),
    [
        ("elsewhere/format.json", None),
        (".potpie/data/x.sock", None),
        # A covered target reached through a link the backup skips.
        (".potpie/data/format.json", ".potpie/data/x.sock"),
        # A target the backup copies: a rollback still puts back only the link.
        (".potpie/data/format.json", None),
        # ...or through a skipped link to the directory that holds it.
        (".potpie/data/real/format.json", ".potpie/data/x.sock/"),
    ],
)
def test_a_linked_format_file_is_refused(tmp_path, monkeypatch, target, via):
    home = _old_home(tmp_path)
    real = tmp_path / target
    real.parent.mkdir(parents=True)
    real.write_text(json.dumps({"format": 1}))
    link = real
    if via and via.endswith("/"):
        (tmp_path / via).symlink_to(real.parent, target_is_directory=True)
        link = tmp_path / via / real.name
    elif via:
        link = tmp_path / via
        link.symlink_to(real)
    (home / "format.json").symlink_to(link)
    applied = []
    monkeypatch.setattr(
        data_migrations,
        "MIGRATIONS",
        (Migration(CURRENT_FORMAT, "x", lambda _home: applied.append(1) or "ran"),),
    )

    with pytest.raises(DataMigrationError, match="is a link"):
        migrate_home(home)

    assert applied == []
    assert json.loads(real.read_text()) == {"format": 1}
    assert not (home / "backups").exists()


def test_a_rollback_keeps_what_another_process_wrote_to_other_stores(
    tmp_path, monkeypatch
):
    from potpie.pots.local_store import LocalPotStore

    home = _old_home(tmp_path)
    (home / "pots.json").unlink()

    def graph_breaks(path):
        LocalPotStore(home=path).create(name="made-meanwhile")  # another process
        (path / "context_graph" / "falkordb.db").write_bytes(b"half migrated")
        raise RuntimeError("graph broke")

    monkeypatch.setattr(
        data_migrations,
        "MIGRATIONS",
        (
            Migration(
                CURRENT_FORMAT, "x", graph_breaks, owns=lambda _h: ("context_graph",)
            ),
        ),
    )
    with pytest.raises(DataMigrationError, match="restored"):
        migrate_home(home)

    assert (home / "context_graph" / "falkordb.db").read_bytes() == b"graph"
    names = [pot["name"] for pot in LocalPotStore(home=home).list_pots()]
    assert names == ["made-meanwhile"]


def test_backups_the_user_saved_are_never_pruned(tmp_path, monkeypatch):
    home = _old_home(tmp_path)
    for name in ("before-trip", "zz-keep-me"):
        (home / "backups" / name).mkdir(parents=True)
    monkeypatch.setattr(
        data_migrations,
        "MIGRATIONS",
        (Migration(CURRENT_FORMAT, "x", lambda _home: "ran"),),
    )

    report = migrate_home(home)

    assert report.backup.is_dir()
    assert (home / "backups" / "before-trip").is_dir()
    assert (home / "backups" / "zz-keep-me").is_dir()


def test_a_configured_graph_alone_makes_a_home_old(tmp_path, monkeypatch):
    home = tmp_path / ".potpie"
    graph = home / "custom" / "falkordb.db"
    graph.parent.mkdir(parents=True)
    graph.write_bytes(b"graph")
    monkeypatch.setenv("CONTEXT_ENGINE_FALKORDB_LITE_PATH", str(graph))
    ran = []
    monkeypatch.setattr(
        data_migrations,
        "MIGRATIONS",
        (Migration(CURRENT_FORMAT, "x", lambda _home: ran.append(1) or "ran"),),
    )

    report = migrate_home(home)

    assert report.from_format == 1 and ran == [1]


_LEAK_SERVER = """
import os, sys
from redislite.falkordb_client import FalkorDB
FalkorDB(sys.argv[1]).select_graph("g").query("CREATE (:N {v: 1})")
os._exit(0)  # skip the exit hook, as a 2.0.0 daemon leaks its server
"""


def test_a_server_an_old_daemon_left_behind_is_stopped_then_upgraded(
    tmp_path, monkeypatch
):
    pytest.importorskip("redislite")
    import subprocess
    import sys

    from potpie_context_engine.adapters.outbound.graph import falkordb_writer

    home = _old_home(tmp_path)
    graph = home / "context_graph" / "falkordb.db"
    graph.unlink()
    subprocess.run([sys.executable, "-c", _LEAK_SERVER, str(graph)], check=True)
    assert falkordb_writer.embedded_server_is_running(str(graph))
    monkeypatch.setattr(
        data_migrations,
        "MIGRATIONS",
        (Migration(CURRENT_FORMAT, "x", lambda _home: "ran", graph_server=True),),
    )

    try:
        assert migrate_home(home).applied == ("ran",)
        assert not falkordb_writer.embedded_server_is_running(str(graph))
        assert graph.exists()  # saved on the way down
    finally:
        falkordb_writer.stop_orphaned_embedded_server(str(graph))


def test_a_server_a_process_is_still_using_is_refused(tmp_path):
    pytest.importorskip("redislite")
    from redislite.falkordb_client import FalkorDB

    home = _old_home(tmp_path)
    graph = home / "context_graph" / "falkordb.db"
    graph.unlink()
    client = FalkorDB(str(graph))
    try:
        with pytest.raises(GraphServerRunning):
            migrate_home(home)
        client.select_graph("g").query("RETURN 1")  # still serving
    finally:
        client.connection.shutdown(save=False, now=True, force=True)


def test_a_refused_upgrade_leaves_an_orphaned_server_running(tmp_path, monkeypatch):
    pytest.importorskip("redislite")
    import subprocess
    import sys

    from potpie_context_engine.adapters.outbound.graph import falkordb_writer

    home = _old_home(tmp_path)
    graph = tmp_path / "elsewhere" / "falkordb.db"
    graph.parent.mkdir()
    subprocess.run([sys.executable, "-c", _LEAK_SERVER, str(graph)], check=True)
    before = sorted(p.name for p in graph.parent.iterdir())
    monkeypatch.setenv("CONTEXT_ENGINE_FALKORDB_LITE_PATH", str(graph))

    try:
        with pytest.raises(DataMigrationError, match="does not cover"):
            migrate_home(home)
        assert falkordb_writer.embedded_server_is_running(str(graph))
        assert sorted(p.name for p in graph.parent.iterdir()) == before
        assert not (home / "backups").exists()
    finally:
        falkordb_writer.stop_orphaned_embedded_server(str(graph))


def test_an_embedded_only_upgrade_leaves_an_unrelated_falkordb_server_alone(
    tmp_path, monkeypatch
):
    pytest.importorskip("redislite")
    import subprocess
    import sys

    from potpie_context_engine.adapters.outbound.graph import falkordb_writer

    home = tmp_path / ".potpie"
    home.mkdir()
    (home / "format.json").write_text('{"format": 2}')
    (home / "graph.json").write_text("not json")  # so 0003 fails and restores
    graph = tmp_path / "elsewhere" / "falkordb.db"
    graph.parent.mkdir()
    subprocess.run([sys.executable, "-c", _LEAK_SERVER, str(graph)], check=True)
    before = {p.name: p.read_bytes() for p in graph.parent.iterdir() if p.is_file()}
    monkeypatch.setenv("CONTEXT_ENGINE_FALKORDB_LITE_PATH", str(graph))

    try:
        with pytest.raises(DataMigrationError, match="0003-embedded-record-ids"):
            migrate_home(home)
        assert falkordb_writer.embedded_server_is_running(str(graph))
        after = {p.name: p.read_bytes() for p in graph.parent.iterdir() if p.is_file()}
        assert after == before
        assert (home / "graph.json").read_text() == "not json"
    finally:
        falkordb_writer.stop_orphaned_embedded_server(str(graph))


def test_a_failed_upgrade_restores_the_graph_log_beside_a_graph_in_the_home(
    tmp_path, monkeypatch
):
    pytest.importorskip("redislite")
    from potpie_context_engine.adapters.outbound.graph import (
        falkordb_record_ids,
        falkordb_writer,
    )

    home = _old_home(tmp_path)
    (home / "context_graph" / "falkordb.db").unlink()
    graph = home / "falkordb.db"  # so its log is a home entry of its own
    monkeypatch.setenv("CONTEXT_ENGINE_FALKORDB_LITE_PATH", str(graph))

    class _Lite:
        def falkordb_mode(self):
            return "lite"

        def falkordb_lite_path(self):
            return str(graph)

    falkordb_writer.build_falkordb_database(_Lite()).select_graph("g").query(
        "CREATE (:N)"
    )
    falkordb_writer.shutdown_embedded_servers()
    log = home / "appendonlydir"
    before = {p.name: p.read_bytes() for p in log.iterdir()}

    def write_then_fail(database, _graph):
        database.select_graph("g").query("CREATE (:N)")
        raise RuntimeError("migration broke")

    monkeypatch.setattr(falkordb_record_ids, "backfill_record_ids", write_then_fail)

    with pytest.raises(DataMigrationError, match="unchanged"):
        migrate_home(home)

    assert {p.name: p.read_bytes() for p in log.iterdir()} == before


def test_an_override_does_not_leave_the_default_graph_unupgraded(tmp_path, monkeypatch):
    from potpie_context_engine.adapters.outbound.graph import (
        falkordb_record_ids,
        falkordb_writer,
    )

    home = _old_home(tmp_path)
    default = home / "context_graph" / "falkordb.db"
    monkeypatch.setenv("CONTEXT_ENGINE_FALKORDB_LITE_PATH", str(tmp_path / "x.db"))
    opened = []
    monkeypatch.setattr(
        falkordb_writer,
        "build_falkordb_database",
        lambda settings: opened.append(settings.falkordb_lite_path()),
    )
    monkeypatch.setattr(
        falkordb_record_ids,
        "backfill_record_ids",
        lambda _db, _graph: falkordb_record_ids.RecordIdBackfill(),
    )

    migrate_home(home)
    assert opened == [str(default)]

    # With the override gone, the next start finds that graph already upgraded.
    monkeypatch.delenv("CONTEXT_ENGINE_FALKORDB_LITE_PATH")
    assert migrate_home(home).applied == ()
    assert opened == [str(default)]
