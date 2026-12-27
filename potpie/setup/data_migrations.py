"""Upgrade the data in a Potpie home to the format this release writes.

``<home>/format.json`` records which format the home's data is in. A home with
data but no format file was written by a release up to 2.0.2 and counts as
format 1; a home with no data starts at the current format.

Before the first pending migration, every stateful file in the home is copied
to ``<home>/backups/<time>-f<from>-to-f<to>``. If a migration fails, the
entries the pending migrations own, and the format file, are put back from that
copy, so the stores they touch are exactly as the previous release left them.
Other stores, such as the pot catalog, stay as they are: another process may
have written to them since. A home in a newer format than this release knows
is refused untouched.

The daemon runs this before it opens any store, and ``potpie setup`` runs it
before it provisions the graph. Nothing else may have the stores open, so it
refuses to run while a daemon holds the home.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import NoReturn

from potpie import build_info
from potpie.config.local_paths import default_home
from potpie.config.local_state import local_json_transaction
from potpie.runtime.ownership import RuntimeOwnershipLock
from potpie_context_engine import Failure
from potpie_context_engine.core.lifecycle import DONE, FAILED, SKIPPED, StepResult

logger = logging.getLogger(__name__)

FORMAT_FILE = "format.json"
CURRENT_FORMAT = 3
_BACKUPS = "backups"
_KEEP_BACKUPS = 2
_BACKUP_NAME = re.compile(r"\d{8}T\d{6}(\d{6})?Z-f\d+-to-f\d+")
_LOCK_WAIT_S = 120.0
# Derived, rebuildable, or owned by a running process: never backed up.
_NOT_BACKED_UP = frozenset({_BACKUPS, "models", "logs", "index", "discovery.json"})


class DataMigrationError(RuntimeError):
    """The home could not be brought to the current format; it is unchanged."""


class DaemonHoldsHome(DataMigrationError):
    """A running daemon has the stores open, so nothing may migrate them."""


class GraphServerRunning(DataMigrationError):
    """Another process's FalkorDB Lite server has the graph open; stop it first."""


@dataclass(frozen=True, slots=True)
class Migration:
    target: int
    id: str
    apply: Callable[[Path], str]
    # The top-level home entries ``apply`` may change, put back if it fails.
    owns: Callable[[Path], tuple[str, ...]] = lambda _home: ()
    # Raises before the backup is taken when a failure could not be undone.
    check: Callable[[Path], None] = lambda _home: None
    # ``apply`` opens the FalkorDB Lite graph, so no other server may hold it.
    graph_server: bool = False


@dataclass(frozen=True, slots=True)
class MigrationReport:
    from_format: int
    to_format: int
    applied: tuple[str, ...] = ()
    backup: Path | None = None

    def summary(self) -> str:
        if not self.applied:
            return f"data is current (format {self.to_format})"
        return (
            f"upgraded data from format {self.from_format} to {self.to_format}: "
            f"{'; '.join(self.applied)}. Backup: {self.backup}"
        )


def _falkordb_record_ids(home: Path) -> str:
    """Records from releases up to 2.0.1 have a ``uuid`` but no ``record_id``."""
    details = [_repair_falkordb_graph(path) for path in _lite_paths(home)]
    return "; ".join(details)


def _repair_falkordb_graph(path: Path) -> str:
    from potpie_context_engine.adapters.outbound.graph.falkordb_record_ids import (
        backfill_record_ids,
    )
    from potpie_context_engine.adapters.outbound.graph.falkordb_writer import (
        build_falkordb_database,
    )
    from potpie_context_engine.adapters.outbound.settings_env import (
        EnvContextEngineSettings,
    )

    class _LiteSettings(EnvContextEngineSettings):
        # The local graph needs the repair even while server mode is selected,
        # or switching back to lite later would find it unrepaired.
        def falkordb_mode(self) -> str:
            return "lite"

        def falkordb_lite_path(self) -> str:
            return str(path)

    settings = _LiteSettings()
    if not path.exists() and not (path.parent / "appendonlydir").exists():
        return f"no local FalkorDB graph at {path}"
    database = build_falkordb_database(settings)
    done = backfill_record_ids(database, settings.falkordb_graph_name())
    if done.unidentified:
        logger.warning(
            "%d FalkorDB entities have neither record_id nor uuid; "
            "writes that touch them will still fail",
            done.unidentified,
        )
    return (
        f"gave {done.entities} entities and {done.claims} claims "
        "the record_id this release requires"
    )


def _falkordb_graph_is_backed_up(home: Path) -> None:
    """Refuse, before the backup, a graph file a rollback could not put back."""
    for file in _falkordb_files(home):
        if (file.exists() or file.is_symlink()) and not _backed_up(home, file):
            raise DataMigrationError(
                f"the FalkorDB graph file {file} is stored at {file.resolve()}, "
                f"which the backup of {home} does not cover. Copy the graph "
                "somewhere safe, then point CONTEXT_ENGINE_FALKORDB_LITE_PATH "
                f"at {home / 'context_graph'}, or unset it"
            )


def _falkordb_files(home: Path) -> list[Path]:
    """Every file opening the FalkorDB Lite graphs may change."""
    files: list[Path] = []
    for path in _lite_paths(home):
        aof = path.parent / "appendonlydir"
        # A live server's settings file stands for data it has not saved yet.
        settings = path.with_name(path.name + ".settings")
        files += [path, settings, aof, *(aof.iterdir() if aof.is_dir() else ())]
    return files


def _falkordb_owns(home: Path) -> tuple[str, ...]:
    """The home entries holding the graph files, where they are and where they lead."""
    return tuple(
        {
            name
            for file in _falkordb_files(home)
            for place in (file, Path(os.path.realpath(file)))
            for name in _top_level(home, place)
        }
    )


def _embedded_record_ids(home: Path) -> str:
    """``embedded`` records from releases up to 2.0.1 have no id at all."""
    from potpie_context_engine.adapters.outbound.graph.embedded_record_ids import (
        backfill_embedded_record_ids,
    )

    path = home / "graph.json"
    if not path.exists():
        return "no embedded graph"
    entities, claims = backfill_embedded_record_ids(path)
    return f"gave {entities} embedded entities and {claims} claims a record_id"


MIGRATIONS: tuple[Migration, ...] = (
    Migration(
        2,
        "0002-falkordb-record-ids",
        _falkordb_record_ids,
        owns=_falkordb_owns,
        check=_falkordb_graph_is_backed_up,
        graph_server=True,
    ),
    Migration(
        3,
        "0003-embedded-record-ids",
        _embedded_record_ids,
        owns=lambda _home: ("graph.json",),
    ),
)


def migrate_home(home: Path | None = None) -> MigrationReport:
    """Bring ``home`` to :data:`CURRENT_FORMAT`, backing it up first."""
    home = (home or default_home()).resolve()
    home.mkdir(parents=True, exist_ok=True)
    with _migration_lock(home):
        found = read_format(home)
        current = (
            found if found is not None else (1 if _has_data(home) else CURRENT_FORMAT)
        )
        if current > CURRENT_FORMAT:
            raise DataMigrationError(
                f"the data in {home} is in format {current}, written by "
                f"{_written_by(home)}; this release reads up to format "
                f"{CURRENT_FORMAT}. Upgrade Potpie, or restore a backup from "
                f"{home / _BACKUPS} that this release wrote"
            )
        pending = [m for m in MIGRATIONS if m.target > current]
        if not pending:
            if found is None:
                _write_format(home, current, applied=None)
            return MigrationReport(current, current)
        _refuse_if_daemon_holds(home)
        marker = home / FORMAT_FILE
        if marker.is_symlink():
            # Each step records its format through the link, but a rollback
            # puts back only the link, so a retry would skip a step.
            raise DataMigrationError(
                f"{marker} is a link to {marker.resolve()}, so a failed upgrade "
                "could not be rolled back. Replace the link with a copy of that "
                "file, then retry"
            )
        for migration in pending:
            migration.check(home)
        # Only when a step opens that graph, whose files the backup then
        # covers; and last: it may stop and save an orphaned server, which a
        # refusal above must not have done.
        graph_server = any(m.graph_server for m in pending)
        if graph_server:
            _refuse_if_graph_server_runs(home)
        backup = _back_up(home, f"f{current}-to-f{CURRENT_FORMAT}")
        applied: list[str] = []
        for migration in pending:
            logger.info("upgrading Potpie data: %s", migration.id)
            try:
                detail = migration.apply(home)
                _write_format(home, migration.target, applied=(migration.id, backup))
            except Exception as exc:
                # Only entries the backup copied: anything else stays as it is.
                owned = {
                    name
                    for name in {FORMAT_FILE}.union(*(m.owns(home) for m in pending))
                    if _is_stateful(name)
                }
                _fail_and_restore(
                    home, backup, sorted(owned), migration.id, exc, graph_server
                )
            logger.info("upgraded Potpie data: %s: %s", migration.id, detail)
            applied.append(detail)
        _prune_backups(home)
        return MigrationReport(current, CURRENT_FORMAT, tuple(applied), backup)


def _fail_and_restore(
    home: Path,
    backup: Path,
    owned: list[str],
    migration_id: str,
    exc: Exception,
    graph_server: bool,
) -> NoReturn:
    try:
        _restore(home, backup, owned, graph_server)
    except Exception as restore_exc:
        raise DataMigrationError(
            f"upgrading the data in {home} failed at {migration_id}: {exc}. "
            f"Putting the backup back also failed: {restore_exc}. The backup is "
            f"intact at {backup}; copy {', '.join(owned)} from it into {home} "
            "by hand before running any Potpie release"
        ) from exc
    raise DataMigrationError(
        f"upgrading the data in {home} failed at {migration_id}: {exc}. It was "
        f"restored from {backup}, unchanged. Reinstall the previous Potpie "
        "release to keep working, and report this"
    ) from exc


def _lite_paths(home: Path) -> tuple[Path, ...]:
    """The graph in use, then the home's default one if an override hides it.

    An override may be temporary, so the default graph is upgraded too: else
    the home would be marked current with that graph still in the old format.
    """
    chosen = _lite_path(home)
    default = home / "context_graph" / "falkordb.db"
    if os.path.abspath(chosen) == os.path.abspath(default):
        return (chosen,)
    return (chosen, default)


def _lite_path(home: Path) -> Path:
    """The FalkorDB Lite file of ``home``: an explicit override, else its default.

    Not the settings' default, which follows CONTEXT_ENGINE_HOME and so may
    name a different home than the one being migrated.
    """
    override = (
        os.getenv("CONTEXT_ENGINE_FALKORDB_LITE_PATH")
        or os.getenv("FALKORDB_LITE_PATH")
        or ""
    ).strip()
    return Path(override) if override else home / "context_graph" / "falkordb.db"


def _refuse_if_graph_server_runs(home: Path) -> None:
    """Another process's graph server would write over a restored backup.

    One nobody is connected to, such as the server a 2.0.0 daemon leaves
    behind when it exits, is stopped instead.
    """
    from potpie_context_engine.adapters.outbound.graph.falkordb_writer import (
        stop_orphaned_embedded_server,
        wait_for_clean_exit,
    )

    if not all(stop_orphaned_embedded_server(str(p)) for p in _lite_paths(home)):
        raise GraphServerRunning(
            "a FalkorDB Lite server another Potpie process started has the graph "
            "open; stop that process (or run 'potpie daemon stop'), then retry"
        )
    for path in _lite_paths(home):
        # After the check above, which a server alive until then passes, and
        # before the backup: one taken while a server's clean exit is still
        # removing its settings file would put that file back on a rollback,
        # where it reads as a crash nothing will clear.
        wait_for_clean_exit(str(path))


def read_format(home: Path) -> int | None:
    """The home's format, or ``None`` when it has no format file."""
    path = home / FORMAT_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise DataMigrationError(f"{path} is unreadable: {exc}") from exc
    value = data.get("format") if isinstance(data, dict) else None
    if type(value) is not int or value < 1:
        raise DataMigrationError(f"{path} has no valid format number")
    return value


@dataclass(slots=True)
class HomeMigrator:
    """Setup's ``migrator.migrate`` step."""

    home: Path = field(default_factory=default_home)

    def migrate(self) -> StepResult:
        step = "migrator.migrate"
        try:
            report = migrate_home(self.home)
        except DaemonHoldsHome as exc:
            return StepResult(step=step, state=SKIPPED, detail=str(exc))
        except DataMigrationError as exc:
            return StepResult(step=step, state=FAILED, detail=str(exc))
        state = DONE if report.applied else SKIPPED
        return StepResult(step=step, state=state, detail=report.summary())


def _has_data(home: Path) -> bool:
    graph = _lite_path(home)
    return any(
        path.exists()
        for path in (
            home / "pots.json",
            home / "context_graph",
            home / "graph.json",
            # A configured graph may sit anywhere, with no pot catalog yet.
            graph,
            graph.parent / "appendonlydir",
        )
    )


def _top_level(home: Path, path: Path) -> tuple[str, ...]:
    """The home entry that holds ``path``, if it is in the home."""
    path = Path(os.path.abspath(path))
    if path == home or not path.is_relative_to(home):
        return ()
    return (path.relative_to(home).parts[0],)


def _written_by(home: Path) -> str:
    try:
        data = json.loads((home / FORMAT_FILE).read_text(encoding="utf-8"))
        return str(data.get("written_by") or "a newer release")
    except (OSError, ValueError, AttributeError):
        return "a newer release"


def _write_format(home: Path, value: int, *, applied: tuple[str, Path] | None) -> None:
    stamp = build_info.build_stamp()
    rev = build_info.short_rev(stamp.get("rev"))
    version = build_info.distribution_version() or "unknown"
    with local_json_transaction(home / FORMAT_FILE, default_factory=dict) as data:
        data["format"] = value
        data["written_by"] = f"potpie {version}" + (f" ({rev})" if rev else "")
        if applied is not None:
            migration_id, backup = applied
            data.setdefault("applied", []).append(
                {
                    "id": migration_id,
                    "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "backup": str(backup),
                }
            )


@contextmanager
def _migration_lock(home: Path) -> Iterator[None]:
    lock = RuntimeOwnershipLock(home / "migration.lock")
    deadline = time.monotonic() + _LOCK_WAIT_S
    while isinstance(lock.acquire(), Failure):
        if time.monotonic() > deadline:
            raise DataMigrationError(
                f"another Potpie process has been upgrading the data in {home} "
                f"for over {int(_LOCK_WAIT_S)} seconds"
            )
        time.sleep(0.1)
    try:
        yield
    finally:
        lock.release()


def _refuse_if_daemon_holds(home: Path) -> None:
    probe = RuntimeOwnershipLock(home / "daemon.runtime.lock")
    if isinstance(probe.acquire(), Failure):
        raise DaemonHoldsHome(
            "a running Potpie daemon has the data open; it is upgraded when "
            "the daemon starts with this release (run 'potpie daemon restart')"
        )
    probe.release()


def _is_stateful(name: str) -> bool:
    return (
        name not in _NOT_BACKED_UP
        and not name.startswith(("daemon.", "."))
        and not name.endswith((".lock", ".sock", ".tmp"))
    )


def _stateful(home: Path) -> list[Path]:
    return sorted(path for path in home.iterdir() if _is_stateful(path.name))


def _backed_up(home: Path, path: Path) -> bool:
    """Does the backup hold ``path`` and every link in the home on the way to it?

    The backup copies links as links, so a link it skips, whether to a file or
    to a directory, would come back from a restore dangling. Walks the path one
    part at a time, as the OS resolves it; links outside the home are left
    alone by a restore, so only where they lead matters.
    """
    pending = list(Path(os.path.abspath(path)).parts)
    current = Path(pending.pop(0))
    hops = 0
    while pending:
        name = pending.pop(0)
        if name == "..":
            current = current.parent
            continue
        step = current / name
        if not step.is_symlink():
            current = step
            continue
        hops += 1
        if hops > 40 or (step.is_relative_to(home) and not _copied(home, step)):
            return False
        target = step.readlink()
        if target.is_absolute():
            current, pending = Path(target.anchor), [*target.parts[1:], *pending]
        else:
            pending = [*target.parts, *pending]
    return _copied(home, current)


def _copied(home: Path, path: Path) -> bool:
    """Does the backup copy this entry? Matches _copy's filters."""
    if path == home or not path.is_relative_to(home):
        return False
    parts = path.relative_to(home).parts
    return _is_stateful(parts[0]) and not any(p.endswith(".sock") for p in parts)


def _size(path: Path) -> int:
    if path.is_symlink():
        return 0  # copied as the link, not its target
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _back_up(home: Path, label: str) -> Path:
    entries = _stateful(home)
    needed = sum(_size(entry) for entry in entries)
    free = shutil.disk_usage(home).free
    if needed * 1.2 + 10_000_000 > free:
        raise DataMigrationError(
            f"backing up {home} before upgrading it needs {needed // 1_000_000 + 1} MB, "
            f"and only {free // 1_000_000} MB is free; free some disk space and retry"
        )
    # Microseconds, so a retry right after a failed attempt gets its own name.
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    backup = home / _BACKUPS / f"{stamp}-{label}"
    partial = backup.with_name(backup.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True, mode=0o700)
    for entry in entries:
        _copy(entry, partial / entry.name)
    partial.rename(backup)
    logger.info("backed up %s (%d bytes) to %s", home, needed, backup)
    return backup


def _copy(entry: Path, target: Path) -> None:
    """Copy one home entry, keeping a symlink a symlink, even at the top level."""
    if entry.is_symlink():
        target.symlink_to(entry.readlink(), target_is_directory=entry.is_dir())
    elif entry.is_dir():
        shutil.copytree(
            entry, target, symlinks=True, ignore=shutil.ignore_patterns("*.sock")
        )
    else:
        shutil.copy2(entry, target)


def _restore(home: Path, backup: Path, owned: list[str], graph_server: bool) -> None:
    """Put the ``owned`` entries back, after stopping graph servers if a step used one.

    Only those: a pot created by another process during the upgrade must
    survive the rollback.
    """
    if graph_server:
        from potpie_context_engine.adapters.outbound.graph.falkordb_writer import (
            shutdown_embedded_servers,
        )

        shutdown_embedded_servers()
        # Every Potpie process that opens the graph queues on the migration
        # lock first, so only something outside it, such as an older release
        # sharing the home, can attach after the check in migrate_home. Its
        # next save would overwrite the restored files, so leave the home and
        # the backup alone.
        _refuse_if_graph_server_runs(home)
    for name in owned:
        entry = home / name
        if entry.is_dir() and not entry.is_symlink():
            shutil.rmtree(entry)
        elif entry.exists() or entry.is_symlink():
            entry.unlink()
        if (backup / name).exists() or (backup / name).is_symlink():
            _copy(backup / name, entry)
    logger.error("restored %s from %s after a failed upgrade", home, backup)


def _prune_backups(home: Path) -> None:
    # Only backups this runner named: a folder the user saved here stays.
    backups = sorted(
        p
        for p in (home / _BACKUPS).iterdir()
        if p.is_dir() and _BACKUP_NAME.fullmatch(p.name)
    )
    for old in backups[:-_KEEP_BACKUPS]:
        shutil.rmtree(old, ignore_errors=True)


__all__ = [
    "CURRENT_FORMAT",
    "DaemonHoldsHome",
    "DataMigrationError",
    "GraphServerRunning",
    "HomeMigrator",
    "MigrationReport",
    "migrate_home",
    "read_format",
]
