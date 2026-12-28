"""Client-side files for portable graph snapshots.

A version-2 snapshot crosses the typed engine boundary as JSON-compatible data
only. Paths belong to the CLI process, so the daemon never opens (or needs to be
able to reach) a path on the caller's behalf. This module reads and writes the
snapshot folder or JSON file and validates it before any engine call.
"""

from __future__ import annotations

import glob
import json
import os
import re
import secrets
import shutil
import tempfile
from collections.abc import Mapping
from pathlib import Path
from pathlib import PurePosixPath
from typing import Any

from potpie_context_engine.core.graph_snapshot import normalize_snapshot_payload
from potpie_context_engine.core.resource_snapshot import normalize_resource_snapshot


class SnapshotIOError(ValueError):
    """A snapshot path or payload is incomplete, invalid, or unsafe to use."""


_README = """# Potpie graph snapshot

This folder is a portable, human-readable Potpie graph snapshot.

- `manifest.json` describes the format and names the data files.
- `entities.json` contains entity keys, labels, and properties.
- `claims.json` contains canonical graph claims.
- `resources/` contains document text when resources were included.

Import it with `potpie graph import <this-folder> --pot <destination>`.
Edit JSON carefully: import validates the complete folder before changing the pot.
"""


def local_path(raw: str) -> Path:
    """Resolve a user-provided path in the client process."""

    # ``absolute`` normalizes the client-relative location without following a
    # symlink supplied as the snapshot root; import can then reject it.
    return Path(os.path.abspath(Path(raw).expanduser()))


def read_snapshot(raw_path: str) -> tuple[dict[str, Any], Path]:
    """Read and validate a folder or single-file snapshot."""

    path = local_path(raw_path)
    backups = recover_interrupted_replace(path)
    payload = _read_valid_snapshot(path)
    _remove_stale_backups(backups)
    return payload, path


def _read_valid_snapshot(path: Path) -> dict[str, Any]:
    if path.is_dir():
        if path.is_symlink():
            raise SnapshotIOError(f"snapshot folder must not be a symlink: {path}")
        payload = _read_folder(path)
    elif path.is_file():
        payload = _read_json_object(path, label="snapshot")
    else:
        raise SnapshotIOError(f"snapshot path does not exist: {path}")
    validate_payload(payload)
    return payload


def write_snapshot(
    raw_path: str,
    payload: Mapping[str, Any],
    *,
    overwrite: bool = False,
) -> Path:
    """Atomically write a JSON file or a readable snapshot folder."""

    clean = dict(payload)
    validate_payload(clean)
    path = check_export_destination(raw_path, overwrite=overwrite)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".json":
        _write_json_file_atomic(path, clean, overwrite=overwrite)
    else:
        _write_folder_atomic(path, clean, overwrite=overwrite)
    return path


def check_export_destination(raw_path: str, *, overwrite: bool) -> Path:
    """Recover a missing export and refuse unsafe replacements.

    ``--overwrite`` replaces the destination wholesale, so a folder destination
    must be empty or hold only a version-2 snapshot. ``export . --overwrite``
    or ``export ~/backups --overwrite`` would otherwise delete unrelated files.
    """

    path = local_path(raw_path)
    backups = recover_interrupted_replace(path)
    if not (path.exists() or path.is_symlink()):
        return path
    if not overwrite:
        raise SnapshotIOError(
            f"export destination already exists: {path}; pass --overwrite to replace it"
        )
    is_folder = path.is_dir() and not path.is_symlink()
    if path.suffix.lower() == ".json" and not is_folder:
        if backups and path.is_dir():
            _require_valid_recovery_destination(path)
        return path
    refusal = _folder_replace_refusal(path) if is_folder else "it is not a folder"
    if backups and is_folder:
        _require_valid_recovery_destination(path)
    if refusal:
        raise SnapshotIOError(
            f"refusing to replace export destination {path}: {refusal}; "
            "choose a new or empty folder, or a file ending in .json"
        )
    return path


def _require_valid_recovery_destination(path: Path) -> None:
    try:
        _read_valid_snapshot(path)
    except SnapshotIOError as exc:
        raise SnapshotIOError(
            f"refusing to replace export destination {path}: "
            "move it aside first so Potpie can recover its interrupted export backup"
        ) from exc


def _folder_replace_refusal(path: Path) -> str | None:
    """Why ``--overwrite`` must not replace ``path``, or ``None`` if it may."""

    real = path.resolve()
    cwd = Path.cwd().resolve()
    if real == cwd or real in cwd.parents:
        return "it is the current directory or contains it"
    if real == Path.home().resolve() or real == Path(real.anchor):
        return "it is the home directory or the filesystem root"
    names = {entry.name for entry in path.iterdir()}
    if not names:
        return None
    manifest_path = path / "manifest.json"
    if manifest_path.is_symlink() or not manifest_path.is_file():
        return "it is not empty and holds no Potpie snapshot manifest.json"
    try:
        manifest = _read_json_object(manifest_path, label="snapshot manifest")
    except SnapshotIOError:
        return "its manifest.json is not a Potpie snapshot manifest"
    if str(manifest.get("format_version", "")) != "2":
        return "its manifest.json is not a version-2 Potpie snapshot manifest"
    try:
        data_names = {
            _manifest_filename(manifest, "entities", "entities.json"),
            _manifest_filename(manifest, "claims", "claims.json"),
        }
        if data_names & {"manifest.json", "README.md", "resources"}:
            raise SnapshotIOError("entities or claims reuses a reserved name")
        snapshot_names = {"manifest.json", "README.md", "resources", *data_names}
        resources = manifest.get("resources", {"files": []})
        listed = resources.get("files") if isinstance(resources, Mapping) else None
        if not isinstance(listed, list):
            raise SnapshotIOError("snapshot manifest field 'resources' is malformed")
        declared = {_safe_resource_name(name) for name in listed}
    except SnapshotIOError as exc:
        return f"its manifest.json is not a valid Potpie snapshot manifest ({exc})"
    foreign = sorted(names - snapshot_names)
    for name in sorted(names & snapshot_names - {"resources"}):
        # A folder named like a snapshot file would be deleted with its contents.
        if (path / name).is_symlink() or not (path / name).is_file():
            foreign.append(name)
    resources_dir = path / "resources"
    if resources_dir.is_symlink() or (
        resources_dir.exists() and not resources_dir.is_dir()
    ):
        foreign.append("resources")
    elif resources_dir.is_dir():
        # os.walk does not descend into symlinked folders; they are listed
        # in ``dirs`` and refused here along with any undeclared file.
        for root, dirs, files in os.walk(resources_dir):
            for name in dirs:
                entry = Path(root) / name
                if entry.is_symlink():
                    relative = entry.relative_to(resources_dir).as_posix()
                    foreign.append(f"resources/{relative}")
            for name in files:
                entry = Path(root) / name
                relative = entry.relative_to(resources_dir).as_posix()
                if (
                    entry.is_symlink()
                    or not entry.is_file()
                    or relative not in declared
                ):
                    foreign.append(f"resources/{relative}")
    if foreign:
        return (
            f"it holds files that are not part of a snapshot: {', '.join(foreign[:5])}"
        )
    try:
        # A manifest next to unrelated files is not enough: the graph files
        # and every declared resource must be there and readable.
        _read_folder(path)
    except SnapshotIOError as exc:
        return f"it is not a complete Potpie snapshot ({exc})"
    return None


def validate_payload(payload: Any) -> None:
    """Apply the shared graph/resource snapshot validation contracts."""

    if not isinstance(payload, Mapping):
        raise SnapshotIOError("snapshot JSON must be an object")
    graph = {key: value for key, value in payload.items() if key != "resources"}
    try:
        normalize_snapshot_payload(graph, target_pot_id=str(graph.get("pot_id") or ""))
        if "resources" in payload:
            normalize_resource_snapshot(payload["resources"])
    except (TypeError, ValueError) as exc:
        raise SnapshotIOError(str(exc)) from exc


def _read_folder(path: Path) -> dict[str, Any]:
    manifest_path = path / "manifest.json"
    _reject_symlink_path(manifest_path, root=path)
    if not manifest_path.is_file():
        raise SnapshotIOError(f"snapshot folder is missing {manifest_path.name}")
    manifest = _read_json_object(manifest_path, label="snapshot manifest")
    version = str(manifest.get("format_version", ""))
    if version != "2":
        raise SnapshotIOError(
            f"unsupported folder snapshot format_version {version!r}; expected '2'"
        )
    entities_name = _manifest_filename(manifest, "entities", "entities.json")
    claims_name = _manifest_filename(manifest, "claims", "claims.json")
    entities_path = path / entities_name
    claims_path = path / claims_name
    _reject_symlink_path(entities_path, root=path)
    _reject_symlink_path(claims_path, root=path)
    entities = _read_json_array(entities_path, label="snapshot entities")
    claims = _read_json_array(claims_path, label="snapshot claims")
    payload = {
        "format_version": "2",
        "pot_id": manifest.get("pot_id"),
        "entities": entities,
        "claims": claims,
    }
    if "resources" in manifest:
        resources = manifest["resources"]
        if not isinstance(resources, Mapping):
            raise SnapshotIOError(
                "snapshot manifest field 'resources' must be an object"
            )
        resource_version = str(resources.get("format_version", ""))
        if resource_version != "1":
            raise SnapshotIOError(
                "unsupported resource snapshot format_version "
                f"{resource_version!r}; expected '1'"
            )
        names = resources.get("files")
        if not isinstance(names, list):
            raise SnapshotIOError(
                "snapshot manifest resources field 'files' must be an array"
            )
        normalized_names = [_safe_resource_name(name) for name in names]
        if len(normalized_names) != len(set(normalized_names)):
            raise SnapshotIOError(
                "snapshot manifest lists a resource file more than once"
            )
        files: dict[str, str] = {}
        for name in normalized_names:
            resource_path = path / "resources" / Path(*PurePosixPath(name).parts)
            _reject_symlink_path(resource_path, root=path)
            if not resource_path.is_file():
                raise SnapshotIOError(f"snapshot resource file is missing: {name}")
            try:
                with resource_path.open(
                    "r", encoding="utf-8", newline=""
                ) as resource_file:
                    files[name] = resource_file.read()
            except (OSError, UnicodeDecodeError) as exc:
                raise SnapshotIOError(
                    f"snapshot resource file is not readable UTF-8: {name}"
                ) from exc
        payload["resources"] = {"format_version": "1", "files": files}
    return payload


def _manifest_filename(manifest: Mapping[str, Any], key: str, default: str) -> str:
    value = manifest.get(key, default)
    if not isinstance(value, str) or Path(value).name != value:
        raise SnapshotIOError(f"snapshot manifest field {key!r} must be a file name")
    return value


def _read_json_object(path: Path, *, label: str) -> dict[str, Any]:
    value = _read_json(path, label=label)
    if not isinstance(value, dict):
        raise SnapshotIOError(f"{label} must contain a JSON object: {path}")
    return value


def _read_json_array(path: Path, *, label: str) -> list[Any]:
    value = _read_json(path, label=label)
    if not isinstance(value, list):
        raise SnapshotIOError(f"{label} must contain a JSON array: {path}")
    return value


def _read_json(path: Path, *, label: str) -> Any:
    if not path.is_file():
        raise SnapshotIOError(f"{label} file is missing: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except UnicodeDecodeError as exc:
        raise SnapshotIOError(f"{label} is not valid UTF-8: {path}") from exc
    except json.JSONDecodeError as exc:
        raise SnapshotIOError(
            f"{label} contains invalid JSON at line {exc.lineno}, column {exc.colno}: {path}"
        ) from exc
    except OSError as exc:
        raise SnapshotIOError(f"could not read {label} {path}: {exc}") from exc


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_json_file_atomic(
    path: Path, payload: Mapping[str, Any], *, overwrite: bool
) -> None:
    fd, raw_stage = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(fd)
    stage = Path(raw_stage)
    try:
        _write_json(stage, payload)
        _replace_staged(stage, path, overwrite=overwrite)
    finally:
        stage.unlink(missing_ok=True)


def _write_folder_atomic(
    path: Path, payload: Mapping[str, Any], *, overwrite: bool
) -> None:
    stage = Path(tempfile.mkdtemp(prefix=f".{path.name}.", dir=path.parent))
    try:
        entities = list(payload.get("entities", []))
        claims = list(payload["claims"])
        manifest: dict[str, Any] = {
            "format_version": "2",
            "pot_id": payload.get("pot_id"),
            "entities": "entities.json",
            "claims": "claims.json",
            "entity_count": len(entities),
            "claim_count": len(claims),
        }
        resources = payload.get("resources")
        if resources is not None:
            normalize_resource_snapshot(resources)
            resource_files = dict(resources["files"])
            manifest["resources"] = {
                "format_version": "1",
                "files": sorted(resource_files),
            }
            for name, contents in resource_files.items():
                target = stage / "resources" / Path(*PurePosixPath(name).parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("w", encoding="utf-8", newline="") as resource_file:
                    resource_file.write(contents)
        _write_json(stage / "manifest.json", manifest)
        _write_json(stage / "entities.json", entities)
        _write_json(stage / "claims.json", claims)
        (stage / "README.md").write_text(_README, encoding="utf-8")
        _replace_staged(stage, path, overwrite=overwrite)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def _replace_staged(stage: Path, destination: Path, *, overwrite: bool) -> None:
    backups = recover_interrupted_replace(destination)
    exists = destination.exists()
    if exists and not overwrite:
        raise SnapshotIOError(
            f"export destination already exists: {destination}; pass --overwrite to replace it"
        )
    if not exists or (stage.is_file() and not destination.is_dir()):
        # One rename replaces a file atomically, so there is no gap to recover.
        os.replace(stage, destination)
        _remove_stale_backups(backups)
        return
    if backups:
        _require_valid_recovery_destination(destination)
        # Don't let recovery pick a stale backup during the rename gap.
        _remove_stale_backups(backups, required=True)
    backup = destination.with_name(
        f"{_backup_prefix(destination)}{secrets.token_hex(6)}"
    )
    os.replace(destination, backup)
    try:
        if backup.is_dir() and not backup.is_symlink():
            # Files may have appeared since the destination was checked, so
            # check the folder actually moved aside before it is deleted.
            refusal = _folder_replace_refusal(backup)
            if refusal:
                raise SnapshotIOError(
                    f"refusing to replace export destination {destination}: {refusal}"
                )
        os.replace(stage, destination)
    except BaseException:
        # A concurrent import may already have put the backup back.
        if backup.exists() or backup.is_symlink():
            os.replace(backup, destination)
        raise
    if backup.is_dir() and not backup.is_symlink():
        shutil.rmtree(backup)
    else:
        backup.unlink(missing_ok=True)


def _backup_prefix(destination: Path) -> str:
    return f".{destination.name}.backup-"


def recover_interrupted_replace(destination: Path) -> list[Path]:
    """Restore a missing export and return the remaining backup paths.

    A folder is replaced in two renames: the old export moves to a hidden
    backup, then the new one moves into place. A process killed between them
    leaves no export and only the backup. Put the newest backup back when the
    export is missing. Other backups can be removed once the destination
    is known to hold a valid snapshot.

    Import runs this too, so an import of a path while an overwrite of the
    same path is between its two renames restores the old export, and that
    overwrite fails with the old export kept.
    """

    # Only a name this module generates: the prefix and 12 hex digits.
    name = re.compile(rf"{re.escape(_backup_prefix(destination))}[0-9a-f]{{12}}")
    found: list[tuple[float, Path]] = []
    for candidate in destination.parent.glob(
        f"{glob.escape(_backup_prefix(destination))}*"
    ):
        if not name.fullmatch(candidate.name):
            continue
        try:
            found.append((candidate.lstat().st_mtime, candidate))
        except FileNotFoundError:
            continue  # Another run consumed it while we listed.
    backups = [path for _, path in sorted(found)]
    # Restore the newest backup still present; one another run consumed
    # first leaves the next newest to try.
    while backups and not (destination.exists() or destination.is_symlink()):
        try:
            os.replace(backups.pop(), destination)
        except OSError as exc:
            # An overwrite that installed its export meanwhile wins; a backup
            # another run consumed leaves the next one to try.
            if destination.exists() or destination.is_symlink():
                break
            if not isinstance(exc, FileNotFoundError):
                raise
    return backups


def _remove_stale_backups(backups: list[Path], *, required: bool = False) -> None:
    for backup in backups:
        try:
            if backup.is_dir() and not backup.is_symlink():
                shutil.rmtree(backup)
            else:
                backup.unlink(missing_ok=True)
        except OSError as exc:
            if not required:
                continue
            if isinstance(exc, FileNotFoundError):
                # rmtree can report a missing child even if the root remains.
                try:
                    backup.lstat()
                except FileNotFoundError:
                    continue
            raise SnapshotIOError(
                f"could not remove stale backup {backup}: {exc}"
            ) from exc


def _safe_resource_name(raw_name: Any) -> str:
    if not isinstance(raw_name, str) or not raw_name:
        raise SnapshotIOError("resource snapshot file names must be non-empty strings")
    if "\\" in raw_name or "//" in raw_name or raw_name.endswith("/"):
        raise SnapshotIOError(f"unsafe resource snapshot path: {raw_name!r}")
    path = PurePosixPath(raw_name)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise SnapshotIOError(f"unsafe resource snapshot path: {raw_name!r}")
    return path.as_posix()


def _reject_symlink_path(path: Path, *, root: Path) -> None:
    current = root
    for part in path.relative_to(root).parts:
        current = current / part
        if current.is_symlink():
            raise SnapshotIOError(f"snapshot folder contains a symlink: {current}")


__all__ = [
    "SnapshotIOError",
    "check_export_destination",
    "local_path",
    "recover_interrupted_replace",
    "read_snapshot",
    "validate_payload",
    "write_snapshot",
]
