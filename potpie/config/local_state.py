"""Cross-thread and cross-process transactions for root local JSON state."""

from __future__ import annotations

import json
import os
import tempfile
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - Windows uses msvcrt below.
    _fcntl = None  # type: ignore[assignment]

try:
    import msvcrt as _msvcrt
except ImportError:  # pragma: no cover - POSIX uses fcntl above.
    _msvcrt = None  # type: ignore[assignment]


class CorruptLocalState(ValueError):
    """A local state file exists but cannot be read as a JSON object.

    Reading it as empty would be worse than failing: the next write would save
    that empty state over it, and every pot or setting it held would be gone.
    """

    def __init__(self, path: Path, problem: str) -> None:
        self.path = path
        backups = path.parent / "backups"
        self.recommended_next_action = (
            f"repair {path}, or move it aside to start with an empty one"
            + (f"; earlier copies are under {backups}" if backups.is_dir() else "")
        )
        super().__init__(
            f"{path} is unreadable ({problem}). Potpie left it untouched "
            "rather than read it as empty and overwrite it"
        )


def read_local_json(
    path: Path, *, default_factory: Callable[[], dict[str, Any]]
) -> dict[str, Any]:
    """Read one JSON-object state file; a missing or blank file is the default.

    Raises :class:`CorruptLocalState` for anything else that is not an object.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return default_factory()
    except (OSError, UnicodeDecodeError) as exc:
        raise CorruptLocalState(path, str(exc)) from exc
    if not text.strip():
        return default_factory()
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise CorruptLocalState(path, f"not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise CorruptLocalState(path, "not a JSON object")
    return data


_LOCKS_GUARD = threading.Lock()
_PATH_LOCKS: dict[Path, threading.RLock] = {}


@contextmanager
def local_json_transaction(
    path: Path,
    *,
    default_factory: Callable[[], dict[str, Any]],
) -> Iterator[dict[str, Any]]:
    """Lock, freshly load, mutate, and atomically replace one JSON document."""

    resolved = path.resolve(strict=False)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    lock_path = resolved.with_suffix(resolved.suffix + ".lock")
    with _thread_lock(lock_path):
        with lock_path.open("a+b") as lock_file:
            _acquire_process_lock(lock_file)
            try:
                state = read_local_json(resolved, default_factory=default_factory)
                yield state
                _atomic_write_json(resolved, state)
            finally:
                _release_process_lock(lock_file)


def _thread_lock(path: Path) -> threading.RLock:
    with _LOCKS_GUARD:
        return _PATH_LOCKS.setdefault(path, threading.RLock())


def _atomic_write_json(path: Path, state: dict[str, Any]) -> None:
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            json.dump(state, temporary, indent=2)
            temporary.write("\n")
            temporary.flush()
            os.fsync(temporary.fileno())
            temporary_path = Path(temporary.name)
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _acquire_process_lock(lock_file: Any) -> None:
    if _fcntl is not None:
        _fcntl.flock(lock_file.fileno(), _fcntl.LOCK_EX)
        return
    if _msvcrt is not None:
        # Windows permits locking beyond EOF. Reading or initializing this byte
        # first would fail while another process holds its mandatory range lock.
        lock_file.seek(0)
        _msvcrt.locking(lock_file.fileno(), _msvcrt.LK_LOCK, 1)


def _release_process_lock(lock_file: Any) -> None:
    if _fcntl is not None:
        _fcntl.flock(lock_file.fileno(), _fcntl.LOCK_UN)
        return
    if _msvcrt is not None:
        lock_file.seek(0)
        _msvcrt.locking(lock_file.fileno(), _msvcrt.LK_UNLCK, 1)


__all__ = ["CorruptLocalState", "local_json_transaction", "read_local_json"]
