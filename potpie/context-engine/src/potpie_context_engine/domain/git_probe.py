"""One way to ask ``git`` a short question without risking a hang.

``subprocess.run(capture_output=True, timeout=...)`` can wedge on Windows.
``capture_output`` gives git pipes that ``communicate()`` must drain, and after
a timeout kills git, CPython on Windows calls ``communicate()`` again without a
timeout. A grandchild git started (a credential helper, an askpass, a hook)
keeps the inherited pipe write handle open, so that second call never returns.
Writing stdout to a temporary file leaves no pipe to wait on, so the timeout
holds. ``stdin=DEVNULL`` stops git from waiting on a terminal that is not
there, and ``CREATE_NO_WINDOW`` stops a console window from flashing under a
host that has none.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Final

from potpie_context_engine.core.repository_identity import normalize_repo_ref

#: ``subprocess.CREATE_NO_WINDOW`` by value; the name exists only on Windows.
_WINDOWS_CREATE_NO_WINDOW: Final[int] = 0x08000000

_GIT_REPOSITORY_ENV: Final = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_IMPLICIT_WORK_TREE",
    "GIT_COMMON_DIR",
    "GIT_INDEX_FILE",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_GRAFT_FILE",
    "GIT_SHALLOW_FILE",
)


def run_git_probe(
    args: Sequence[str],
    *,
    cwd: Path | str | None = None,
    timeout: float = 2.0,
) -> str | None:
    """Return ``git <args>``'s stripped stdout, or ``None``.

    ``None`` covers every way of not getting an answer: git is not installed,
    it exits non-zero, ``cwd`` does not exist, or it does not finish within
    ``timeout`` seconds. Never raises.
    """

    output = run_git_probe_bytes(args, cwd=cwd, timeout=timeout)
    return (
        output.decode("utf-8", errors="replace").strip() if output is not None else None
    )


def run_git_probe_bytes(
    args: Sequence[str],
    *,
    cwd: Path | str | None = None,
    timeout: float = 2.0,
    max_bytes: int | None = None,
) -> bytes | None:
    """Read Git stdout without altering blob bytes or waiting on a pipe."""
    argv = ["git"]
    env = None
    if cwd is not None:
        argv += ["-C", str(cwd)]
        env = os.environ.copy()
        for name in _GIT_REPOSITORY_ENV:
            env.pop(name, None)
    argv += list(args)
    try:
        with tempfile.TemporaryFile() as out:
            completed = subprocess.run(  # noqa: S603 - fixed argv, no shell
                argv,
                check=False,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=subprocess.DEVNULL,
                timeout=timeout,
                env=env,
                **_no_window_kwargs(),
            )
            if completed.returncode != 0:
                return None
            out.seek(0)
            data = out.read() if max_bytes is None else out.read(max_bytes + 1)
            return data if max_bytes is None or len(data) <= max_bytes else None
    except Exception:  # noqa: BLE001 - absent git, timeout, missing cwd: no answer
        return None


def current_git_remote(cwd: Path | str, *, timeout: float = 2.0) -> str | None:
    """The origin remote of the repository at cwd, normalized to the
    host/owner/repo key the pot store uses, or None."""
    raw = run_git_probe(["remote", "get-url", "origin"], cwd=cwd, timeout=timeout)
    if not raw:
        return None
    return normalize_repo_ref(raw)


def current_remote_repository(cwd: Path | str, *, timeout: float = 2.0) -> str | None:
    """The origin remote as a ``host/owner/repo`` name, or None when there is
    no origin or it is a path on this machine. A path origin is no repository
    name: normalizing it would fold paths that differ only by case."""
    raw = run_git_probe(["remote", "get-url", "origin"], cwd=cwd, timeout=timeout)
    if not raw or is_local_path_remote(raw.strip()):
        return None
    return normalize_repo_ref(raw)


def is_local_path_remote(remote: str) -> bool:
    """Whether git reads ``remote`` as a path on this machine: anything that
    is neither a URL (``scheme://``) nor scp-like ``[user@]host:path``."""
    if "://" in remote:
        return remote.lower().startswith("file://")
    host, colon, _ = remote.partition(":")
    # ``C:\\repo`` is a drive, not a one-letter host; a host never has a slash.
    return not colon or len(host) == 1 or "/" in host or "\\" in host


def _no_window_kwargs() -> dict[str, int]:
    if _windows():
        return {"creationflags": _WINDOWS_CREATE_NO_WINDOW}
    return {}


def _windows() -> bool:
    """Read at call time so tests can take the Windows branch on any host."""

    return os.name == "nt"


__all__ = [
    "current_git_remote",
    "current_remote_repository",
    "is_local_path_remote",
    "run_git_probe",
    "run_git_probe_bytes",
]
