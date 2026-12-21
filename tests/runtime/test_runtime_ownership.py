from __future__ import annotations

# ruff: noqa: S101 - pytest unit tests use assertions intentionally.

import os
import stat
from pathlib import Path

import pytest

from potpie.runtime import RuntimeOwnershipLock
from potpie_context_engine import Failure, Success


def test_ownership_lock_is_exclusive_owner_only_and_reacquirable(
    tmp_path: Path,
) -> None:
    path = tmp_path / "runtime.lock"
    first = RuntimeOwnershipLock(path)
    second = RuntimeOwnershipLock(path)

    assert isinstance(first.acquire(), Success)
    conflict = second.acquire()

    assert isinstance(conflict, Failure)
    assert conflict.error.code == "daemon_ownership_conflict"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600

    first.release()
    assert isinstance(second.acquire(), Success)
    second.release()


def test_ownership_closes_the_lock_file_when_it_cannot_restrict_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "runtime.lock"
    opened: list[int] = []
    real_open, real_chmod = os.open, os.chmod

    def recording_open(target, *args, **kwargs):
        descriptor = real_open(target, *args, **kwargs)
        if Path(target) == path:
            opened.append(descriptor)
        return descriptor

    def failing_chmod(target, *args, **kwargs):
        if Path(target) == path:
            raise PermissionError("not the owner")
        return real_chmod(target, *args, **kwargs)

    monkeypatch.setattr(os, "open", recording_open)
    monkeypatch.setattr(os, "chmod", failing_chmod)
    ownership = RuntimeOwnershipLock(path)

    with pytest.raises(PermissionError):
        ownership.acquire()

    assert len(opened) == 1
    with pytest.raises(OSError):
        os.fstat(opened[0])
    assert ownership.is_held is False


def test_ownership_release_is_idempotent(tmp_path: Path) -> None:
    ownership = RuntimeOwnershipLock(tmp_path / "runtime.lock")
    assert isinstance(ownership.acquire(), Success)

    ownership.release()
    ownership.release()

    assert ownership.is_held is False
