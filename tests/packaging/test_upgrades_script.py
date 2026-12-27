"""Keep the running-daemon upgrade script aligned with daemon replacement rules."""

# ruff: noqa: S101 - pytest assertions are the test oracle.

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from scripts import test_upgrades

pytestmark = pytest.mark.source_contract


def _completed(
    returncode: int = 0, stdout: str = "", stderr: str = ""
) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(["potpie"], returncode, stdout, stderr)


def _case(
    tmp_path: Path,
    *,
    label: str = "2.1.0-embedded",
    old_version: tuple[int, ...] = (2, 1, 0),
    new_version: tuple[int, ...] = (2, 1, 0),
    old_pid: int = 1111,
) -> test_upgrades.Upgrade:
    case = test_upgrades.Upgrade.__new__(test_upgrades.Upgrade)
    case.label = label
    case.old_daemon_running = True
    case.old_version = old_version
    case.new_version = new_version
    case.home = tmp_path / ".potpie"
    case.home.mkdir(parents=True)
    (case.home / "daemon.pid").write_text(f"{old_pid}\n", encoding="utf-8")
    case.repo = tmp_path / "repo"
    case.env = {}
    case.backend = "embedded"
    case.failures = []
    return case


def test_compatible_daemon_is_kept_then_replaced_by_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = _case(tmp_path, old_version=(2, 1, 0), new_version=(2, 1, 0), old_pid=1111)
    alive = {1111}
    calls: list[tuple[str, tuple[str, ...]]] = []

    def fake_run(
        self: test_upgrades.Upgrade,
        potpie: Path,
        step: str,
        *args: str,
        stdin: str | None = None,
    ) -> subprocess.CompletedProcess[str]:
        calls.append((step, args))
        if args[:2] == ("--json", "search"):
            return _completed(0, '{"results": []}\n')
        if args == ("daemon", "restart"):
            alive.discard(1111)
            alive.add(2222)
            (self.home / "daemon.pid").write_text("2222\n", encoding="utf-8")
            return _completed(0, "restarted\n")
        if args == ("--json", "daemon", "status"):
            pid = 2222 if 2222 in alive else 1111
            return _completed(
                0,
                json.dumps(
                    {
                        "result": {
                            "up": True,
                            "ready": True,
                            "compatible": True,
                            "pid": pid,
                        }
                    }
                ),
            )
        raise AssertionError(f"unexpected args: {args}")

    monkeypatch.setattr(test_upgrades.Upgrade, "run", fake_run)
    monkeypatch.setattr(test_upgrades, "_alive", lambda pid: pid in alive)

    test_upgrades.replace_running_daemon(Path("old"), Path("new"), case)

    assert case.failures == []
    assert [step for step, _ in calls] == [
        "new: daemon status before search",
        "new: first command",
        "new: daemon status",
        "new: daemon restart",
        "new: daemon status",
    ]


def test_compatible_daemon_replaced_before_restart_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = _case(tmp_path, old_version=(2, 1, 0), new_version=(2, 1, 0), old_pid=1111)
    alive = {1111}
    calls: list[str] = []

    def fake_run(
        self: test_upgrades.Upgrade,
        potpie: Path,
        step: str,
        *args: str,
        stdin: str | None = None,
    ) -> subprocess.CompletedProcess[str]:
        calls.append(step)
        if args[:2] == ("--json", "search"):
            alive.discard(1111)
            alive.add(2222)
            (self.home / "daemon.pid").write_text("2222\n", encoding="utf-8")
            return _completed(0, '{"results": []}\n')
        if args == ("--json", "daemon", "status"):
            pid = 2222 if 2222 in alive else 1111
            return _completed(
                0,
                json.dumps(
                    {
                        "result": {
                            "up": True,
                            "ready": True,
                            "compatible": True,
                            "pid": pid,
                        }
                    }
                ),
            )
        raise AssertionError(f"unexpected args: {args}")

    monkeypatch.setattr(test_upgrades.Upgrade, "run", fake_run)
    monkeypatch.setattr(test_upgrades, "_alive", lambda pid: pid in alive)

    test_upgrades.replace_running_daemon(Path("old"), Path("new"), case)

    assert any("new: compatible daemon kept" in f for f in case.failures)
    assert "new: daemon restart" not in calls


def test_incompatible_same_version_daemon_asks_for_restart_then_restarts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = _case(tmp_path, old_version=(2, 1, 0), new_version=(2, 1, 0), old_pid=1111)
    alive = {1111}
    calls: list[str] = []

    def fake_run(
        self: test_upgrades.Upgrade,
        potpie: Path,
        step: str,
        *args: str,
        stdin: str | None = None,
    ) -> subprocess.CompletedProcess[str]:
        calls.append(step)
        if args[:2] == ("--json", "search"):
            return _completed(
                2,
                stdout=json.dumps(
                    {
                        "code": "operation_catalog_mismatch",
                        "message": "The running Potpie daemon was started by a different Potpie version.",
                        "detail": {"pid": 1111},
                        "recommended_next_action": (
                            "run 'potpie daemon restart'; if the old daemon cannot be "
                            "stopped, end process 1111 yourself and run 'potpie daemon start'"
                        ),
                    }
                ),
            )
        if args == ("daemon", "restart"):
            alive.discard(1111)
            alive.add(2222)
            (self.home / "daemon.pid").write_text("2222\n", encoding="utf-8")
            return _completed(0, "restarted\n")
        if args == ("--json", "daemon", "status"):
            if 2222 in alive:
                return _completed(
                    0,
                    json.dumps(
                        {
                            "result": {
                                "up": True,
                                "ready": True,
                                "compatible": True,
                                "pid": 2222,
                            }
                        }
                    ),
                )
            return _completed(
                2,
                json.dumps(
                    {
                        "up": True,
                        "ready": False,
                        "compatible": False,
                        "pid": 1111,
                        "code": "daemon_incompatible",
                    }
                ),
            )
        raise AssertionError(f"unexpected args: {args}")

    monkeypatch.setattr(test_upgrades.Upgrade, "run", fake_run)
    monkeypatch.setattr(test_upgrades, "_alive", lambda pid: pid in alive)

    test_upgrades.replace_running_daemon(Path("old"), Path("new"), case)

    assert case.failures == []
    assert calls == [
        "new: daemon status before search",
        "new: first command",
        "new: daemon restart",
        "new: daemon status",
    ]


def test_unrelated_search_failure_on_same_version_daemon_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = _case(tmp_path, old_version=(2, 1, 0), new_version=(2, 1, 0), old_pid=1111)
    alive = {1111}
    calls: list[str] = []

    def fake_run(
        self: test_upgrades.Upgrade,
        potpie: Path,
        step: str,
        *args: str,
        stdin: str | None = None,
    ) -> subprocess.CompletedProcess[str]:
        calls.append(step)
        if args[:2] == ("--json", "search"):
            return _completed(
                2,
                stdout=json.dumps(
                    {
                        "code": "daemon_not_answering",
                        "message": "The Potpie daemon (process 1111) is running but not answering.",
                        "detail": {"pid": 1111},
                        "recommended_next_action": (
                            "run 'potpie daemon restart'; if the daemon cannot be "
                            "stopped, end process 1111 yourself and run 'potpie daemon start'"
                        ),
                    }
                ),
            )
        if args == ("--json", "daemon", "status"):
            return _completed(
                2,
                json.dumps(
                    {
                        "up": True,
                        "ready": False,
                        "compatible": False,
                        "pid": 1111,
                        "code": "daemon_incompatible",
                    }
                ),
            )
        raise AssertionError(f"unexpected args: {args}")

    monkeypatch.setattr(test_upgrades.Upgrade, "run", fake_run)
    monkeypatch.setattr(test_upgrades, "_alive", lambda pid: pid in alive)

    test_upgrades.replace_running_daemon(Path("old"), Path("new"), case)

    assert any("new: asks to restart same-version daemon" in f for f in case.failures)
    assert "new: daemon restart" not in calls


def test_incompatible_older_daemon_must_auto_replace_without_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = _case(
        tmp_path,
        label="2.0.2-embedded",
        old_version=(2, 0, 2),
        new_version=(2, 1, 0),
        old_pid=1111,
    )
    alive = {1111}
    calls: list[str] = []

    def fake_run(
        self: test_upgrades.Upgrade,
        potpie: Path,
        step: str,
        *args: str,
        stdin: str | None = None,
    ) -> subprocess.CompletedProcess[str]:
        calls.append(step)
        if args[:2] == ("--json", "search"):
            return _completed(
                2,
                stdout=json.dumps(
                    {
                        "code": "operation_catalog_mismatch",
                        "detail": {"pid": 1111},
                        "recommended_next_action": (
                            "run 'potpie daemon restart'; process 1111"
                        ),
                    }
                ),
            )
        if args == ("--json", "daemon", "status"):
            return _completed(
                2,
                json.dumps(
                    {
                        "result": {
                            "up": True,
                            "ready": False,
                            "compatible": False,
                            "pid": 1111,
                        }
                    }
                ),
            )
        raise AssertionError(f"unexpected args: {args}")

    monkeypatch.setattr(test_upgrades.Upgrade, "run", fake_run)
    monkeypatch.setattr(test_upgrades, "_alive", lambda pid: pid in alive)

    test_upgrades.replace_running_daemon(Path("old"), Path("new"), case)

    assert any("new: first command exited 2" in f for f in case.failures)
    assert any("new: old daemon replaced" in f for f in case.failures)
    assert "new: daemon restart" not in calls


def test_incompatible_unreplaced_daemon_after_zero_exit_still_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = _case(
        tmp_path,
        label="2.1.0-embedded",
        old_version=(2, 1, 0),
        new_version=(2, 1, 0),
        old_pid=1111,
    )
    alive = {1111}

    def fake_run(
        self: test_upgrades.Upgrade,
        potpie: Path,
        step: str,
        *args: str,
        stdin: str | None = None,
    ) -> subprocess.CompletedProcess[str]:
        if args[:2] == ("--json", "search"):
            return _completed(0, '{"results": []}\n')
        if args == ("--json", "daemon", "status"):
            return _completed(
                0,
                json.dumps(
                    {
                        "result": {
                            "up": True,
                            "ready": True,
                            "compatible": False,
                            "pid": 1111,
                        }
                    }
                ),
            )
        raise AssertionError(f"unexpected args: {args}")

    monkeypatch.setattr(test_upgrades.Upgrade, "run", fake_run)
    monkeypatch.setattr(test_upgrades, "_alive", lambda pid: pid in alive)

    test_upgrades.replace_running_daemon(Path("old"), Path("new"), case)

    assert any("new: old daemon replaced" in f for f in case.failures)
