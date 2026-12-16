"""Commands start the daemon themselves when none is serving.

Real processes throughout: a daemon killed without cleanup stands in for a
reboot (its records stay behind), and several CLI processes started at once
stand in for an agent running commands in parallel.
"""

# ruff: noqa: S101, S603 - pytest integration tests run the CLI as a subprocess.

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from potpie.daemon.discovery import read_daemon_pid
from potpie.daemon.lifecycle import Daemon

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(sys.platform == "win32", reason="SIGKILL simulates a crash"),
]

_CLI = ("-c", "from potpie.cli.main import main; main()")


@pytest.fixture
def runtime_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    home = tmp_path / "runtime"
    for name, path in (
        ("HOME", tmp_path / "home"),
        ("XDG_CONFIG_HOME", tmp_path / "xdg"),
        ("POTPIE_HARNESS_HOME", tmp_path / "harness"),
    ):
        path.mkdir(parents=True)
        monkeypatch.setenv(name, str(path))
    monkeypatch.setenv("CONTEXT_ENGINE_HOME", str(home))
    monkeypatch.setenv("CONTEXT_ENGINE_HOST_MODE", "daemon")
    monkeypatch.setenv("CONTEXT_ENGINE_BACKEND", "embedded")
    monkeypatch.setenv("POTPIE_TELEMETRY_DISABLED", "1")
    monkeypatch.setenv("PYTHON_KEYRING_BACKEND", "keyring.backends.null.Keyring")
    try:
        yield home
    finally:
        with contextlib.suppress(Exception):
            Daemon(home=home, in_process=False).stop()
        pid = read_daemon_pid(home)
        if pid is not None:
            # Test cleanup of a daemon a failed stop left running.
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)


def _crashed_daemon(home: Path) -> int:
    """Start a daemon, then kill it so its records stay behind, like a reboot."""
    pid = int(Daemon(home=home, in_process=False, startup_timeout_s=30).start()["pid"])
    os.kill(pid, signal.SIGKILL)
    with contextlib.suppress(ChildProcessError):
        os.waitpid(pid, 0)
    return pid


@pytest.fixture
def resolve(runtime_home: Path):
    """Start ``potpie resolve`` processes; kill any still running at teardown.

    Torn down before ``runtime_home``, so a command that timed out cannot
    outlive the test or race the daemon's cleanup.
    """
    started: list[subprocess.Popen[str]] = []

    def run(*, json_output: bool) -> subprocess.Popen[str]:
        args = (sys.executable, *_CLI, *(("--json",) if json_output else ()))
        command = subprocess.Popen(
            (*args, "resolve", "how do we deploy"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        started.append(command)
        return command

    try:
        yield run
    finally:
        for command in started:
            if command.poll() is None:
                command.kill()
            command.communicate()


def _boots(home: Path) -> int:
    log = (home / "logs" / "potpied.log").read_text(encoding="utf-8")
    return log.count("Application startup complete")


def test_a_command_after_a_crash_starts_the_daemon_and_is_served(
    runtime_home: Path, resolve
) -> None:
    crashed = _crashed_daemon(runtime_home)
    assert read_daemon_pid(runtime_home) == crashed

    command = resolve(json_output=False)
    stdout, stderr = command.communicate(timeout=90)

    # No pot exists, so the daemon's own selection answers: it was reached.
    assert command.returncode == 1, stdout + stderr
    assert "No active pot" in stdout + stderr
    assert "starting it" in stderr
    restarted = read_daemon_pid(runtime_home)
    assert restarted not in (None, crashed)
    assert Daemon(home=runtime_home, in_process=False).status()["ready"] is True


def test_commands_started_together_boot_one_daemon(runtime_home: Path, resolve) -> None:
    _crashed_daemon(runtime_home)
    boots_before = _boots(runtime_home)

    commands = [resolve(json_output=True) for _ in range(4)]
    outputs = [command.communicate(timeout=120) for command in commands]

    for command, (stdout, stderr) in zip(commands, outputs, strict=True):
        assert command.returncode == 1, stdout + stderr
        assert json.loads(stdout)["code"] == "no_active_pot"
        # --json keeps stderr free of the human start notice.
        assert "starting it" not in stderr
    assert _boots(runtime_home) == boots_before + 1


def test_in_process_mode_never_starts_a_daemon(
    runtime_home: Path, resolve, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CONTEXT_ENGINE_HOST_MODE", "in_process")

    command = resolve(json_output=True)
    stdout, stderr = command.communicate(timeout=90)

    assert command.returncode == 1, stdout + stderr
    assert json.loads(stdout)["code"] == "no_active_pot"
    assert read_daemon_pid(runtime_home) is None
