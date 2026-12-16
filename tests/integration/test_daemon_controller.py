from __future__ import annotations

# ruff: noqa: S101 - pytest integration tests use assertions intentionally.

import asyncio
import os
import signal
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from potpie.runtime import (
    DaemonController,
    DaemonBootSpec,
    DaemonLaunchSpec,
    ProtocolTransportError,
    RuntimeEndpoint,
    StopResult,
    DaemonObserver,
    generate_bearer_token,
)
from potpie_context_engine import Failure, Success


_CHILD_RUNTIME = """
import asyncio
import os
from pathlib import Path
from potpie.runtime import (
    CanonicalDaemonRuntime,
    OperationCoordinator,
    RuntimeEndpoint,
    RuntimeOwnershipLock,
    run_foreground,
)
from potpie_context_engine import Success

class Handler:
    async def handle(self, request, *, authentication):
        return Success({"operation": request.operation.value})

runtime = CanonicalDaemonRuntime(
    endpoint=RuntimeEndpoint(kind="uds", address=os.environ["TEST_DAEMON_SOCKET"]),
    bearer_token=os.environ["TEST_DAEMON_TOKEN"],
    operation_handler=Handler(),
    ownership=RuntimeOwnershipLock(Path(os.environ["TEST_DAEMON_LOCK"])),
    instance_id=os.environ["TEST_DAEMON_INSTANCE"],
    coordinator=OperationCoordinator(),
)
asyncio.run(run_foreground(runtime))
"""


class _FallbackObserver:
    def __init__(self, *, ready: bool, stop_refusal: str = "unresponsive") -> None:
        self._ready = ready
        self._stop_refusal = stop_refusal
        self.closed = 0

    @property
    def instance_id(self) -> str:
        return "fallback-instance"

    async def wait_ready(self, process, *, timeout_s: float):
        del process, timeout_s
        if self._ready:
            return Success(None)
        return Failure(
            ProtocolTransportError(
                code="not_ready",
                message="not ready",
                retry_posture="safe",
            )
        )

    async def request_stop(self):
        return Failure(
            ProtocolTransportError(
                code=self._stop_refusal,
                message=self._stop_refusal,
                retry_posture="unknown",
            )
        )

    async def close(self) -> None:
        self.closed += 1


class _AttachedProcess:
    def __init__(self) -> None:
        self.pid = 4242
        self.returncode = None
        self.terminate_calls = 0
        self.kill_calls = 0
        self.wait_calls = 0

    async def wait(self) -> int:
        self.wait_calls += 1
        return 0

    def terminate(self) -> None:
        self.terminate_calls += 1

    def kill(self) -> None:
        self.kill_calls += 1


class _HungHandshakeClient:
    async def handshake(self) -> object:
        await asyncio.Event().wait()
        raise AssertionError("unreachable")


@pytest.mark.anyio
async def test_controller_starts_observes_and_typed_stops_real_foreground_child(
    tmp_path: Path,
    short_socket_dir: Path,
) -> None:
    socket_path = short_socket_dir / "controller.sock"
    log_path = tmp_path / "daemon.log"
    log_path.write_text("controller boot\n", encoding="utf-8")
    token = generate_bearer_token()
    instance_id = "controller-instance"
    endpoint = RuntimeEndpoint(kind="uds", address=str(socket_path))
    observer = DaemonObserver(
        endpoint=endpoint,
        bearer_token=token,
        expected_instance_id=instance_id,
    )
    controller = DaemonController(
        boot_factory=lambda: DaemonBootSpec(
            launch=DaemonLaunchSpec(
                command=(sys.executable, "-c", _CHILD_RUNTIME),
                cwd=tmp_path,
                environment={
                    "TEST_DAEMON_SOCKET": str(socket_path),
                    "TEST_DAEMON_TOKEN": token,
                    "TEST_DAEMON_INSTANCE": instance_id,
                    "TEST_DAEMON_LOCK": str(short_socket_dir / "controller.lock"),
                },
                log_path=log_path,
            ),
            observer=observer,
        ),
        readiness_timeout_s=5,
        stop_timeout_s=2,
    )

    started = await controller.start()
    status = await controller.status()
    stopped = await controller.stop()

    assert isinstance(started, Success)
    assert started.value.running is True
    assert started.value.ready is True
    assert started.value.pid is not None
    assert status.running is True
    assert status.ready is True
    assert status.instance_id == instance_id
    assert controller.logs() == ["controller boot"]
    assert isinstance(stopped, Success)
    assert stopped.value.mode == "typed_shutdown"
    assert controller.pid is None
    assert not socket_path.exists()
    assert stat.S_IMODE(log_path.stat().st_mode) == 0o600


@pytest.mark.anyio
async def test_controller_falls_back_to_bounded_signal_termination() -> None:
    observer = _FallbackObserver(ready=True)
    controller = DaemonController(
        boot_factory=lambda: DaemonBootSpec(
            launch=DaemonLaunchSpec(
                command=(sys.executable, "-c", "import time; time.sleep(60)"),
            ),
            observer=observer,
        ),
        readiness_timeout_s=1,
        stop_timeout_s=0.5,
    )

    started = await controller.start()
    stopped = await controller.stop()

    assert isinstance(started, Success)
    assert isinstance(stopped, Success)
    assert stopped.value == StopResult(
        mode="terminated", exit_code=-int(signal.SIGTERM)
    )
    assert observer.closed == 1
    assert controller.pid is None


@pytest.mark.anyio
async def test_process_creation_failure_closes_observer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observer = _FallbackObserver(ready=True)

    def fail_process_creation(*_args: object, **_kwargs: object) -> object:
        raise OSError("cannot create process")

    monkeypatch.setattr(subprocess, "Popen", fail_process_creation)
    controller = DaemonController(
        boot_factory=lambda: DaemonBootSpec(
            launch=DaemonLaunchSpec(command=(sys.executable, "-c", "pass")),
            observer=observer,
        )
    )

    outcome = await controller.start()

    assert isinstance(outcome, Failure)
    assert outcome.error.code == "daemon_process_creation_failed"
    assert observer.closed == 1


@pytest.mark.anyio
async def test_readiness_handshake_is_bounded_by_probe_deadline(
    tmp_path: Path,
) -> None:
    observer = DaemonObserver(
        endpoint=RuntimeEndpoint(kind="uds", address=str(tmp_path / "missing.sock")),
        bearer_token="x" * 32,
        expected_instance_id="instance-1",
    )
    observer._client = _HungHandshakeClient()  # type: ignore[assignment]

    outcome = await observer.wait_ready(_AttachedProcess(), timeout_s=0.01)

    assert isinstance(outcome, Failure)
    assert outcome.error.code == "daemon_readiness_timeout"
    await observer.close()


@pytest.mark.anyio
@pytest.mark.parametrize("ready", (False, True))
async def test_attached_controller_refuses_signal_fallback(ready: bool) -> None:
    process = _AttachedProcess()
    observer = _FallbackObserver(ready=ready)
    controller = DaemonController(
        boot_factory=lambda: pytest.fail("attached stop must not compose a boot"),
        readiness_timeout_s=1,
        stop_timeout_s=0.1,
    )

    attached = await controller.attach(process=process, observer=observer)
    stopped = await controller.stop()

    assert isinstance(attached, Success)
    assert attached.value.ready is ready
    assert isinstance(stopped, Failure)
    assert stopped.error.code == "daemon_attached_shutdown_unavailable"
    assert stopped.error.retry_posture == "safe"
    assert process.terminate_calls == 0
    assert process.kill_calls == 0
    assert process.wait_calls == 0
    assert observer.closed == 1


@pytest.mark.anyio
async def test_a_daemon_from_another_version_is_named_with_its_repair() -> None:
    """After an upgrade the old daemon refuses the new client's handshake, so
    authenticated shutdown cannot reach it; the refusal says what to do."""
    process = _AttachedProcess()
    observer = _FallbackObserver(ready=True, stop_refusal="operation_catalog_mismatch")
    controller = DaemonController(
        boot_factory=lambda: pytest.fail("attached stop must not compose a boot"),
        readiness_timeout_s=1,
        stop_timeout_s=0.1,
    )

    await controller.attach(process=process, observer=observer)
    stopped = await controller.stop()

    assert isinstance(stopped, Failure)
    assert stopped.error.code == "daemon_attached_shutdown_unavailable"
    assert stopped.error.details["cause_code"] == "operation_catalog_mismatch"
    next_action = stopped.error.recommended_next_action
    assert f"pid {process.pid}" in next_action
    assert "potpie daemon start" in next_action
    assert process.terminate_calls == 0 and process.kill_calls == 0


@pytest.mark.anyio
async def test_controller_restart_composes_fresh_boot_identity(
    tmp_path: Path,
    short_socket_dir: Path,
) -> None:
    from potpie.daemon.process_liveness import pid_alive

    boot_count = 0

    def boot_factory() -> DaemonBootSpec:
        nonlocal boot_count
        boot_count += 1
        token = generate_bearer_token()
        instance_id = f"restart-instance-{boot_count}"
        endpoint = RuntimeEndpoint(
            kind="uds",
            address=str(short_socket_dir / f"restart-{boot_count}.sock"),
        )
        return DaemonBootSpec(
            launch=DaemonLaunchSpec(
                command=(sys.executable, "-c", _CHILD_RUNTIME),
                cwd=tmp_path,
                log_path=tmp_path / f"restart-{boot_count}.log",
                environment={
                    "TEST_DAEMON_SOCKET": endpoint.address,
                    "TEST_DAEMON_TOKEN": token,
                    "TEST_DAEMON_INSTANCE": instance_id,
                    "TEST_DAEMON_LOCK": str(
                        short_socket_dir / f"restart-{boot_count}.lock"
                    ),
                },
            ),
            observer=DaemonObserver(
                endpoint=endpoint,
                bearer_token=token,
                expected_instance_id=instance_id,
            ),
        )

    controller = DaemonController(
        boot_factory=boot_factory,
        readiness_timeout_s=5,
        stop_timeout_s=2,
    )
    try:
        first = await controller.start()
        assert isinstance(first, Success), (first, controller.logs())
        first_pid = first.value.pid
        assert first_pid is not None

        restarted = await controller.restart()

        assert isinstance(restarted, Success), (restarted, controller.logs())
        assert restarted.value.instance_id == "restart-instance-2"
        assert restarted.value.instance_id != first.value.instance_id
        assert restarted.value.pid != first_pid
        assert not pid_alive(first_pid)
        assert boot_count == 2
    finally:
        stopped = await controller.stop()

    assert isinstance(stopped, Success)
    assert controller.pid is None


@pytest.mark.anyio
async def test_readiness_failure_terminates_owned_child_and_returns_typed_error() -> (
    None
):
    observer = _FallbackObserver(ready=False)
    controller = DaemonController(
        boot_factory=lambda: DaemonBootSpec(
            launch=DaemonLaunchSpec(
                command=(sys.executable, "-c", "import time; time.sleep(60)"),
            ),
            observer=observer,
        ),
        readiness_timeout_s=0.1,
        stop_timeout_s=0.5,
    )

    outcome = await controller.start()

    assert isinstance(outcome, Failure)
    assert outcome.error.code == "daemon_readiness_failed"
    assert controller.pid is None
    assert observer.closed == 1


class _HungObserver(_FallbackObserver):
    def __init__(self) -> None:
        super().__init__(ready=False)
        self.waiting = asyncio.Event()
        self.pid: int | None = None

    async def wait_ready(self, process, *, timeout_s: float):
        del timeout_s
        self.pid = process.pid
        self.waiting.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")


@pytest.mark.anyio
async def test_cancelled_start_terminates_the_unrecorded_child() -> None:
    # Ctrl+C during readiness cancels start(). The child sits in its own
    # session and has no PID record yet, so start() must stop it itself.
    from potpie.daemon.process_liveness import pid_alive

    observer = _HungObserver()
    controller = DaemonController(
        boot_factory=lambda: DaemonBootSpec(
            launch=DaemonLaunchSpec(
                command=(sys.executable, "-c", "import time; time.sleep(60)"),
            ),
            observer=observer,
        ),
        readiness_timeout_s=60,
        stop_timeout_s=5,
    )

    start = asyncio.ensure_future(controller.start())
    await asyncio.wait_for(observer.waiting.wait(), timeout=30)
    start.cancel()
    with pytest.raises(asyncio.CancelledError):
        await start

    assert observer.pid is not None
    assert not pid_alive(observer.pid)
    assert controller.pid is None
    assert observer.closed == 1


class _StubbornChildObserver(_FallbackObserver):
    """Fails readiness once the child has started ignoring SIGTERM."""

    def __init__(self, marker: Path) -> None:
        super().__init__(ready=False)
        self.marker = marker
        self.failed = asyncio.Event()
        self.process = None

    async def wait_ready(self, process, *, timeout_s: float):
        self.process = process
        deadline = asyncio.get_running_loop().time() + timeout_s
        while not self.marker.exists():
            assert asyncio.get_running_loop().time() < deadline, "child never started"
            await asyncio.sleep(0.01)
        self.failed.set()
        return await super().wait_ready(process, timeout_s=timeout_s)


@pytest.mark.anyio
@pytest.mark.skipif(sys.platform == "win32", reason="SIGTERM cannot be ignored")
async def test_cancelling_a_failed_start_while_stopping_kills_the_child(
    tmp_path: Path,
) -> None:
    # Readiness failed and the child ignores SIGTERM, so start() is waiting
    # out the stop timeout when Ctrl+C lands. It must not leave the child
    # running unrecorded.
    marker = tmp_path / "ignoring-sigterm"
    child = (
        "import pathlib, signal, sys, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "pathlib.Path(sys.argv[1]).touch()\n"
        "time.sleep(60)\n"
    )
    observer = _StubbornChildObserver(marker)
    controller = DaemonController(
        boot_factory=lambda: DaemonBootSpec(
            launch=DaemonLaunchSpec(
                command=(sys.executable, "-c", child, str(marker)),
            ),
            observer=observer,
        ),
        readiness_timeout_s=30,
        stop_timeout_s=60,
    )

    start = asyncio.ensure_future(controller.start())
    await asyncio.wait_for(observer.failed.wait(), timeout=30)
    await asyncio.sleep(0.2)
    assert not start.done()
    start.cancel()
    with pytest.raises(asyncio.CancelledError):
        await start

    # The controller killed the child and reaped it: nothing is left to wait
    # on. Check before reading ``returncode``, whose poll would reap it too.
    with pytest.raises(ChildProcessError):
        os.waitpid(observer.process.pid, os.WNOHANG)
    assert observer.process.returncode == -signal.SIGKILL
    assert observer.closed == 1
