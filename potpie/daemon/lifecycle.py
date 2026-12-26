"""Canonical local daemon lifecycle controlled by Potpie."""

from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from potpie import build_info
from potpie.daemon.discovery import (
    DaemonDiscoveryError,
    credential_path,
    discovery_path,
    load_daemon_connection,
    pid_path,
    read_daemon_pid,
    read_daemon_discovery,
    remove_daemon_runtime_records,
    select_runtime_endpoint,
)
from potpie.daemon.log_reader import (
    DEFAULT_LOG_TAIL_LINES,
    FOLLOW_POLL_SECONDS,
    follow_log,
    read_log_tail,
)
from potpie.daemon.process_liveness import pid_alive as _pid_alive
from potpie.runtime.controller import (
    WINDOWS_DAEMON_CREATIONFLAGS,
    DaemonBootSpec,
    DaemonController,
    DaemonLaunchSpec,
    DaemonObserver,
    DaemonProcessHandle,
)
from potpie.runtime.protocol import (
    PROTOCOL_VERSION,
    DaemonStatusResult,
    ProtocolTransportError,
    RuntimeBoundaryError,
)
from potpie.runtime.resource_manager import ResourceLifecycleError
from potpie.runtime.ownership import RuntimeOwnershipLock
from potpie.runtime.transport import RuntimeEndpoint, generate_bearer_token
from potpie_context_engine import Failure, Success
from potpie.config.local_paths import default_home
from potpie_context_engine.core.lifecycle import DONE, SKIPPED, SetupPlan, StepResult

#: Held by a running daemon for its whole life (``potpie.daemon.__main__``).
RUNTIME_LOCK_FILENAME = "daemon.runtime.lock"
#: Held by a CLI process while it checks for, starts, or replaces the daemon.
START_LOCK_FILENAME = "daemon.start.lock"
_START_LOCK_POLL_S = 0.05
_START_LOCK_MARGIN_S = 30.0


_OWNERSHIP_RETRY_S = 1.0


class DaemonStartError(Exception):
    """Raised when the canonical local daemon cannot become ready."""

    def __init__(self, message: str, *, log_path: Path | None = None) -> None:
        super().__init__(message)
        self.log_path = log_path


class DaemonStopError(Exception):
    """Raised when a detached daemon cannot be stopped safely."""

    def __init__(self, error: ResourceLifecycleError) -> None:
        super().__init__(error.message)
        self.error = error


class _RecordedDaemonProcess:
    """Process handle for a child created by an earlier CLI invocation.

    It is observed, never signalled: the controller uses operating-system
    termination only on a child it created itself (DAEMON-052, ADR-0012), so
    ``terminate`` and ``kill`` refuse rather than act on a recorded PID that
    may since have been reused.
    """

    def __init__(self, pid: int, *, poll_interval_s: float = 0.05) -> None:
        self._pid = pid
        self._poll_interval_s = poll_interval_s
        self._returncode: int | None = None

    @property
    def pid(self) -> int:
        return self._pid

    @property
    def returncode(self) -> int | None:
        if self._returncode is None and not _pid_alive(self._pid):
            self._returncode = 0
        return self._returncode

    async def wait(self) -> int:
        while _pid_alive(self._pid):
            await asyncio.sleep(self._poll_interval_s)
        self._returncode = 0
        return self._returncode

    def terminate(self) -> None:
        self._refuse_signal()

    def kill(self) -> None:
        self._refuse_signal()

    def _refuse_signal(self) -> None:
        raise PermissionError(
            f"refusing to signal recorded daemon pid {self._pid}: only a "
            "directly owned child may be terminated"
        )


@dataclass
class Daemon:
    """Local daemon lifecycle: in-process stand-in or detached process."""

    home: Path = field(default_factory=default_home)
    in_process: bool = True
    startup_timeout_s: float = 60.0
    # FalkorDB Lite's embedded server shutdown (especially 2.0.1's redislite
    # atexit handler) can take slightly over 10 s to flush and exit.
    stop_timeout_s: float = 30.0
    _controller: DaemonController | None = field(default=None, init=False, repr=False)
    _runner: asyncio.Runner | None = field(default=None, init=False, repr=False)
    _pending_endpoint: RuntimeEndpoint | None = field(
        default=None, init=False, repr=False
    )
    _pending_instance_id: str | None = field(default=None, init=False, repr=False)
    _pending_observer: DaemonObserver | _PublishedEndpointObserver | None = field(
        default=None, init=False, repr=False
    )
    #: The PID recorded for the daemon ``_controller`` drives. For a daemon
    #: this invocation started it is the PID the daemon reported for itself,
    #: which differs from the launched PID under a Windows venv redirector.
    _controller_daemon_pid: int | None = field(default=None, init=False, repr=False)
    _holds_start_lock: bool = field(default=False, init=False, repr=False)

    def discovery(self) -> dict[str, object] | None:
        """Return the single canonical daemon discovery document."""

        try:
            discovery = read_daemon_discovery(self.home)
        except DaemonDiscoveryError:
            return None
        return discovery.to_document() if discovery is not None else None

    def status(self) -> dict[str, Any]:
        if self.in_process:
            return {
                "up": True,
                "mode": "in_process",
                "home": str(self.home),
                "detail": "in-process host; no detached daemon",
            }
        legacy_pid = _legacy_daemon_pid(self.home)
        if legacy_pid is not None:
            return {
                "up": True,
                "ready": False,
                "mode": "detached",
                "home": str(self.home),
                "pid": legacy_pid,
                "legacy": True,
                "detail": _legacy_daemon_message(legacy_pid),
            }
        # A daemon holds the runtime lock for its whole life, so when the lock
        # is free every record is stale: one whose PID the OS has since given
        # to an unrelated process, or a partial set from a daemon killed while
        # it was writing them. Probing the lock takes it for a moment, so wait
        # out any start in progress first, and read the PID only then: the
        # start may have replaced it.
        try:
            with self._start_lock():
                pid = self._recorded_pid()
                if self._has_runtime_records() and self._cleanup_runtime_records():
                    pid = None
                up = bool(pid and _pid_alive(pid))
        except DaemonStartError as exc:
            return {
                "up": False,
                "ready": False,
                "mode": "detached",
                "home": str(self.home),
                "pid": None,
                "detail": str(exc),
            }
        if not up:
            pid = None
        result: dict[str, Any] = {
            "up": up,
            "ready": False,
            "mode": "detached",
            "home": str(self.home),
            "pid": pid,
            "detail": "detached daemon running"
            if up
            else "detached daemon not running",
        }
        if not up or pid is None:
            return result
        connection = self._connection_for_pid(pid)
        if connection is None:
            result["detail"] = "detached daemon running without canonical discovery"
            return result
        discovery, observer = connection
        result["transport"] = discovery.endpoint.kind
        result["socket"] = discovery.endpoint.display
        try:
            daemon_status = self._run(observer.status())
            if isinstance(daemon_status, Success):
                result["backend"] = daemon_status.value.backend_profile
                result["url"] = daemon_status.value.ui_url
                compatible = observer.catalog_compatible is not False
                result["compatible"] = compatible
                # Use this authenticated response for readiness too. A separate
                # short handshake probe can time out while this status request
                # succeeds, or succeed before the daemon begins draining.
                result["ready"] = (
                    compatible and daemon_status.value.lifecycle_state == "ready"
                )
                result.update(_served_build(daemon_status.value, compatible))
                if not compatible:
                    result["older"] = _daemon_is_older(
                        daemon_status.value.version, observer.protocol_max
                    )
                    result["detail"] = (
                        "detached daemon running a different Potpie version; "
                        "it answers status and shutdown only"
                    )
        finally:
            self._run(observer.close())
        return result

    def health(self) -> dict[str, Any]:
        if self.in_process:
            return {"live": True, "mode": "in_process"}
        status = self.status()
        return {
            "live": bool(status.get("up") and status.get("ready")),
            "mode": "detached",
            **({"pid": status["pid"]} if status.get("pid") else {}),
            **({"backend": status["backend"]} if "backend" in status else {}),
        }

    def log_path(self) -> Path | None:
        """The daemon log file, or ``None`` while the daemon has written none."""

        for path in self._log_paths():
            if path.exists():
                return path
        return None

    def logs(
        self,
        *,
        tail: int | None = DEFAULT_LOG_TAIL_LINES,
        since: datetime | None = None,
    ) -> list[str]:
        """The last ``tail`` lines of the daemon log, newest last.

        ``tail=None`` reads the whole file; ``since`` keeps lines at or after
        that local wall-clock time.
        """

        path = self.log_path()
        if path is None:
            return []
        return read_log_tail(path, tail=tail, since=since)

    def follow_logs(
        self,
        *,
        tail: int | None = DEFAULT_LOG_TAIL_LINES,
        since: datetime | None = None,
        poll_interval: float = FOLLOW_POLL_SECONDS,
    ) -> Iterator[str]:
        """Yield the log tail, then each line appended after it, until closed."""

        return follow_log(
            self.log_path, tail=tail, since=since, poll_interval=poll_interval
        )

    def ensure(self, plan: SetupPlan | None = None) -> StepResult:
        if self.in_process:
            return StepResult(
                "daemon.ensure",
                SKIPPED,
                "in-process host; no detached daemon to start",
                metadata={"mode": "in_process"},
            )
        info = self.ensure_running(backend=plan.backend if plan is not None else None)
        if info["action"] == "none":
            return StepResult(
                "daemon.ensure",
                SKIPPED,
                f"daemon already running (pid={info.get('pid')})",
                metadata={"mode": "detached", **info},
            )
        return StepResult(
            "daemon.ensure",
            DONE,
            f"daemon {info['action']} (pid={info.get('pid')})",
            metadata={"mode": "detached", **info},
        )

    def ensure_running(self, *, backend: str | None = None) -> dict[str, Any]:
        """Leave a daemon serving this build when that is safe to do unasked.

        Starts one when none is running, clearing records a dead daemon left
        behind (after a reboot, say). Replaces one only when it comes from an
        *older* Potpie, keeping its backend: an upgrade then needs no manual
        restart, and two installs of different versions cannot take turns
        replacing each other's daemon. Anything else is left alone, and the
        caller reports it from the returned status.

        Returns the status of the daemon now recorded plus ``action``:
        ``"none"``, ``"started"`` or ``"replaced"``. ``backend`` applies to a
        fresh start only; a running daemon's backend is never changed here.
        Concurrent callers queue on the start lock, so only one starts a daemon
        and the rest find it running.
        """

        with self._start_lock():
            status = self.status()
            if status.get("legacy"):
                raise DaemonStopError(_legacy_daemon_error(status["pid"]))
            if not status["up"]:
                self._start_unlocked(backend=backend)
                return {**self.status(), "action": "started"}
            if status.get("compatible") is False and status.get("older"):
                old_backend = status.get("backend")
                self.stop()
                self._start_unlocked(
                    backend=old_backend if isinstance(old_backend, str) else None
                )
                return {
                    **self.status(),
                    "action": "replaced",
                    "replaced_pid": status.get("pid"),
                    "replaced_version": status.get("version"),
                }
            return {**status, "action": "none"}

    def install(self) -> dict[str, Any]:
        return {
            "installed": False,
            "detail": "no service unit for the local OSS daemon",
        }

    def start(self, *, backend: str | None = None) -> dict[str, Any]:
        with self._start_lock():
            return self._start_unlocked(backend=backend)

    def _start_unlocked(self, *, backend: str | None) -> dict[str, Any]:
        legacy_pid = _legacy_daemon_pid(self.home)
        if legacy_pid is not None:
            # Starting beside it would orphan it and contend for its graph.
            raise DaemonStartError(_legacy_daemon_message(legacy_pid))
        # Records left while nobody holds the runtime lock are stale and go.
        # A ``potpie daemon stop`` can take that lock for a moment outside the
        # start lock, so only a lock that stays held means another daemon owns
        # this home.
        deadline = time.monotonic() + _OWNERSHIP_RETRY_S
        while not self._cleanup_runtime_records():
            pid = self._recorded_pid()
            if pid is not None and _pid_alive(pid):
                raise DaemonStartError(f"daemon already running (pid={pid})")
            if time.monotonic() >= deadline:
                raise DaemonStartError("another daemon boot owns the runtime scope")
            time.sleep(0.05)
        # Here, not only in the child: the readiness deadline below would kill
        # a child still busy upgrading a large home.
        from potpie.setup.data_migrations import DataMigrationError, migrate_home

        try:
            migrate_home(self.home)
        except DataMigrationError as exc:
            raise DaemonStartError(str(exc)) from exc
        controller = self._new_controller(backend=backend)
        outcome = self._run(controller.start())
        if isinstance(outcome, Failure):
            self._cleanup_runtime_records()
            raise DaemonStartError(
                outcome.error.message,
                log_path=self.home / "logs" / "potpied.log",
            )
        instance_id = self._pending_instance_id
        endpoint = self._pending_endpoint or (
            _published_endpoint(self.home, instance_id=instance_id)
            if instance_id is not None
            else None
        )
        if endpoint is None or instance_id is None or outcome.value.pid is None:
            self._run(controller.stop())
            self._cleanup_runtime_records()
            raise DaemonStartError("daemon boot identity was not retained")
        # The daemon has published its own records under its ownership lock.
        daemon_pid = (
            self._served_daemon_pid(instance_id=instance_id) or outcome.value.pid
        )
        self._controller = controller
        self._controller_daemon_pid = daemon_pid
        status = self.status()
        return {
            "pid": daemon_pid,
            "socket": endpoint.display,
            "bind": f"{endpoint.kind}:{endpoint.display}",
            "url": status.get("url", ""),
        }

    def stop(self) -> dict[str, Any]:
        legacy_pid = _legacy_daemon_pid(self.home)
        if legacy_pid is not None:
            raise DaemonStopError(_legacy_daemon_error(legacy_pid))
        controller = self._controller
        pid = controller.pid if controller is not None else self._recorded_pid()
        if pid is None:
            if not self._cleanup_runtime_records():
                self._raise_cleanup_ownership_conflict(expected_pid=None)
            return {"detail": "daemon not running"}
        if not _pid_alive(pid):
            if not self._cleanup_runtime_records(expected_pid=pid):
                self._raise_cleanup_ownership_conflict(expected_pid=pid)
            return {"detail": "stale pid file removed"}
        if controller is None and self._cleanup_runtime_records():
            # The process is alive but holds no ownership lock: the OS reused
            # the PID of a daemon that died, so there is nothing to stop.
            return {"detail": "stale pid file removed"}
        expected_instance_id = (
            controller.instance_id if controller is not None else None
        )
        if controller is None:
            connection = self._connection_for_pid(pid)
            if connection is None:
                raise DaemonStopError(
                    ResourceLifecycleError(
                        code="daemon_attached_identity_unavailable",
                        message=(
                            "refusing to signal the recorded process because its "
                            "daemon identity could not be authenticated"
                        ),
                        details={"pid": pid},
                        recommended_next_action=(
                            "inspect daemon status and runtime records before "
                            "manual recovery"
                        ),
                        retry_posture="safe",
                    )
                )
            discovery, observer = connection
            expected_instance_id = discovery.instance_id
            controller = self._controller_for_existing(pid, observer=observer)
        outcome = self._run(controller.stop())
        if isinstance(outcome, Failure):
            self._controller = None
            raise DaemonStopError(outcome.error)
        self._cleanup_runtime_records_under_lock(
            expected_instance_id=expected_instance_id,
            expected_pid=pid,
        )
        self._controller = None
        detail = {
            "already_stopped": "daemon not running",
            "typed_shutdown": "daemon stopped",
            "terminated": "daemon stopped",
            "killed": "daemon killed (forced after timeout)",
        }[outcome.value.mode]
        return {"detail": detail}

    def restart(self) -> dict[str, Any]:
        # Held across stop and start, so a command starting a daemon on demand
        # cannot slip one in between them.
        with self._start_lock():
            current_status = self.status()
            if current_status.get("legacy"):
                raise DaemonStopError(_legacy_daemon_error(current_status["pid"]))
            current_backend = current_status.get("backend")
            if current_status.get("up") and not isinstance(current_backend, str):
                raise RuntimeError(
                    "cannot determine running daemon backend; "
                    "refusing restart to avoid backend drift"
                )
            self.stop()
            info = self._start_unlocked(
                backend=current_backend if isinstance(current_backend, str) else None
            )
        status = self.status()
        if "backend" in status:
            info = {**info, "backend": status["backend"]}
        return {**info, "started": info}

    @contextmanager
    def _start_lock(self) -> Iterator[None]:
        """Let one process at a time check for, start, or replace the daemon.

        Separate from the runtime lock the daemon holds while it lives: this
        one covers the moments before a new daemon takes that lock. Waiting
        callers poll, and give up only after the holder could have finished a
        stop and a full start. Reentrant within one ``Daemon``.
        """

        if self._holds_start_lock:
            yield
            return
        lock = RuntimeOwnershipLock((self.home / START_LOCK_FILENAME).resolve())
        # An owned child can wait stop_timeout_s twice (typed shutdown, then SIGTERM).
        deadline = (
            time.monotonic()
            + self.startup_timeout_s
            + 2 * self.stop_timeout_s
            + _START_LOCK_MARGIN_S
        )
        while isinstance(lock.acquire(), Failure):
            if time.monotonic() >= deadline:
                raise DaemonStartError(
                    "another Potpie command is still starting the daemon"
                )
            time.sleep(_START_LOCK_POLL_S)
        self._holds_start_lock = True
        try:
            yield
        finally:
            self._holds_start_lock = False
            lock.release()

    def _new_controller(self, *, backend: str | None) -> DaemonController:
        return DaemonController(
            boot_factory=lambda: self._boot_spec(backend=backend),
            readiness_timeout_s=self.startup_timeout_s,
            stop_timeout_s=self.stop_timeout_s,
            log_paths=self._log_paths(),
        )

    def _log_paths(self) -> tuple[Path, ...]:
        return (self.home / "logs" / "potpied.log", self.home / "daemon.log")

    def _served_daemon_pid(self, *, instance_id: str) -> int | None:
        """The PID the freshly started daemon reports for itself, if it says.

        The launched PID is not always the daemon: in a Windows virtual
        environment ``python.exe`` is a redirector that starts the real
        interpreter as its own child, so the launched PID names the redirector.
        The daemon records its own ``os.getpid()``, and liveness must watch the
        process that serves, so ``start`` reports and drives the PID the
        authenticated daemon reports. The launched PID stays the fallback.
        """

        observer = self._pending_observer
        if observer is None:
            return None
        try:
            served = self._run(observer.status())
        except Exception:  # noqa: BLE001 - the launched PID is a safe fallback
            return None
        if not isinstance(served, Success):
            return None
        status = served.value
        if status.instance_id != instance_id or status.pid <= 0:
            return None
        return status.pid

    def _controller_for_existing(
        self,
        pid: int,
        *,
        observer: DaemonObserver,
    ) -> DaemonController:
        current = self._controller
        if (
            current is not None
            and current.pid is not None
            and pid in (current.pid, self._controller_daemon_pid)
        ):
            return current
        controller = self._new_controller(backend=None)
        self._run(
            controller.attach(
                process=_RecordedDaemonProcess(pid),
                observer=observer,
                launch=None,
            )
        )
        self._controller = controller
        self._controller_daemon_pid = pid
        return controller

    def _connection_for_pid(self, pid: int):
        try:
            connection = load_daemon_connection(self.home)
        except DaemonDiscoveryError:
            return None
        if connection.discovery.pid != pid:
            return None
        return (
            connection.discovery,
            DaemonObserver(
                endpoint=connection.discovery.endpoint,
                bearer_token=connection.bearer_token,
                expected_instance_id=connection.discovery.instance_id,
            ),
        )

    def _run(self, awaitable: Any) -> Any:
        if self._runner is None:
            self._runner = asyncio.Runner()
        return self._runner.run(awaitable)

    def _boot_spec(self, *, backend: str | None) -> DaemonBootSpec:
        instance_id = str(uuid4())
        endpoint = select_runtime_endpoint(self.home, instance_id=instance_id)
        bearer_token = generate_bearer_token()
        observer: DaemonObserver | _PublishedEndpointObserver = (
            DaemonObserver(
                endpoint=endpoint,
                bearer_token=bearer_token,
                expected_instance_id=instance_id,
            )
            if endpoint is not None
            else _PublishedEndpointObserver(
                home=self.home,
                bearer_token=bearer_token,
                expected_instance_id=instance_id,
            )
        )
        self._pending_endpoint = endpoint
        self._pending_instance_id = instance_id
        self._pending_observer = observer
        return DaemonBootSpec(
            launch=self._launch_spec(
                backend=backend,
                endpoint=endpoint,
                instance_id=instance_id,
                bearer_token=bearer_token,
            ),
            observer=observer,
        )

    def _launch_spec(
        self,
        *,
        backend: str | None,
        endpoint: RuntimeEndpoint | None,
        instance_id: str,
        bearer_token: str,
    ) -> DaemonLaunchSpec:
        from potpie.cli.telemetry.settings import load_cli_runtime_settings
        from potpie.runtime.settings import (
            project_child_environment,
        )

        overrides = {
            "CONTEXT_ENGINE_HOME": str(self.home.resolve()),
            # Without a socket path the daemon binds a loopback TCP port the OS
            # picks, and the explorer always does: a port probed free here
            # could be taken before the daemon binds it.
            "POTPIE_DAEMON_ENDPOINT_KIND": endpoint.kind if endpoint else "tcp",
            **(
                {"POTPIE_DAEMON_ENDPOINT_ADDRESS": endpoint.address} if endpoint else {}
            ),
            "POTPIE_DAEMON_INSTANCE_ID": instance_id,
            "POTPIE_DAEMON_BEARER_TOKEN": bearer_token,
            **({"CONTEXT_ENGINE_BACKEND": backend} if backend else {}),
        }
        environment = project_child_environment(
            load_cli_runtime_settings(), os.environ, overrides=overrides
        )
        return DaemonLaunchSpec(
            command=(sys.executable, "-m", "potpie.daemon"),
            environment=environment,
            log_path=self.home / "logs" / "potpied.log",
            creationflags=_daemon_creationflags(),
        )

    def _recorded_pid(self) -> int | None:
        return read_daemon_pid(self.home)

    def _has_runtime_records(self) -> bool:
        return any(
            path(self.home).exists()
            for path in (pid_path, discovery_path, credential_path)
        )

    def _cleanup_runtime_records(
        self,
        *,
        expected_instance_id: str | None = None,
        expected_pid: int | None = None,
    ) -> bool:
        ownership = RuntimeOwnershipLock((self.home / RUNTIME_LOCK_FILENAME).resolve())
        acquired = ownership.acquire()
        if isinstance(acquired, Failure):
            return False
        try:
            remove_daemon_runtime_records(
                self.home,
                expected_instance_id=expected_instance_id,
                expected_pid=expected_pid,
            )
        finally:
            ownership.release()
        return True

    def _cleanup_runtime_records_under_lock(
        self,
        *,
        expected_instance_id: str | None,
        expected_pid: int,
    ) -> None:
        ownership = RuntimeOwnershipLock((self.home / RUNTIME_LOCK_FILENAME).resolve())
        acquired = ownership.acquire()
        if isinstance(acquired, Failure):
            self._raise_cleanup_ownership_conflict(expected_pid=expected_pid)
        try:
            remove_daemon_runtime_records(
                self.home,
                expected_instance_id=expected_instance_id,
                expected_pid=expected_pid,
            )
        finally:
            ownership.release()

    def _raise_cleanup_ownership_conflict(self, *, expected_pid: int | None) -> None:
        raise DaemonStopError(
            ResourceLifecycleError(
                code="daemon_cleanup_ownership_conflict",
                message=(
                    "runtime records could not be cleaned without risking an "
                    "active or replacement daemon"
                ),
                details={**({"pid": expected_pid} if expected_pid else {})},
                recommended_next_action=(
                    "retry daemon status after the active boot settles"
                ),
                retry_posture="safe",
            )
        )


def _served_build(status: DaemonStatusResult, compatible: bool) -> dict[str, Any]:
    """Which build is serving, and whether it is this process's.

    The daemon is detached and outlives the install that started it, so after
    an upgrade the CLI is new while the daemon still serves the old code.
    ``stale`` is that comparison. A daemon serving another operation catalog is
    stale whatever its rev says (an editable checkout can change the catalog
    without a commit); otherwise a daemon from before build reporting yields
    nothing to compare and so no keys.
    """
    if status.build is None:
        return {} if compatible else {"stale": True}
    build = {
        "rev": status.build.rev,
        "dirty": status.build.dirty,
        "built_at": status.build.built_at,
    }
    return {
        "version": status.version,
        "build": build,
        "stale": True if not compatible else build_info.build_is_stale(build),
    }


def _legacy_daemon_pid(home: Path) -> int | None:
    """The PID of a live daemon started by potpie 2.0.0, if one is recorded.

    That release wrote a ``discovery.json`` without ``schema_version`` and a
    ``daemon.pid`` readable by others, held no runtime lock, and cannot be
    stopped through today's protocol. Its records are kept and the process
    left alone: only a directly owned child may be signalled (DAEMON-052).
    Where the command line is readable it must name that daemon, so a PID
    reused after a reboot still reads as stale. The daemon answering at this
    home's recorded address must also report that PID, so a 2.0.0 daemon of
    another home that the OS gave the same PID is not taken for this one.
    """

    try:
        document = json.loads((home / "discovery.json").read_text(encoding="utf-8"))
        pid = int((home / "daemon.pid").read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None
    if not isinstance(document, dict) or "schema_version" in document:
        return None
    if not _pid_alive(pid):
        return None
    command = _command_line(pid)
    if command is not None and "host.daemon_main" not in command:
        return None
    return pid if _legacy_daemon_serves(document.get("base_url"), pid) else None


def _legacy_daemon_serves(base_url: object, pid: int) -> bool:
    """Whether the 2.0.0 daemon at ``base_url`` is process ``pid``.

    Its ``/health`` reports its PID without authentication. Nothing listening,
    or another PID answering, means the record is stale. A daemon that accepts
    the connection but does not answer in time still counts, so a busy one is
    named rather than started beside.
    """

    import urllib.error
    import urllib.request
    from urllib.parse import urlsplit

    if not isinstance(base_url, str):
        return False
    url = urlsplit(base_url)
    if url.scheme != "http" or url.hostname not in {"127.0.0.1", "localhost"}:
        return False
    try:
        # No proxy: the address is this machine's loopback.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"http://{url.netloc}/health", timeout=2) as response:
            answered = json.loads(response.read())
    except TimeoutError:
        return True
    except urllib.error.URLError as exc:
        return isinstance(exc.reason, TimeoutError)
    except (OSError, ValueError):
        return False
    return isinstance(answered, dict) and answered.get("pid") == pid


def _command_line(pid: int) -> str | None:
    """The process's command line, or ``None`` where it cannot be read."""

    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
        return raw.replace(b"\0", b" ").decode(errors="replace")
    except OSError:
        pass
    if os.name != "posix":
        return None
    try:
        shown = subprocess.run(  # noqa: S603 - fixed argv, numeric pid
            ["ps", "-o", "command=", "-p", str(pid)],  # noqa: S607
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return shown.stdout.strip() or None


def _legacy_daemon_message(pid: int) -> str:
    return (
        f"a daemon from potpie 2.0.0 (process {pid}) is still running, "
        "and this version cannot stop it"
    )


def _legacy_daemon_error(pid: int) -> ResourceLifecycleError:
    return ResourceLifecycleError(
        code="daemon_legacy_running",
        message=_legacy_daemon_message(pid),
        details={"pid": pid},
        recommended_next_action=(
            f"end process {pid} yourself, then run the command again"
        ),
        retry_posture="safe",
    )


def _daemon_is_older(version: str | None, protocol_max: int | None) -> bool:
    """Whether a daemon comes from an earlier Potpie than this process.

    A protocol below this one's is earlier whatever the version says, which is
    how a 2.0.1 daemon (protocol 2, no version reported) is recognised. Two
    releases compare by their numeric release parts. Equal releases are not
    older: they differ only by a local build, which a person should replace.
    """

    if protocol_max is not None and protocol_max < PROTOCOL_VERSION:
        return True
    theirs = _release(version)
    ours = _release(build_info.distribution_version())
    return theirs is not None and ours is not None and theirs < ours


def _release(version: str | None) -> tuple[int, ...] | None:
    match = re.match(r"\d+(?:\.\d+)*", version or "")
    return tuple(int(part) for part in match.group().split(".")) if match else None


def _daemon_creationflags() -> int:
    """Windows creation flags for the daemon child; POSIX uses a new session."""

    return WINDOWS_DAEMON_CREATIONFLAGS if os.name == "nt" else 0


def _published_endpoint(home: Path, *, instance_id: str) -> RuntimeEndpoint | None:
    """The endpoint one daemon boot published in its discovery record."""

    try:
        discovery = read_daemon_discovery(home)
    except DaemonDiscoveryError:
        return None
    if discovery is None or discovery.instance_id != instance_id:
        return None
    return discovery.endpoint


class _PublishedEndpointObserver:
    """Observe a daemon that binds a loopback TCP port of its own choosing.

    The port exists only once the daemon has bound it, so the endpoint is read
    from the discovery record the daemon writes under its ownership lock, and
    only a record naming this boot counts. Until then nothing can be sent.
    """

    def __init__(
        self,
        *,
        home: Path,
        bearer_token: str,
        expected_instance_id: str,
        poll_interval_s: float = 0.05,
    ) -> None:
        self._home = home
        self._bearer_token = bearer_token
        self._instance_id = expected_instance_id
        self._poll_interval_s = poll_interval_s
        self._observer: DaemonObserver | None = None

    @property
    def instance_id(self) -> str:
        return self._instance_id

    @property
    def catalog_compatible(self) -> bool | None:
        return self._observer.catalog_compatible if self._observer else None

    def _resolved(self) -> DaemonObserver | None:
        if self._observer is None:
            endpoint = _published_endpoint(self._home, instance_id=self._instance_id)
            if endpoint is not None:
                self._observer = DaemonObserver(
                    endpoint=endpoint,
                    bearer_token=self._bearer_token,
                    expected_instance_id=self._instance_id,
                )
        return self._observer

    async def wait_ready(
        self, process: DaemonProcessHandle, *, timeout_s: float
    ) -> Success[None] | Failure[RuntimeBoundaryError]:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_s
        while (observer := self._resolved()) is None:
            if process.returncode is not None or loop.time() >= deadline:
                return Failure(
                    ResourceLifecycleError(
                        code="daemon_exited_before_ready",
                        message="daemon did not publish its endpoint before readiness",
                        details={"exit_code": process.returncode},
                    )
                )
            await asyncio.sleep(self._poll_interval_s)
        return await observer.wait_ready(
            process, timeout_s=max(deadline - loop.time(), self._poll_interval_s)
        )

    async def request_stop(self) -> Success[object] | Failure[RuntimeBoundaryError]:
        observer = self._resolved()
        if observer is None:
            return self._unpublished()
        return await observer.request_stop()

    async def status(self):
        observer = self._resolved()
        if observer is None:
            return self._unpublished()
        return await observer.status()

    async def close(self) -> None:
        if self._observer is not None:
            await self._observer.close()

    @staticmethod
    def _unpublished() -> Failure[RuntimeBoundaryError]:
        return Failure(
            ProtocolTransportError(
                code="daemon_unavailable",
                message="the daemon has not published its endpoint",
                retry_posture="safe",
            )
        )


__all__ = ["Daemon", "DaemonStartError", "DaemonStopError"]
