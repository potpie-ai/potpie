"""Canonical local daemon process launched with ``python -m potpie.daemon``."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import socket
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any
from pathlib import Path

from potpie import build_info
from potpie.setup.data_migrations import DataMigrationError, migrate_home
from potpie.daemon.discovery import (
    canonical_discovery,
    remove_daemon_runtime_records,
    write_daemon_credential,
    write_daemon_discovery,
    write_daemon_pid,
)
from potpie.daemon.http import ui_installed
from potpie.daemon.ledger_sync import DaemonLedgerSync
from potpie.runtime import CanonicalDaemonRuntime, DaemonBuild, RuntimeEndpoint
from potpie.runtime.clients import LocalEngineClient, TypedEngineOperationHandler
from potpie.runtime.composition import LocalRuntimeComposition, build_local_runtime
from potpie.runtime.local_engine import build_local_resource_manager
from potpie.runtime.ownership import RuntimeOwnershipLock
from potpie.runtime.resource_manager import ContextResourceManager, ContextSelector
from potpie.runtime.server import run_foreground
from potpie_context_engine import Failure
from potpie_context_engine.bootstrap.logging_setup import configure_logging

if TYPE_CHECKING:
    import uvicorn

_ENV_ENDPOINT_KIND = "POTPIE_DAEMON_ENDPOINT_KIND"
_ENV_ENDPOINT_ADDRESS = "POTPIE_DAEMON_ENDPOINT_ADDRESS"
_ENV_INSTANCE_ID = "POTPIE_DAEMON_INSTANCE_ID"
_ENV_BEARER_TOKEN = "POTPIE_DAEMON_BEARER_TOKEN"  # noqa: S105 - env key name
_OWNERSHIP_RETRY_S = 1.0

logger = logging.getLogger(__name__)


def main() -> None:
    """Run exactly one canonical daemon instance in the current process."""

    configure_logging()
    from potpie.daemon.telemetry.sentry_runtime import configure_daemon_sentry

    configure_daemon_sentry()
    _configure_daemon_product_analytics()
    try:
        asyncio.run(_run())
    except KeyboardInterrupt:
        pass


def _configure_daemon_product_analytics() -> None:
    try:
        from potpie.cli.telemetry import settings, spool
        from potpie.cli.telemetry.context import bind_daemon_telemetry_context
        from potpie.cli.telemetry.product_analytics import configure_product_analytics

        configure_product_analytics(settings.load_product_analytics_settings())
        # Events are spooled like the CLI's; the daemon has no command exit to
        # ship them at, so each one starts the detached flusher right away.
        spool.launch_after_append()
        bind_daemon_telemetry_context()
    except Exception:  # noqa: BLE001 — analytics must never block daemon start
        return


async def _run() -> None:
    home = Path(_required_env("CONTEXT_ENGINE_HOME")).resolve()
    instance_id = _required_env(_ENV_INSTANCE_ID)
    endpoint = _endpoint_from_environment()
    bearer_token = _consume_required_env(_ENV_BEARER_TOKEN)
    # Read at boot: an editable install reads its stamp from git, and the
    # checkout may move on while this process keeps serving the code it
    # started with.
    stamp = build_info.build_stamp()

    # Before anything opens a store. A failure has restored the home and is
    # logged; the daemon then exits instead of serving data it cannot read.
    try:
        await asyncio.to_thread(migrate_home, home)
    except DataMigrationError as exc:
        logger.error("cannot start: %s", exc)
        raise SystemExit(1) from exc

    # Ownership comes first. A boot that loses the race to another daemon must
    # not open the graph, start the drain or bind a port: it would stop
    # embedded servers and remove a socket the winner is using as it exits.
    ownership = await _acquire_ownership(home / "daemon.runtime.lock")
    try:
        await _serve(
            home=home,
            ownership=ownership,
            instance_id=instance_id,
            endpoint=endpoint,
            bearer_token=bearer_token,
            stamp=stamp,
        )
    finally:
        ownership.release()


async def _acquire_ownership(path: Path) -> RuntimeOwnershipLock:
    """Take the runtime lock, allowing for a CLI that holds it briefly.

    ``potpie daemon status`` takes the lock for a moment to tell stale records
    from a live daemon's, so a free lock can read as held just as this boot
    tries it. Another daemon holds it for good, and this boot then gives up.
    """
    ownership = RuntimeOwnershipLock(path)
    deadline = asyncio.get_running_loop().time() + _OWNERSHIP_RETRY_S
    while True:
        acquired = ownership.acquire()
        if not isinstance(acquired, Failure):
            return ownership
        if asyncio.get_running_loop().time() >= deadline:
            raise RuntimeError(acquired.error.code)
        await asyncio.sleep(0.05)


async def _serve(
    *,
    home: Path,
    ownership: RuntimeOwnershipLock,
    instance_id: str,
    endpoint: RuntimeEndpoint | None,
    bearer_token: str,
    stamp: dict[str, Any],
) -> None:
    # Both ports are bound here and served as bound, and the CLI learns them
    # from what this daemon reports. A port the CLI probed free and passed in
    # could be taken by another program before this process bound it. Without
    # the ``ui`` extra there is no explorer to serve, and the daemon reports
    # ``ui_url="none"`` so ``potpie ui`` can say how to install it.
    ui_socket = _bind_loopback() if ui_installed() else None
    ui_url = f"http://127.0.0.1:{ui_socket.getsockname()[1]}" if ui_socket else "none"
    endpoint_socket: socket.socket | None = None
    if endpoint is None:
        endpoint_socket = _bind_loopback()
        endpoint = RuntimeEndpoint(
            kind="tcp", address="127.0.0.1", port=endpoint_socket.getsockname()[1]
        )
    composition = build_local_runtime()
    # The daemon serves engine operations for its whole life, so it owns the
    # resource-index drain: pending embeddings from earlier imports resume here.
    composition.start_background_work()
    resource_manager = build_local_resource_manager(composition.engine)
    ui_server = ui_task = None
    if ui_socket is not None:
        ui_server = _build_ui_server(
            composition=composition,
            bearer_token=bearer_token,
            resource_manager=resource_manager,
        )
        ui_task = asyncio.create_task(ui_server.serve(sockets=[ui_socket]))
    sync = DaemonLedgerSync(
        home, _local_engine_client(composition, resource_manager, "ledger_sync")
    )
    close_resources = _then_stop_embedded_graph_servers(
        _then_close_composition(resource_manager.shutdown, composition)
    )

    async def stop_ui() -> None:
        if ui_server is None or ui_task is None:
            return
        ui_server.should_exit = True
        with contextlib.suppress(Exception):
            await ui_task

    async def shutdown_resources():
        # The explorer reads the same engine, so it stops (finishing the
        # requests it is serving) before anything it reads is closed.
        await stop_ui()
        await sync.stop()
        return await close_resources()

    def publish_runtime_records(_ownership: RuntimeOwnershipLock) -> None:
        # Written by the daemon under its own lock, not by the CLI after
        # readiness, so a daemon whose starting command was interrupted can
        # still be found, queried and stopped.
        pid = os.getpid()
        write_daemon_credential(home, bearer_token)
        write_daemon_discovery(
            home,
            canonical_discovery(
                home=home, instance_id=instance_id, pid=pid, endpoint=endpoint
            ),
        )
        write_daemon_pid(home, pid)

    runtime = CanonicalDaemonRuntime(
        endpoint=endpoint,
        bearer_token=bearer_token,
        operation_handler=TypedEngineOperationHandler(
            resource_manager,
            coordinator=composition.coordinator,
            context_free_handler=composition.graph_metadata,
        ),
        ownership=ownership,
        instance_id=instance_id,
        shutdown_resources=shutdown_resources,
        after_ownership_acquired=publish_runtime_records,
        before_ownership_release=lambda _ownership: remove_daemon_runtime_records(
            home,
            expected_instance_id=instance_id,
            expected_pid=os.getpid(),
        ),
        backend_profile=str(composition.root.backend.profile),
        ui_url=ui_url,
        version=build_info.distribution_version(),
        build=DaemonBuild(
            rev=stamp.get("rev"),
            dirty=stamp.get("dirty"),
            built_at=stamp.get("built_at"),
        ),
        coordinator=composition.coordinator,
        listen_socket=endpoint_socket,
    )
    try:
        if ui_server is not None and ui_task is not None:
            await _wait_for_ui_start(ui_server, ui_task)
        await runtime.start()
        sync.start()
        await run_foreground(runtime)
    finally:
        await stop_ui()
        with contextlib.suppress(Exception):
            await runtime.stop()


def _then_close_composition(
    release_resources: Callable[[], Awaitable[object]],
    composition: LocalRuntimeComposition,
) -> Callable[[], Awaitable[object]]:
    """Release the engine leases, then stop the drain and close the index.

    After the leases, so no operation is mid-write when the index database
    closes; the drain finishes its current batch or leaves it pending.
    """

    async def shutdown() -> object:
        try:
            return await release_resources()
        finally:
            try:
                await asyncio.to_thread(composition.close)
            except Exception:  # noqa: BLE001 - shutdown must not be what fails
                logger.debug("runtime composition close failed", exc_info=True)

    return shutdown


def _then_stop_embedded_graph_servers(
    release_resources: Callable[[], Awaitable[object]],
) -> Callable[[], Awaitable[object]]:
    """Release the engine resources, then the embedded graph server under them.

    The ``falkordb_lite`` server is a separate, daemonized process; nothing else
    stops it when the daemon exits, so without this every ``potpie daemon
    stop`` strands a ``redis-server`` holding the db file open until the
    machine reboots. It runs inside the runtime's resource shutdown, before the
    ownership lock is released, so a daemon started right after this one can
    never attach to a server that is about to be stopped.
    """

    async def shutdown() -> object:
        try:
            return await release_resources()
        finally:
            await asyncio.to_thread(_stop_embedded_graph_servers)

    return shutdown


def _stop_embedded_graph_servers() -> None:
    """Stop the embedded graph servers this process started; never raise.

    Shutdown must not be the reason a stop fails, so the import is local and
    every failure is logged rather than propagated.
    """
    try:
        from potpie_context_engine.adapters.outbound.graph.falkordb_writer import (
            shutdown_embedded_servers,
        )

        stopped = shutdown_embedded_servers()
        if stopped:
            logger.info("stopped %d embedded graph server(s)", stopped)
    except Exception:  # noqa: BLE001
        logger.debug("embedded graph server shutdown failed", exc_info=True)


def _build_ui_server(
    *,
    composition: LocalRuntimeComposition,
    bearer_token: str,
    resource_manager: ContextResourceManager,
) -> uvicorn.Server:
    # Imported here: both come from the ``ui`` extra, which _serve checked.
    import uvicorn

    from potpie.daemon.http.ui import build_ui_app

    # The explorer takes the same per-boot secret as the typed endpoint: the
    # CLI reads it from the owner-only credential file and spends it on a
    # single-use browser handoff, so no second secret store is needed.
    app = build_ui_app(
        pots=composition.root.pots,
        graph=composition.engine.graph,
        backend=composition.engine.backend,
        bearer_token=bearer_token,
        engine_client=_local_engine_client(composition, resource_manager, "daemon_ui"),
    )
    # Served on a socket the daemon already bound, so no host or port here.
    config = uvicorn.Config(
        app,
        log_level="info",
        access_log=False,
    )
    server = uvicorn.Server(config)
    server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
    return server


def _local_engine_client(
    composition: LocalRuntimeComposition,
    resource_manager: ContextResourceManager,
    caller: str,
) -> Callable[[str], LocalEngineClient]:
    """Typed local clients on the daemon's own manager and locks.

    The explorer's commit routes send the same typed operations the CLI does,
    so selection, archived-pot refusal and operation locking are shared with
    every daemon request rather than reimplemented for the browser.
    """

    def build(pot_id: str) -> LocalEngineClient:
        return LocalEngineClient(
            selector=ContextSelector(kind="explicit", value=pot_id),
            authentication={"kind": caller},
            resource_manager=resource_manager,
            coordinator=composition.coordinator,
            context_free_handler=composition.graph_metadata,
        )

    return build


async def _wait_for_ui_start(
    server: uvicorn.Server,
    task: asyncio.Task[None],
) -> None:
    while not server.started:
        if task.done():
            await task
            raise RuntimeError("daemon UI server exited before readiness")
        await asyncio.sleep(0.01)


def _endpoint_from_environment() -> RuntimeEndpoint | None:
    """The socket path to serve, or ``None`` for a loopback TCP port."""

    kind = _required_env(_ENV_ENDPOINT_KIND)
    if kind == "uds":
        return RuntimeEndpoint(kind="uds", address=_required_env(_ENV_ENDPOINT_ADDRESS))
    if kind == "tcp":
        return None
    raise RuntimeError("unsupported daemon endpoint kind")


def _bind_loopback() -> socket.socket:
    """A loopback TCP socket on a port the OS picks, bound and kept open."""

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", 0))
    except OSError:
        sock.close()
        raise
    return sock


def _required_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"required daemon environment is missing: {name}")
    return value


def _consume_required_env(name: str) -> str:
    value = os.environ.pop(name, "").strip()
    if not value:
        raise RuntimeError(f"required daemon environment is missing: {name}")
    return value


if __name__ == "__main__":
    main()


__all__ = ["main"]
