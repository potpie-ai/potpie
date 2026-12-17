"""FalkorDB :class:`GraphWriterPort` adapter (lightweight local backend).

Position-B substrate with five write verbs. The mutation Cypher (`MERGE` /
`ON CREATE SET randomUUID()` / `timestamp()` / dynamic `SET e:Label`) runs
as written on FalkorDB (verified by the Phase-0 spike), so this adapter **reuses** ``cypher.py``'s async mutation functions
through a thin async-driver shim over the synchronous ``falkordb`` client —
rather than duplicating the bitemporal / supersession logic.

Only three things are FalkorDB-specific and live here:

1. the async shim (``_FalkorAsyncDriver``) over ``falkordb``'s sync client;
2. ``ensure_indexes`` — FalkorDB rejects named indexes and ``IF NOT EXISTS``,
   so it uses the unnamed ``CREATE INDEX FOR ... ON (...)`` form, best-effort;
3. ``reset_pot`` — FalkorDB has no ``CALL {} IN TRANSACTIONS``, so it deletes
   in a client-side batched loop scoped to ``group_id``.

The default local backend is **FalkorDBLite** — an embedded Redis (via
``redislite``) backed by a local file, so ``pip install`` is enough (no server
or Docker). Server/container mode (``falkordb_url`` over a redis URL) is kept
as a deferred profile and requires the optional ``falkordb`` client.
"""

from __future__ import annotations

import asyncio
import atexit
import json
import logging
import os
import platform
import time
from collections.abc import Callable, Coroutine, Iterable
from typing import Any, TypeVar

from potpie_context_engine.core.definition import (
    DEFAULT_GRAPH_DEFINITION,
    GraphDefinition,
)
from potpie_context_engine.core.errors import (
    CapabilityNotImplemented,
    GraphSubstrateUnavailable,
)
from potpie_context_engine.core.graph_mutations import (
    EdgeDelete,
    EdgeUpsert,
    EntityUpsert,
    InvalidationOp,
    ProvenanceRef,
)
from potpie_context_engine.core.claim_codec import row_from_record
from potpie_context_engine.core.ports.claim_query import ClaimRow

from potpie_context_engine.adapters.outbound.graph.cypher import (
    _require_valid_pot_id,
    apply_invalidations_async,
    delete_edges_async,
    upsert_edges_async,
    upsert_entities_async,
)
from potpie_context_engine.adapters.outbound.graph.writer_port import GraphWriterPort
from potpie_context_engine.adapters.outbound.graph.falkordb_pots import (
    NO_GRAPH,
    FalkorDBGraphProvider,
    ensure_pot_indexes,
    read_query,
)
from potpie_context_engine.adapters.outbound.graph.falkordb_native import (
    validate_falkordb_lite_binaries,
    validate_falkordb_lite_installation,
)

from potpie_context_engine.domain.ports.settings import ContextEngineSettingsPort

logger = logging.getLogger(__name__)

# Redis names the multi-part AOF's index file; its presence — not the
# directory's — is what marks a usable AOF (see ``_aof_is_ready``).
_AOF_DIRNAME = "appendonlydir"
_AOF_MANIFEST = "appendonly.aof.manifest"

# A rewrite takes about 1.6 s per million claims. It is waited for however long
# it runs while it makes progress; this is only how often a long one is logged.
_AOF_PROGRESS_LOG_S = 30.0
# How long a running rewrite may write nothing before it counts as stuck. Its
# temp file grows by tens of megabytes a second while it works.
_AOF_STALL_S = 60.0
_AOF_POLL_S = 0.05
# How long the server may report no rewrite at all, finished or running, before
# the migration counts as stopped.
_AOF_IDLE_S = 1.0

# ``redislite`` writes this handshake file beside the db so a second process
# attaches to the running server instead of spawning its own, and removes it
# when the owning process exits cleanly. Left behind, it is a record of a server
# that died without saving — see ``_died_without_saving``.
_SETTINGS_SUFFIX = ".settings"
# A clean exit stops the server, then deletes its pidfile, then the settings
# file, so for a moment a server that saved looks like one that died. A crash
# leaves the file for good; a clean exit removes it well within this.
_CLEAN_EXIT_WAIT_S = 10.0
_CLEAN_EXIT_POLL_S = 0.1

# Clients this process holds on embedded servers, by db path, whether it spawned
# the server or attached to one another process started. Kept because
# ``redislite`` will not reliably stop the server for us: its atexit hook shuts
# it down only when it sees at most one connection, and any process that has
# issued concurrent queries — every daemon — has a larger pool by then and
# leaks the server instead. See ``shutdown_embedded_servers`` for who stops it.
_OPEN_SERVERS: dict[str, list[Any]] = {}

_T = TypeVar("_T")

# reset_pot batch size for the client-side delete loop.
_RESET_BATCH = 500


def _records_from_result(result: Any) -> list[dict[str, Any]]:
    """Map a FalkorDB ``QueryResult`` to record dicts keyed by column.

    ``header`` is ``[[type_code, name], ...]`` and ``result_set`` is a list of
    rows; we key each row by its column alias so ``cypher.py`` can do
    ``rec["props"]`` / ``rec["cnt"]`` unchanged.
    """
    header = getattr(result, "header", None) or []
    names = [h[1] if isinstance(h, (list, tuple)) and len(h) > 1 else h for h in header]
    rows = getattr(result, "result_set", None) or []
    return [dict(zip(names, row)) for row in rows]


class _FalkorAsyncResult:
    def __init__(self, records: list[dict[str, Any]]) -> None:
        self._records = records

    async def single(self) -> dict[str, Any] | None:
        return self._records[0] if self._records else None

    async def __aiter__(self):
        for record in self._records:
            yield record

    async def consume(self) -> None:
        return None


class _FalkorAsyncSession:
    """Async-shaped session over the sync ``falkordb`` graph handle.

    Provides the async session API that ``cypher.py`` uses:
    ``async with``, ``await run(...)`` → result with ``await single()`` /
    ``await consume()``.
    """

    def __init__(self, graph: Any) -> None:
        self._graph = graph

    async def __aenter__(self) -> _FalkorAsyncSession:
        return self

    async def __aexit__(self, *exc: object) -> bool:
        return False

    async def run(self, cypher: str, **params: Any) -> _FalkorAsyncResult:
        # Falkor's vector storage type is an encoding concern of this binding.
        # Keep it on the same exact physical claim write as the scalar fields.
        props = params.get("props")
        if isinstance(props, dict) and props.get("fact_embedding") is not None:
            props = dict(props)
            params["embedding"] = props.pop("fact_embedding")
            params["props"] = props
            cypher = cypher.replace(
                "SET r += $props",
                "SET r += $props SET r.fact_embedding=vecf32($embedding)",
            )

        def _run() -> list[dict[str, Any]]:
            pot_id = params.get("group_id") or params.get("gid") or params.get("pot_id")
            guarded = cypher
            if pot_id:
                from potpie_context_engine.core.graph_journal import JournalError

                from .falkordb_journal import _state

                if _state(self._graph, pot_id) is not None:
                    raise JournalError(
                        "legacy direct writer is unsupported on a journal-enabled pot"
                    )
                params["journal_pot"] = pot_id
                guarded = (
                    "OPTIONAL MATCH (journal_revision:PotpieRevision {pot_id:$journal_pot}) "
                    # This writer stores no exact-text tokens, which a pot's
                    # token index must have for every claim.
                    "WITH journal_revision WHERE journal_revision IS NULL OR "
                    "(journal_revision.journal IS NULL "
                    "AND journal_revision.exact_text_tokens IS NULL) " + cypher
                )
            result = self._graph.query(guarded, params=params or None)
            records = _records_from_result(result)
            if pot_id and not records:
                from .falkordb_text_tokens import text_tokens_state

                if _state(self._graph, pot_id) is not None:
                    raise JournalError(
                        "journal activation fenced the legacy direct writer"
                    )
                if text_tokens_state(self._graph, pot_id) is not None:
                    raise JournalError(
                        "legacy direct writer is unsupported on a pot with an "
                        "exact-text token index"
                    )
            return records

        records = await asyncio.to_thread(_run)
        return _FalkorAsyncResult(records)


class _FalkorAsyncDriver:
    def __init__(self, graph: Any) -> None:
        self._graph = graph

    def session(self) -> _FalkorAsyncSession:
        return _FalkorAsyncSession(self._graph)

    async def close(self) -> None:
        return None


def build_falkordb_graph(settings: ContextEngineSettingsPort) -> Any:
    """Open the graph named in settings, with no pot scope.

    Pots live in their own graphs (see ``falkordb_pots``); this handle is the
    graph that held every pot before that, kept for adopting its pots.
    """
    return build_falkordb_database(settings).select_graph(
        settings.falkordb_graph_name()
    )


def build_falkordb_database(settings: ContextEngineSettingsPort) -> Any:
    """Connect to FalkorDB from settings.

    Default (``lite``) → embedded FalkorDBLite via ``redislite``, backed by a
    local file: no server, no Docker. ``server`` mode → connect to a running
    FalkorDB over a redis URL (deferred profile; needs the optional
    ``falkordb`` client). Both expose ``select_graph(name)``, whose handles
    share the ``graph.query(...)`` → ``result.header`` / ``result.result_set``
    surface this adapter relies on.
    """
    if settings.falkordb_mode() == "server":
        url = settings.falkordb_url()
        if not url:
            raise RuntimeError(
                "falkordb server mode requires a URL — set FALKORDB_URL "
                "(or CONTEXT_ENGINE_FALKORDB_URL), or use the default lite mode"
            )
        from falkordb import FalkorDB

        return FalkorDB.from_url(url)
    # Lite (default): embedded FalkorDBLite over a local file — no server.
    validate_falkordb_lite_installation()
    try:
        from redislite.falkordb_client import FalkorDB as LiteFalkorDB
    except ModuleNotFoundError as exc:
        # Matched on the module name only: any other import failure inside the
        # driver is a bug, and packaging advice would hide it.
        if exc.name not in {"redislite", "redislite.falkordb_client"}:
            raise
        raise CapabilityNotImplemented(
            "graph.falkordb_lite.embedded_store",
            detail=(
                "the falkordb_lite backend needs FalkorDBLite (the 'redislite' "
                "module), which this installation does not have"
            ),
            recommended_next_action=_local_extra_next_action(),
        ) from exc

    validate_falkordb_lite_binaries()
    path = settings.falkordb_lite_path()
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    _refuse_untrustworthy_state(path)
    db = LiteFalkorDB(path, serverconfig=_lite_server_config(path))
    _ensure_lite_durability(db, path)
    _stop_lite_query_log(db)
    _remember_open_server(db, path)
    return db


def _settings_file(path: str) -> str:
    return path + _SETTINGS_SUFFIX


def _pid_is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        # Alive, owned by somebody else.
        return True
    return True


def _died_without_saving(path: str) -> bool:
    """Did the last embedded server for this db die ungracefully?

    ``redislite`` removes its settings file as part of the shutdown its owning
    process runs at exit, so the file surviving with a dead pid behind it is an
    exact record of a server that was killed — OOM, ``kill -9``, a container
    stop, a laptop that slept and never came back. A missing file, or a live
    pid, means there is nothing to worry about.

    Deliberately conservative: an unreadable or malformed settings file counts
    as unclean, because the alternative is guessing in the direction that loses
    data quietly.
    """
    settings_file = _settings_file(path)
    if not os.path.isfile(settings_file):
        return False
    try:
        with open(settings_file) as handle:
            settings = json.load(handle)
        pidfile = settings["pidfile"]
        with open(pidfile) as handle:
            pid = int(handle.read().strip())
    except (OSError, ValueError, KeyError, TypeError):
        return True
    return not _pid_is_alive(pid)


def embedded_server_is_running(path: str) -> bool:
    """Is a live embedded server, started by any process, serving this db?"""
    return os.path.isfile(_settings_file(path)) and not _died_without_saving(path)


def wait_for_clean_exit(path: str) -> bool:
    """Let the last server for this db finish a clean exit; return whether it did.

    The process that owned the server may still be cleaning up: an older daemon
    stops its server at interpreter exit, after it has released the daemon
    lock, so the next start can look between the server stopping and its
    settings file going away. False means the server died without saving.
    """
    deadline = time.monotonic() + _CLEAN_EXIT_WAIT_S
    while _died_without_saving(path):
        if time.monotonic() >= deadline:
            return False
        time.sleep(_CLEAN_EXIT_POLL_S)
    return True


def _refuse_untrustworthy_state(path: str) -> None:
    """Do not open a graph that may silently be missing its most recent writes.

    After an ungraceful death the next process attaches to nothing, spawns a
    fresh server, and loads whatever is on disk. With AOF that is everything.
    Without it — a db whose first-run migration never completed — the newest
    snapshot can predate committed writes, and the read that follows returns
    ``ok: true`` over a partial graph. That is strictly worse than an error: a
    memory product answering confidently from a dataset it cannot vouch for
    teaches the agent to trust an answer that is wrong.

    So: refuse, and name the recovery. Deleting the settings file is the
    acknowledgement — it is the record of the crash, and removing it says the
    operator accepts continuing from the last snapshot.
    """
    if _aof_is_ready(path) or wait_for_clean_exit(path):
        return
    raise GraphSubstrateUnavailable(
        f"the embedded graph server for {path} shut down without saving, and no "
        "crash-durable AOF was active at the time — the data on disk may be "
        "missing writes that were reported as committed, so this graph cannot "
        "be served as complete",
        recommended_next_action=(
            f"to continue from the last snapshot, accepting any writes lost in "
            f"the crash, delete {_settings_file(path)} and re-run"
        ),
    )


def _remember_open_server(db: Any, path: str) -> None:
    """Record a client this process holds on an embedded server.

    Spawned and attached servers alike. The process that spawned a server is
    not necessarily its last user: ``potpie setup`` provisions the graph,
    starting the server, and exits while the daemon it launched is attached to
    it. That daemon then has to be the one that stops it when it shuts down.

    The atexit hook covers every process, not just the daemon. Any process that
    runs two queries concurrently — the writer dispatches through
    ``asyncio.to_thread`` — ends up with a multi-connection pool, which is the
    exact condition under which ``redislite`` declines to stop the server.
    Without this, a CLI run against a scratch home leaves a server behind as
    reliably as the daemon does.
    """
    conn = getattr(db, "connection", None)
    if conn is None:
        return
    if not _OPEN_SERVERS:
        atexit.register(shutdown_embedded_servers)
    _OPEN_SERVERS.setdefault(path, []).append(conn)


def shutdown_embedded_servers() -> int:
    """Let go of this process's embedded servers; stop the ones nobody else uses.

    Called on daemon shutdown and at exit. A server is stopped only when no
    other process is connected to it. Stopping it while another process is
    attached, such as the daemon ``potpie setup`` just launched, leaves that
    process answering every request with a connection error until it restarts.
    The last process to let go stops it, so ``potpie daemon stop`` does not
    leave a ``redis-server`` holding the db file until the machine reboots.

    Returns how many servers were stopped. Best-effort and idempotent: a server
    that is already gone is not an error.
    """
    stopped = 0
    for path, clients in list(_OPEN_SERVERS.items()):
        _OPEN_SERVERS.pop(path, None)
        try:
            if _stop_if_unused(path, clients):
                stopped += 1
        except Exception as exc:  # noqa: BLE001 - shutdown must not raise
            logger.debug("falkordb_lite: server at %s did not stop (%s)", path, exc)
    return stopped


def stop_orphaned_embedded_server(path: str) -> bool:
    """Stop the embedded server for this db if no process is connected to it.

    Releases up to 2.0.0 leave the server running after their daemon exits,
    with nobody attached; it then holds the db until the machine reboots.
    Stopping it saves first, as ``potpie daemon stop`` does today. A server
    some process is still connected to is left alone.

    Returns whether no live server serves the db afterwards.
    """
    if not embedded_server_is_running(path):
        return True
    socket = _active_socket(path)
    if not socket:
        return False
    import redis

    conn = redis.Redis(unix_socket_path=socket)
    _without_retries(conn)
    try:
        if len(conn.client_list()) > 1:
            return False
        conn.shutdown(save=True, now=True, force=True)
    except redis.RedisError as exc:
        logger.debug(
            "falkordb_lite: orphaned server at %s did not stop (%s)", path, exc
        )
        return False
    finally:
        conn.connection_pool.disconnect()
    _forget_stopped_server(path, socket)
    return not embedded_server_is_running(path)


def _stop_if_unused(path: str, clients: list[Any]) -> bool:
    """Close this process's connections, then stop the server if none remain.

    ``CLIENT LIST`` cannot tell processes apart, so this process's own pools
    are closed first; after that, any client besides the one asking belongs to
    someone else.
    """
    for conn in clients:
        _without_retries(conn)
        conn.connection_pool.disconnect()
    probe = clients[-1]
    if len(probe.client_list()) > 1:
        probe.connection_pool.disconnect()
        return False
    probe.shutdown(save=True, now=True, force=True)
    _forget_stopped_server(path, getattr(probe, "socket_file", None))
    return True


def _forget_stopped_server(path: str, socket: str | None) -> None:
    """Remove the handshake file of a server this process stopped cleanly.

    ``redislite`` removes it only when its own exit hook does the stopping, and
    only in the process that started the server. Left behind, it reads as a
    server that died without saving (see ``_died_without_saving``), so a db
    whose AOF is not complete yet would be refused after a clean stop. Only
    removed while it still names the server just stopped, so a server another
    process has started since keeps its record.
    """
    if socket and _active_socket(path) == socket:
        try:
            os.remove(_settings_file(path))
        except OSError:
            pass


def _without_retries(conn: Any) -> None:
    """Make a client fail at once on a connection error instead of backing off.

    redis-py retries a connection error three times with exponential backoff,
    seconds apart. The server answers ``SHUTDOWN`` by closing the connection,
    the expected outcome, and redis-py accepts it only after those retries, so a
    plain ``shutdown()`` takes up to about ten seconds: long enough for
    ``potpie daemon stop`` to give up on the daemon. On a local socket a retry
    cannot help, so the shutdown path turns them off.
    """
    from redis.backoff import NoBackoff
    from redis.retry import Retry

    conn.set_retry(Retry(NoBackoff(), 0))


def _active_socket(path: str) -> str | None:
    """The unix socket of the server currently serving this db, if any."""
    try:
        with open(_settings_file(path)) as handle:
            return json.load(handle).get("unixsocket")
    except (OSError, ValueError, AttributeError):
        return None


def embedded_server_report(path: str) -> dict[str, Any]:
    """Which embedded graph servers are running, and which nobody owns.

    Every ``redislite`` server is daemonized, so it survives the process that
    started it — six were found running on one laptop, the oldest 15 days old,
    two of them against home directories that no longer existed. Each holds
    memory and a db file open forever.

    This *reports*; it does not kill. A server on another db path may belong to
    a different Potpie home, another checkout, or another user, and there is no
    way from here to tell a leak from somebody's live daemon. Stopping the ones
    this process uses is :func:`shutdown_embedded_servers`' job, when it lets
    go of them and can see who else is connected.
    """
    report: dict[str, Any] = {"running": 0, "for_this_graph": 0, "unattributed": []}
    try:
        import psutil
    except ImportError:  # pragma: no cover - psutil ships with redislite
        report["detail"] = "psutil unavailable; cannot enumerate embedded servers"
        return report

    ours = _active_socket(path)
    for proc in psutil.process_iter(["pid", "name", "cmdline", "create_time"]):
        try:
            name = proc.info.get("name") or ""
            if "redis-server" not in name:
                continue
            cmdline = " ".join(proc.info.get("cmdline") or [])
            if "redislite" not in cmdline:
                continue
            report["running"] += 1
            if ours and ours in cmdline:
                report["for_this_graph"] += 1
                continue
            report["unattributed"].append(
                {
                    "pid": proc.info.get("pid"),
                    "started_at": proc.info.get("create_time"),
                }
            )
        except Exception:  # noqa: BLE001 - a process can exit mid-iteration
            continue
    if report["unattributed"]:
        report["detail"] = (
            f"{len(report['unattributed'])} embedded graph server(s) are running "
            "that this graph does not use; they may belong to another Potpie "
            "home, or be leftovers from processes that have exited"
        )
    return report


def _aof_dir(path: str) -> str:
    """Where Redis keeps the multi-part AOF — beside the db file, per its ``dir``."""
    return os.path.join(os.path.dirname(path) or ".", _AOF_DIRNAME)


def _aof_is_ready(path: str) -> bool:
    """True when a *complete* AOF exists for this db file.

    Deliberately tests the manifest rather than the directory. ``CONFIG SET
    appendonly yes`` creates the directory immediately and writes
    ``temp-appendonly.aof.incr`` while the rewrite runs in the background; a
    process that exits in that window leaves a directory holding only that temp
    file. Treating the directory as proof of an AOF would then make the next
    startup load an empty AOF *over* a perfectly good RDB — silently discarding
    the pot. The manifest only appears once the rewrite has completed, so an
    interrupted migration correctly falls back to the RDB and retries.
    """
    return os.path.isfile(os.path.join(_aof_dir(path), _AOF_MANIFEST))


def _lite_server_config(path: str) -> dict[str, str]:
    """Server config for the embedded instance, conditional on a complete AOF.

    Enabling ``appendonly`` at *startup* makes the AOF authoritative, and Redis
    treats a missing AOF as an empty dataset — so passing it on a db that only
    has an RDB silently discards every existing claim. The AOF is therefore
    only requested once one is known-complete; the first run migrates at
    runtime in :func:`_ensure_lite_durability`, rewriting from the loaded RDB.
    """
    if _aof_is_ready(path):
        return {"appendonly": "yes", "appendfsync": "always"}
    return {}


def _ensure_lite_durability(db: Any, path: str) -> None:
    """Turn on AOF for an embedded instance that does not have a complete one.

    Without this the lite profile persists **only** on a clean shutdown:
    ``redislite`` saves the RDB when the owning process exits, and the RDB rule
    (``save 900 1``) is the sole other trigger, so an ungraceful death — OOM,
    laptop sleep, SIGKILL — loses every write since the last save. Enabling AOF
    here rather than in the startup config is what makes the upgrade
    non-destructive: the RDB has already been loaded into memory, and
    ``CONFIG SET appendonly yes`` rewrites the AOF from that, so existing pots
    carry forward.

    The wait is load-bearing, not politeness. The rewrite is asynchronous, and
    a process that returns before it finishes can write claims and exit with
    the AOF still a temp file — the writes reach neither a finished AOF nor
    (on a crash) the RDB. Blocking until the manifest lands is what makes the
    first run after the upgrade as durable as every run after it.

    ``appendfsync always`` rather than ``everysec`` because Potpie writes a
    handful of claims per interaction — the per-write fsync is affordable at
    that volume, and it makes "committed" mean durable.

    So the wait has no deadline while the rewrite makes progress: giving up on
    a healthy rewrite would acknowledge writes a crash then loses. It ends when
    the rewrite fails, stops without a manifest, or writes nothing for
    ``_AOF_STALL_S`` (a stuck disk), so a hung rewrite cannot hang the open.

    Best-effort: a store that will not take the setting, or whose rewrite
    fails, is still usable exactly as it was before, so this warns rather than
    failing startup.
    """
    if _aof_is_ready(path):
        return
    try:
        conn = db.connection
        conn.config_set("appendfsync", "always")
        conn.config_set("appendonly", "yes")
        started = time.monotonic()
        next_log = started + _AOF_PROGRESS_LOG_S
        idle_since: float | None = None
        progress: tuple[int, int] | None = None
        progressed_at = started
        while True:
            info = conn.info("persistence")
            rewriting = info.get("aof_rewrite_in_progress") or info.get(
                "aof_rewrite_scheduled"
            )
            if not rewriting and _aof_is_ready(path):
                return
            # A failed rewrite is retried with a growing backoff, which can
            # outlast any reasonable wait, so the first failure ends it. The
            # status stays "err" while a retry runs, so a retry already under
            # way is still waited for.
            if info.get("aof_last_bgrewrite_status") == "err" and not info.get(
                "aof_rewrite_in_progress"
            ):
                reason = "failed"
                break
            now = time.monotonic()
            # Redis's own progress counters count keys, and a graph is one
            # key, so they sit at zero until the end. The temp file grows.
            seen = (_rewrite_bytes_written(path), int(bool(rewriting)))
            if seen != progress:
                progress, progressed_at = seen, now
            elif rewriting and now - progressed_at >= _AOF_STALL_S:
                reason = f"wrote nothing for {_AOF_STALL_S:.0f}s"
                break
            if rewriting:
                idle_since = None
            elif idle_since is None:
                idle_since = now
            elif now - idle_since >= _AOF_IDLE_S:
                reason = "stopped without finishing"
                break
            if now >= next_log:
                logger.warning(
                    "falkordb_lite: still turning on crash-safe writes at %s "
                    "after %.0fs; the graph opens once the rewrite finishes",
                    _aof_dir(path),
                    now - started,
                )
                next_log = now + _AOF_PROGRESS_LOG_S
            time.sleep(_AOF_POLL_S)
        logger.warning(
            "falkordb_lite: AOF rewrite at %s %s; the graph persists only on "
            "clean shutdown until it succeeds",
            _aof_dir(path),
            reason,
        )
    except Exception as exc:  # noqa: BLE001 - degrade, never block startup
        logger.warning(
            "falkordb_lite: could not enable AOF durability at %s (%s); "
            "the graph persists only on clean shutdown until this succeeds",
            _aof_dir(path),
            exc,
        )


def _rewrite_bytes_written(path: str) -> int:
    """Bytes the rewrite child has written to its temp files so far.

    Only ``temp-rewriteaof-*``: writes made meanwhile land in the incremental
    AOF, and counting them would keep a stalled rewrite looking busy.
    """
    total = 0
    for directory in (os.path.dirname(path) or ".", _aof_dir(path)):
        try:
            entries = list(os.scandir(directory))
        except OSError:
            continue
        for entry in entries:
            if entry.name.startswith("temp-rewriteaof-"):
                try:
                    total += entry.stat().st_size
                except OSError:
                    continue  # renamed as the rewrite finished
    return total


def _stop_lite_query_log(db: Any) -> None:
    """Stop the embedded server from keeping a copy of every query it runs.

    FalkorDB appends each query, with its parameters, to a ``telemetry{<graph>}``
    Redis stream of up to 1,000 entries per graph. Nothing reads it on a server
    Potpie starts for itself, it repeats the facts being written, and with a
    graph per pot it holds close to a megabyte for every pot. Which of the two
    settings stops it depends on the FalkorDB version, so both are set.

    Best-effort: a module that refuses either setting works as it did before.
    """
    for setting, value in (("CMD_INFO", "no"), ("MAX_INFO_QUERIES", 0)):
        try:
            db.connection.execute_command("GRAPH.CONFIG", "SET", setting, value)
        except Exception as exc:  # noqa: BLE001 - an optimisation, never fatal
            logger.debug("falkordb_lite: could not set %s (%s)", setting, exc)


def _local_extra_next_action(
    system: str | None = None, machine: str | None = None
) -> str:
    """The repair for a missing FalkorDBLite, which depends on the platform.

    The ``local`` extra skips FalkorDBLite on Windows and Intel macOS because
    no build of it exists there, so telling those users to install that extra
    sends them in a circle.
    """

    system = system or platform.system()
    machine = machine or platform.machine()
    if system == "Windows" or (system == "Darwin" and machine == "x86_64"):
        return (
            "FalkorDBLite publishes no Windows or Intel macOS build, so the "
            "falkordb_lite backend cannot run here: set "
            "CONTEXT_ENGINE_BACKEND=ladybug (installed by the local extra) or "
            "CONTEXT_ENGINE_BACKEND=embedded for the file-backed local backend, "
            "or run FalkorDB as a server "
            "(CONTEXT_ENGINE_FALKORDB_MODE=server and CONTEXT_ENGINE_FALKORDB_URL)"
        )
    return (
        "install the embedded store with "
        "`pip install 'potpie-context-engine[local]'` (FalkorDBLite ships "
        "wheels for Apple Silicon macOS and for Linux with glibc 2.34 or "
        "newer), or set CONTEXT_ENGINE_BACKEND=embedded for the file-backed "
        "local backend"
    )


class FalkorDBGraphWriter(GraphWriterPort):
    """Production-shaped writer for the lightweight FalkorDB local backend."""

    def __init__(
        self,
        settings: ContextEngineSettingsPort,
        *,
        graph: Any | None = None,
        graph_provider: Callable[[str], Any] | None = None,
        embedder: Any | None = None,
        definition: GraphDefinition = DEFAULT_GRAPH_DEFINITION,
    ) -> None:
        self._settings = settings
        self._enabled = settings.is_enabled()
        self._graph = graph  # one graph for every pot, injectable for unit tests
        self._graph_provider = graph_provider  # pot graphs shared by the container
        self._embedder = embedder
        self._definition = definition

    def bind_definition(self, definition: GraphDefinition) -> FalkorDBGraphWriter:
        return FalkorDBGraphWriter(
            self._settings,
            graph=self._graph,
            graph_provider=self._graph_provider,
            embedder=self._embedder,
            definition=definition,
        )

    @property
    def enabled(self) -> bool:
        if not self._enabled:
            return False
        # A directly-injected graph (unit tests) is always usable.
        if self._graph is not None:
            return True
        # Otherwise mirror exactly what build_falkordb_graph can honor, so the
        # gate never reports enabled for a config the builder would reject:
        # server mode needs a URL; lite (default) needs no external config.
        if self._settings.falkordb_mode() == "server":
            return bool(self._settings.falkordb_url())
        return self._settings.falkordb_mode() == "lite"

    def _vector_dimensions(self) -> int | None:
        """The claim vector index's size; None when nothing embeds claims."""
        if self._embedder is None:
            return None
        return int(getattr(self._embedder, "dimensions", 1536))

    def _get_graph(self, pot_id: str, *, for_write: bool = True) -> Any:
        """The pot's graph.

        A graph opened to write has its indexes in place when the provider
        keeps them, which creates the graph. One opened to read is left alone,
        so reading a pot nobody wrote creates nothing.
        """
        if self._graph is not None:
            return self._graph
        if self._graph_provider is None:
            self._graph_provider = FalkorDBGraphProvider(self._settings)
        for_write = (
            getattr(self._graph_provider, "for_write", None) if for_write else None
        )
        if for_write is None:
            return self._graph_provider(pot_id)
        return for_write(pot_id, vector_dimensions=self._vector_dimensions())

    async def _with_driver(
        self, pot_id: str, fn: Callable[[Any], Coroutine[Any, Any, _T]]
    ) -> _T:
        # Opening a pot can copy it out of the shared graph and create its
        # indexes, which must not stall the event loop.
        graph = (
            self._graph
            if self._graph is not None
            else await asyncio.to_thread(self._get_graph, pot_id)
        )
        return await fn(_FalkorAsyncDriver(graph))

    async def ensure_indexes(self) -> bool:
        if not self.enabled:
            return False
        await asyncio.to_thread(self._ensure_indexes_sync)
        return True

    def _ensure_indexes_sync(self) -> None:
        """Index every pot's graph, copying pots still in the shared graph first."""
        dimensions = self._vector_dimensions()
        if self._graph is not None:
            ensure_pot_indexes(self._graph, vector_dimensions=dimensions)
            return
        if self._graph_provider is None:
            self._graph_provider = FalkorDBGraphProvider(self._settings)
        provider = self._graph_provider
        if not isinstance(provider, FalkorDBGraphProvider):
            # A plain callable opens a pot's graph but cannot list the pots.
            raise TypeError(
                "provisioning indexes every pot, so it needs a FalkorDBGraphProvider "
                f"or an injected graph, not {type(provider).__name__}"
            )
        for pot_id in provider.pot_ids(include_shared=True):
            ensure_pot_indexes(
                provider(pot_id),
                vector_dimensions=dimensions,
                vector_min_facts=provider.vector_min_facts,
            )

    async def claim_rows(
        self,
        pot_id: str,
        *,
        record_ids: Iterable[str] = (),
        history_scopes: Iterable[tuple[str, str]] = (),
        corrections: Iterable[EdgeDelete | InvalidationOp] = (),
    ) -> list[ClaimRow]:
        """Read complete selected histories through the shared async shim."""
        from .claim_reads import claim_read_query

        _require_valid_pot_id(pot_id)
        query = claim_read_query(
            pot_id,
            record_ids=record_ids,
            history_scopes=history_scopes,
            corrections=corrections,
        )
        if query is None:
            return []
        cypher, params = query

        def read() -> list[ClaimRow]:
            # A read: a pot nobody has written gets no graph or indexes from it.
            result = read_query(
                self._get_graph(pot_id, for_write=False), cypher, params
            )
            if result is NO_GRAPH:
                return []
            return [row_from_record(record) for record in _records_from_result(result)]

        return await asyncio.to_thread(read)

    async def upsert_entities(
        self, pot_id: str, items: list[EntityUpsert], provenance: ProvenanceRef
    ) -> int:
        if not items:
            return 0
        return await self._with_driver(
            pot_id,
            lambda d: upsert_entities_async(
                d,
                pot_id,
                items,
                provenance,
                definition=self._definition,
            ),
        )

    async def upsert_edges(
        self, pot_id: str, items: list[EdgeUpsert], provenance: ProvenanceRef
    ) -> int:
        if not items:
            return 0
        written = await self._with_driver(
            pot_id,
            lambda d: upsert_edges_async(
                d,
                pot_id,
                items,
                provenance,
                definition=self._definition,
                embedder=self._embedder,
            ),
        )
        return written

    async def delete_edges(
        self, pot_id: str, items: list[EdgeDelete], provenance: ProvenanceRef
    ) -> int:
        if not items:
            return 0
        return await self._with_driver(
            pot_id,
            lambda d: delete_edges_async(
                d,
                pot_id,
                items,
                provenance,
                definition=self._definition,
            ),
        )

    async def invalidate(
        self, pot_id: str, items: list[InvalidationOp], provenance: ProvenanceRef
    ) -> int:
        if not items:
            return 0
        return await self._with_driver(
            pot_id,
            lambda d: apply_invalidations_async(
                d,
                pot_id,
                items,
                provenance,
                definition=self._definition,
            ),
        )

    async def reset_pot(self, pot_id: str) -> dict[str, Any]:
        if not self.enabled:
            return {"ok": False, "error": "context_graph_disabled"}
        try:
            _require_valid_pot_id(pot_id)
        except ValueError as exc:
            return {"ok": False, "error": f"invalid_pot_id: {exc}"}
        try:
            return await asyncio.to_thread(self._reset_pot_sync, pot_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("reset_pot failed: %s", exc)
            return {"ok": False, "error": str(exc)}

    def _reset_pot_sync(self, pot_id: str) -> dict[str, Any]:
        from .falkordb_atomic import reset_pot

        return reset_pot(self._get_graph(pot_id), pot_id)

    @staticmethod
    def _count(graph: Any, pot_id: str) -> int:
        result = graph.query(
            "MATCH (n {group_id: $gid}) RETURN count(n) AS cnt",
            params={"gid": pot_id},
        )
        rows = getattr(result, "result_set", None) or []
        return int(rows[0][0]) if rows and rows[0] else 0


__all__ = [
    "FalkorDBGraphProvider",
    "FalkorDBGraphWriter",
    "build_falkordb_database",
    "build_falkordb_graph",
    "embedded_server_report",
    "embedded_server_is_running",
    "shutdown_embedded_servers",
]
