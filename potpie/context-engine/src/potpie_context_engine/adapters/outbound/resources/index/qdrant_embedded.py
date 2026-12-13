"""Qdrant Edge inside this process: the default vector store, no service needed.

Each collection is one Edge shard directory under ``root``. Edge allows a single
open shard per directory, and a second process merely *trying* to open one can
corrupt the first process's next flush. So every process takes an exclusive,
non-blocking OS lock on ``root/.lock`` before touching any shard, and holds it
until the last store in the process closes. A process that loses the race (an
in-process CLI while the daemon runs) gets a ``QdrantError``, which the index
reports as lexical-only search, instead of a second writer.

Stores in one process share one set of open shards through ``_OPEN``, so two
index instances over the same home behave like two clients of one service.
Updates go through Edge's write-ahead log and are durable when ``update``
returns.
"""

from __future__ import annotations

import math
import os
import shutil
import stat
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .qdrant_store import QdrantError, VectorHit, VectorPoint

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]

try:
    import msvcrt
except ImportError:  # pragma: no cover - POSIX
    msvcrt = None  # type: ignore[assignment]

_CONFIG_FILE = "edge_config.json"

#: Payload fields queries filter on. Without a keyword index Edge reads
#: each point's payload from disk to test the filter, so a search of a
#: ten-document pot costs a scan of every pot's vectors: 85 ms against 0.3 ms
#: on 80,000 points. ``pot_id`` is the tenant key, which also stores a pot's
#: vectors together.
_FILTER_FIELDS = ("pot_id", "doc")

#: Indexed by earlier versions, which filtered on it. Nothing does now, and
#: the index held 93 MB of heap and 93 MB of mapped file per 800,000 points.
_UNFILTERED_FIELDS = ("namespace",)


def _edge() -> Any:
    try:
        import qdrant_edge
    except ImportError:
        raise QdrantError(
            "embedded Qdrant (qdrant-edge-py) is not installed on this platform; "
            "set CONTEXT_ENGINE_QDRANT_URL to use a Qdrant service"
        ) from None
    return qdrant_edge


def _lock(path: Path) -> int:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    except OSError as exc:
        # An unwritable store must read as unavailable vectors, not break
        # lexical search or status.
        raise QdrantError(
            f"embedded Qdrant storage cannot be opened ({exc.strerror})"
        ) from None
    try:
        if fcntl is not None:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        elif msvcrt is not None:  # pragma: no cover - Windows
            if os.fstat(descriptor).st_size == 0:
                os.write(descriptor, b"\0")
            os.lseek(descriptor, 0, os.SEEK_SET)
            msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
        else:  # pragma: no cover - unsupported platform
            raise OSError("file locking is unavailable")
    except OSError:
        os.close(descriptor)
        raise QdrantError(
            "embedded Qdrant is open in another Potpie process (usually the "
            "daemon); vector search runs there"
        ) from None
    return descriptor


def _has_config(path: Path) -> bool:
    """Whether a shard exists at ``path``; unreadable storage is a store failure.

    An unreadable shard directory must leave lexical search and status working,
    so its ``OSError`` becomes a ``QdrantError`` instead of escaping. ``stat``
    distinguishes it from absence, which ``Path.is_file`` may not.
    """
    try:
        return stat.S_ISREG(os.stat(path / _CONFIG_FILE).st_mode)
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError as exc:
        raise QdrantError(
            f"embedded Qdrant storage cannot be read ({exc.strerror})"
        ) from None


def _unlock(descriptor: int) -> None:
    try:
        if fcntl is not None:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
        elif msvcrt is not None:  # pragma: no cover - Windows
            os.lseek(descriptor, 0, os.SEEK_SET)
            msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)
    finally:
        os.close(descriptor)


@dataclass(slots=True)
class _Shards:
    """The process's open shards under one root, and the lock that owns them."""

    descriptor: int
    refs: int = 0
    shards: dict[str, Any] = field(default_factory=dict)
    mutex: threading.RLock = field(default_factory=threading.RLock)


_OPEN: dict[Path, _Shards] = {}
_OPEN_LOCK = threading.Lock()


class QdrantEmbedded:
    def __init__(self, root: Path) -> None:
        self._root = Path(root).resolve()
        self._held: _Shards | None = None

    def _acquire(self) -> _Shards:
        if self._held is not None:
            return self._held
        with _OPEN_LOCK:
            held = _OPEN.get(self._root)
            if held is None:
                held = _Shards(_lock(self._root / ".lock"))
                _OPEN[self._root] = held
            held.refs += 1
            self._held = held
        return held

    def _path(self, name: str) -> Path:
        if not name or name in {".", ".."} or "/" in name or "\\" in name:
            raise QdrantError("Qdrant collection name is invalid")
        return self._root / name

    def _shard(self, held: _Shards, name: str) -> Any | None:
        """The open shard, loading it from disk; ``None`` when it does not exist."""
        shard = held.shards.get(name)
        if shard is None and _has_config(self._path(name)):
            shard = _call(_edge().EdgeShard.load, str(self._path(name)))
            held.shards[name] = _index_filter_fields(shard)
        return shard

    def ensure_collection(
        self,
        name: str,
        dimensions: int,
        *,
        on_missing: Callable[[], None] | None = None,
    ) -> bool:
        if (
            isinstance(dimensions, bool)
            or not isinstance(dimensions, int)
            or dimensions < 1
        ):
            raise QdrantError("Qdrant vector dimensions must be a positive integer")
        held = self._acquire()
        path = self._path(name)
        with held.mutex:
            if name in held.shards:
                return False
            missing = not _has_config(path)
        if missing and on_missing is not None:
            # on_missing writes SQLite. Run it outside the shard mutex: cleanup
            # holds the SQLite writer lock while it waits for this mutex, so
            # every caller must take SQLite first. If another index creates the
            # shard meanwhile, it is loaded below and the extra republish
            # obligation costs only a redundant upsert.
            on_missing()
        with held.mutex:
            if name in held.shards:
                return False
            edge = _edge()
            config = edge.EdgeConfig(
                vectors=edge.EdgeVectorParams(
                    size=dimensions, distance=edge.Distance.Cosine
                ),
                # Every query is exact, so an HNSW index is never read. Without
                # it, optimize() only vacuums deletions and merges segments:
                # 0.21s instead of 0.68s for 12k 384-d points.
                optimizers=edge.EdgeOptimizersConfig(indexing_threshold=0),
            )
            if _has_config(path):
                # Passing the config makes Edge reject other dimensions/distance.
                held.shards[name] = _index_filter_fields(
                    _call(edge.EdgeShard.load, str(path), config)
                )
                return False
            # A crash during create can leave segments without a config; the
            # republication obligation is already durable, so start clean.
            shutil.rmtree(path, ignore_errors=True)
            held.shards[name] = _index_filter_fields(
                _call(edge.EdgeShard.create, str(path), config)
            )
            return True

    def upsert(self, collection: str, points: Sequence[VectorPoint]) -> None:
        if not points:
            return
        held = self._acquire()
        with held.mutex:
            shard = self._shard(held, collection)
            if shard is None:
                raise QdrantError("Qdrant collection does not exist")
            edge = _edge()
            operation = edge.UpdateOperation.upsert_points(
                [edge.Point(p["id"], list(p["vector"]), p["payload"]) for p in points]
            )
            _call(shard.update, operation)

    def delete(self, collection: str, point_ids: Sequence[str]) -> None:
        if not point_ids:
            return
        held = self._acquire()
        with held.mutex:
            shard = self._shard(held, collection)
            if shard is None:
                return
            _call(shard.update, _edge().UpdateOperation.delete_points(list(point_ids)))

    def query(
        self,
        collection: str,
        vector: Sequence[float],
        match: Mapping[str, str],
        limit: int,
        offset: int = 0,
    ) -> list[VectorHit]:
        if type(limit) is not int or limit < 1 or type(offset) is not int or offset < 0:
            raise QdrantError("Qdrant query limit or offset is invalid")
        held = self._acquire()
        with held.mutex:
            shard = self._shard(held, collection)
            if shard is None:
                raise QdrantError("Qdrant collection does not exist")
            edge = _edge()
            request = edge.QueryRequest(
                limit=limit,
                offset=offset,
                query=edge.Query.Nearest(list(map(float, vector))),
                filter=edge.Filter(
                    must=[
                        edge.FieldCondition(key, match=edge.MatchValue(value))
                        for key, value in match.items()
                    ]
                ),
                # Callers resolve a hit by its id. Payloads live on disk, and
                # reading 240 of them took 9 of an 11 ms query.
                with_payload=False,
                with_vector=False,
                params=edge.SearchParams(exact=True),
            )
            points = _call(shard.query, request)
        scores = [float(point.score) for point in points]
        # One infinity or NaN makes the sum non-finite, and cosine scores
        # cannot overflow it, so this tests every score in one C loop.
        if not math.isfinite(sum(scores)):
            raise QdrantError("Qdrant returned an invalid scored point")
        return [
            {"id": str(point.id), "score": score, "payload": {}}
            for point, score in zip(points, scores)
        ]

    def optimize(self) -> None:
        """Vacuum deletions and merge segments in every open shard.

        Edge has no background optimizer; it blocks the shard's other calls
        while it runs, so holding ``mutex`` costs nothing extra and keeps
        ``close`` from racing it. Already-optimal shards return at once.
        """
        if self._held is None:
            return
        held = self._held
        with held.mutex:
            for shard in held.shards.values():
                _call(shard.optimize)

    def close(self) -> None:
        held, self._held = self._held, None
        if held is None:
            return
        with _OPEN_LOCK:
            held.refs -= 1
            if held.refs:
                return
            del _OPEN[self._root]
        with held.mutex:
            try:
                for shard in held.shards.values():
                    try:
                        shard.close()
                    except Exception:  # noqa: BLE001 - WAL already holds the writes
                        pass
                held.shards.clear()
            finally:
                _unlock(held.descriptor)


def _index_filter_fields(shard: Any) -> Any:
    """Give a shard the keyword indexes queries use, and only those.

    A shard made before an index was added gains it, and one made while
    ``namespace`` was a filter loses that index.
    """
    edge = _edge()
    indexed = _call(shard.info).payload_schema
    for name in _FILTER_FIELDS:
        if name not in indexed:
            params = edge.KeywordIndexParams(is_tenant=name == "pot_id")
            _call(shard.update, edge.UpdateOperation.create_field_index(name, params))
    for name in _UNFILTERED_FIELDS:
        if name in indexed:
            _call(shard.update, edge.UpdateOperation.delete_field_index(name))
    return shard


def _call(function: Callable[..., Any], *args: Any) -> Any:
    try:
        return function(*args)
    except QdrantError:
        raise
    except Exception as exc:  # Edge raises bare Exception with a safe message.
        raise QdrantError(f"embedded Qdrant failed: {exc}") from None


__all__ = ["QdrantEmbedded"]
