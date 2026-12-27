"""The vector store contract behind the resource index's Qdrant projection.

Two adapters implement it: ``QdrantHttp`` for a Qdrant service (Docker or
remote) and ``QdrantEmbedded`` for Qdrant Edge inside this process. SQLite owns
point identities, retries and tombstones (``qdrant_sync``), so a store only
has to apply writes it confirms and answer exact cosine queries.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol, TypedDict


class QdrantError(RuntimeError):
    """A safe diagnostic: never includes credentials, request or response data."""


class VectorPoint(TypedDict):
    id: str
    vector: list[float]
    payload: dict[str, Any]


class VectorHit(TypedDict):
    id: str
    score: float
    payload: dict[str, Any]


class QdrantStore(Protocol):
    def ensure_collection(
        self,
        name: str,
        dimensions: int,
        *,
        on_missing: Callable[[], None] | None = None,
    ) -> bool:
        """Open or create a cosine collection; return whether it was missing.

        ``on_missing`` runs before creation and must durably mark every point
        for republication, so a lost reply or a crash cannot hide an empty
        collection. An existing collection with other dimensions is an error.
        """

    def upsert(self, collection: str, points: Sequence[VectorPoint]) -> None:
        """Apply the points before returning. A missing collection is an error."""

    def delete(self, collection: str, point_ids: Sequence[str]) -> None:
        """Remove the points before returning. A missing collection is a no-op."""

    def query(
        self,
        collection: str,
        vector: Sequence[float],
        match: Mapping[str, str],
        limit: int,
        offset: int = 0,
    ) -> list[VectorHit]:
        """Exact cosine search over points whose payload equals every ``match``.

        Callers use each hit's ``id`` and ``score``; a store may leave
        ``payload`` empty.
        """

    def optimize(self) -> None:
        """Compact storage after writes settle; a no-op when nothing needs it.

        Deleted points stay on disk until compaction. A service compacts on its
        own, so only an embedded store does work here.
        """

    def close(self) -> None: ...


__all__ = ["QdrantError", "QdrantStore", "VectorHit", "VectorPoint"]
