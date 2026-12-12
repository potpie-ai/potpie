"""One FalkorDB graph per pot: naming, opening and indexes.

Every pot has its own graph key, ``<base>:<pot_id>``. A write WATCHes only its
pot's key, so writers to different pots never abort each other, and a lookup
or vector search touches one pot's records instead of every pot's.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from typing import Any
from urllib.parse import quote, unquote

from potpie_context_engine.domain.ports.settings import ContextEngineSettingsPort

from .falkordb_connection import transaction_client

logger = logging.getLogger(__name__)

# What each pot's graph indexes. Every index is paid once per pot, so the list
# holds only what a write or read looks up by; ``group_id`` is the same on
# every record of a graph and is deliberately absent.
POT_RANGE_INDEXES = (
    # Entities by key (endpoints, upserts) and by physical identity (journal
    # publication, ownership of a new identity).
    ("NODE", "Entity", "entity_key"),
    ("NODE", "Entity", "record_id"),
    ("NODE", "Entity", "uuid"),
    # Claims by physical identity (updates, ownership) and by logical key
    # (invalidation targets, journal before-images).
    ("RELATIONSHIP", "RELATES_TO", "record_id"),
    ("RELATIONSHIP", "RELATES_TO", "uuid"),
    ("RELATIONSHIP", "RELATES_TO", "claim_key"),
    # A subject's claims: the histories every assertion is resolved against.
    ("RELATIONSHIP", "RELATES_TO", "subject_key"),
    # Claims by predicate: what every predicate-led read starts from.
    ("RELATIONSHIP", "RELATES_TO", "name"),
    # A write looks up only its own receipt; history pages by sequence.
    ("NODE", "PotpieMutationReceipt", "mutation_id"),
    ("NODE", "PotpieMutationReceipt", "sequence"),
)
_VECTOR_INDEX = ("RELATIONSHIP", "RELATES_TO", "fact_embedding")

# A pot gets its claim vector index once it holds this many claims. The index
# costs about 2 KB a claim, and below this size ranking every claim's vector
# takes a few milliseconds without one.
VECTOR_INDEX_MIN_FACTS = 20_000
_CLAIM_COUNT = "MATCH ()-[r:RELATES_TO]->() RETURN count(r)"

# How long a write to a pot still too small for its vector index goes before
# the pot's size is asked again.
_VECTOR_RECHECK_S = 60.0

# Open graph handles kept per process. A handle is a small client object, but
# a service that has touched every pot once should not hold them all.
_MAX_OPEN_GRAPHS = 4096


class _NoRows:
    """What a read of a pot with no graph returns."""

    header: tuple = ()
    result_set: tuple = ()
    run_time_ms = 0


# The one answer every read of a missing graph gets, so a caller can tell
# "no graph" from "graph with no matching rows" by identity.
NO_GRAPH = _NoRows()


def read_query(graph: Any, cypher: str, params: dict[str, Any]) -> Any:
    """Run a read without creating the pot's graph.

    ``GRAPH.QUERY`` creates the key it is given, so a read sent that way for a
    pot nobody has written would leave an empty graph behind for it.
    """
    from redis.exceptions import ResponseError

    try:
        return graph.ro_query(cypher, params=params)
    except ResponseError as exc:
        if "empty key" not in str(exc).lower():
            raise
        return NO_GRAPH


def pot_graph_name(base: str, pot_id: str) -> str:
    """The graph key that holds one pot.

    The pot ID is percent-encoded, so any ID an engine ever stored, such as
    ``team.alpha`` or one with a colon, names exactly one key and can be read
    back from it. IDs of letters, digits, ``_`` and ``-`` are unchanged.
    """
    return f"{base}:{quote(pot_id, safe='')}"


def _require_pot_id(pot_id: str) -> None:
    # An empty or blank ID would act as one pot shared by every caller that
    # forgot to name theirs.
    if not isinstance(pot_id, str) or not pot_id.strip():
        raise ValueError(f"invalid pot_id: {pot_id!r}")


def _index_statement(kind: str, label: str, attributes: list[str]) -> str:
    pattern = f"(x:{label})" if kind == "NODE" else f"()-[x:{label}]-()"
    return f"CREATE INDEX FOR {pattern} ON ({', '.join(f'x.{a}' for a in attributes)})"


def vector_index_statement(dimensions: int) -> str:
    return (
        "CREATE VECTOR INDEX FOR ()-[r:RELATES_TO]->() ON (r.fact_embedding) "
        f"OPTIONS {{dimension:{int(dimensions)}, similarityFunction:'cosine'}}"
    )


def existing_indexes(graph: Any) -> set[tuple[str, str, str]] | None:
    """``(entity kind, label, attribute)`` of each index, or None with no graph."""
    from redis.exceptions import ResponseError

    try:
        rows = graph.ro_query(
            "CALL db.indexes() YIELD label, properties, entitytype "
            "RETURN label, properties, entitytype"
        ).result_set
    except ResponseError as exc:
        if "empty key" not in str(exc).lower():
            raise
        return None
    return {
        (kind, label, attribute)
        for label, attributes, kind in rows
        for attribute in attributes
    }


def create_index(graph: Any, statement: str) -> bool:
    """Create one index, best-effort, and say whether it is in place.

    Re-running a statement fails with "already indexed", which is expected.
    Any other failure leaves the lookups that need the index scanning instead,
    so it is logged at warning.
    """
    try:
        graph.query(statement)
    except Exception as exc:  # noqa: BLE001
        if "already indexed" in str(exc).lower():
            logger.debug("falkordb index exists (%s)", statement)
            return True
        logger.warning("falkordb index not created (%s): %s", statement, exc)
        return False
    return True


def claim_count(graph: Any) -> int:
    """How many claims the pot's graph holds; FalkorDB answers without a scan."""
    rows = read_query(graph, _CLAIM_COUNT, {}).result_set
    return int(rows[0][0]) if rows else 0


def ensure_pot_indexes(
    graph: Any,
    *,
    vector_dimensions: int | None = None,
    vector_min_facts: int = VECTOR_INDEX_MIN_FACTS,
) -> tuple[bool, bool]:
    """Create whichever indexes this pot's graph lacks.

    One read when nothing is missing. ``vector_dimensions`` also creates the
    claim vector index, once the pot holds ``vector_min_facts`` claims.
    Returns whether every range index is in place, and whether the vector
    index is: a busy server can refuse one, and a small pot has no vector
    index yet.
    """
    present = existing_indexes(graph) or set()
    missing: dict[tuple[str, str], list[str]] = {}
    for kind, label, attribute in POT_RANGE_INDEXES:
        if (kind, label, attribute) not in present:
            missing.setdefault((kind, label), []).append(attribute)
    ranged = True
    for (kind, label), attributes in missing.items():
        if len(attributes) > 1:
            try:
                graph.query(_index_statement(kind, label, attributes))
                continue
            except Exception:  # noqa: BLE001 - retried one attribute at a time
                # FalkorDB refuses a statement naming an attribute that is
                # already indexed, which a catalog cut short by RESULTSET_SIZE
                # can list as missing; alone, each one says whether it is in
                # place.
                pass
        for attribute in attributes:
            ranged &= create_index(graph, _index_statement(kind, label, [attribute]))
    vector = _VECTOR_INDEX in present
    if (
        not vector
        and vector_dimensions is not None
        and claim_count(graph) >= vector_min_facts
    ):
        vector = create_index(graph, vector_index_statement(vector_dimensions))
    return ranged, vector


class FalkorDBGraphProvider:
    """Open each pot's graph lazily over one shared FalkorDB connection.

    The writer and readers share the connection so they talk to the same
    embedded FalkorDBLite instance (two connections on one db file would each
    spawn a redis-server). Lazy so ``build_container`` never connects at
    wiring time.

    The connection is built under a lock, since backends call the provider
    from worker threads. An embedded server that died (killed, out of memory)
    leaves the connection answering every query with a connection error, so in
    lite mode it is pinged before reuse and rebuilt once, with every pot's
    handle, when its server is gone. Rebuilding goes through
    :func:`build_falkordb_database`, which refuses a db whose server died
    without saving.
    """

    def __init__(
        self,
        settings: ContextEngineSettingsPort,
        *,
        ensure_indexes: bool = False,
        vector_min_facts: int = VECTOR_INDEX_MIN_FACTS,
    ) -> None:
        self._settings = settings
        self._ensure_indexes = ensure_indexes
        self.vector_min_facts = vector_min_facts
        self._database: Any | None = None
        self._graphs: OrderedDict[str, Any] = OrderedDict()
        # Pots whose range indexes, and vector index, this process has seen in
        # place, and when to ask again whether a smaller pot needs its vector
        # index yet.
        self._indexed: set[str] = set()
        self._vector_indexed: set[str] = set()
        self._vector_recheck: dict[str, float] = {}
        # Whether the graph that used to hold every pot exists, asked once.
        self._shared: bool | None = None
        self._lock = threading.Lock()

    @property
    def base_name(self) -> str:
        return self._settings.falkordb_graph_name()

    def database(self) -> Any:
        with self._lock:
            return self._live_database()

    def _live_database(self) -> Any:
        """The shared connection, rebuilt when its embedded server died.

        Called with the lock held.
        """
        if self._database is not None and not self._server_answers(self._database):
            self._database = None
            self._graphs.clear()
            self._indexed.clear()
            self._vector_indexed.clear()
            self._vector_recheck.clear()
            self._shared = None
        if self._database is None:
            from .falkordb_writer import build_falkordb_database

            self._database = build_falkordb_database(self._settings)
        return self._database

    def _server_answers(self, database: Any) -> bool:
        # A server-mode client reconnects by itself; only the embedded server
        # can vanish from under its handle.
        if self._settings.falkordb_mode() == "server":
            return True
        from redis.exceptions import ConnectionError as RedisConnectionError

        try:
            transaction_client(database.select_graph(self.base_name)).ping()
        except RedisConnectionError:
            logger.warning("embedded FalkorDB server stopped answering; reconnecting")
            return False
        return True

    def __call__(self, pot_id: str) -> Any:
        if self._settings.falkordb_mode() == "server":
            graph = self._graphs.get(pot_id)
            if graph is not None:
                return graph
        _require_pot_id(pot_id)
        with self._lock:
            database = self._live_database()
            graph = self._graphs.get(pot_id)
            if graph is None:
                graph = database.select_graph(pot_graph_name(self.base_name, pot_id))
                if self._has_shared_graph(database):
                    from .falkordb_adoption import adopt_shared_pot

                    adopt_shared_pot(
                        database,
                        self.base_name,
                        graph,
                        pot_id,
                        vector_min_facts=self.vector_min_facts,
                    )
                self._graphs[pot_id] = graph
                while len(self._graphs) > _MAX_OPEN_GRAPHS:
                    evicted, _ = self._graphs.popitem(last=False)
                    self._indexed.discard(evicted)
                    self._vector_indexed.discard(evicted)
                    self._vector_recheck.pop(evicted, None)
        return graph

    def for_write(self, pot_id: str, *, vector_dimensions: int | None = None) -> Any:
        """The pot's graph with its indexes in place.

        Range indexes are created with the graph, and checked per process
        until they are all in place, so a release that adds one reaches
        existing pots. With ``vector_dimensions`` the claim vector index is
        created once the pot holds ``vector_min_facts`` claims; until then the
        pot's size is asked again at most once a minute.
        """
        from redis.exceptions import ResponseError

        graph = self(pot_id)
        if not self._ensure_indexes:
            return graph
        wants_vector = (
            vector_dimensions is not None and pot_id not in self._vector_indexed
        )
        if pot_id in self._indexed and not (
            wants_vector and time.monotonic() >= self._vector_recheck.get(pot_id, 0.0)
        ):
            return graph
        try:
            ranged, vector = ensure_pot_indexes(
                graph,
                vector_dimensions=vector_dimensions,
                vector_min_facts=self.vector_min_facts,
            )
        except ResponseError as exc:
            # A server too busy to answer the check. The write is correct
            # without its indexes, only slower, so it goes ahead.
            logger.warning("falkordb indexes not checked for %s: %s", pot_id, exc)
            return graph
        if ranged:
            # Remembered only once whole, so the next write asks again for an
            # index the server refused.
            self._indexed.add(pot_id)
        if vector:
            self._vector_indexed.add(pot_id)
            self._vector_recheck.pop(pot_id, None)
        elif wants_vector:
            self._vector_recheck[pot_id] = time.monotonic() + _VECTOR_RECHECK_S
        return graph

    def _has_shared_graph(self, database: Any) -> bool:
        if self._shared is None:
            from .falkordb_adoption import shared_graph_exists

            self._shared = shared_graph_exists(database, self.base_name)
        return self._shared

    def pot_ids(self, *, include_shared: bool = False) -> list[str]:
        """Every pot with a graph, and with ``include_shared`` those not yet copied
        out of the graph that used to hold every pot."""
        prefix = pot_graph_name(self.base_name, "")
        database = self.database()
        client = transaction_client(database.select_graph(self.base_name))
        escaped = "".join(f"\\{c}" if c in "*?[]\\" else c for c in prefix)
        found = set()
        for key in client.scan_iter(match=escaped + "*", count=1000):
            name = key.decode() if isinstance(key, bytes) else key
            found.add(unquote(name[len(prefix) :]))
        if include_shared and self._has_shared_graph(database):
            from .falkordb_adoption import shared_pot_ids

            found.update(shared_pot_ids(database, self.base_name))
        return sorted(found)


__all__ = [
    "POT_RANGE_INDEXES",
    "VECTOR_INDEX_MIN_FACTS",
    "FalkorDBGraphProvider",
    "claim_count",
    "ensure_pot_indexes",
    "pot_graph_name",
    "NO_GRAPH",
    "read_query",
    "vector_index_statement",
]
