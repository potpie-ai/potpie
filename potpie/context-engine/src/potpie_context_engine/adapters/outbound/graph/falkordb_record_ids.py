"""Give FalkorDB records written before ``record_id`` existed their ``record_id``.

Releases up to 2.0.1 stored a ``uuid`` on every entity and claim but no
``record_id``. Later engines read the two as one identity, yet refuse to update
a record whose ``record_id`` is missing, so every write that touches such a
record fails. Copying ``uuid`` into ``record_id`` is the identity those engines
would have assigned (new records get ``record_id == uuid``).

The copy covers the graph that held every pot and each pot's own graph, and it
touches only records that lack ``record_id``, so running it again does nothing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

_ENTITIES = (
    "MATCH (n:Entity) WHERE n.record_id IS NULL AND n.uuid IS NOT NULL "
    "SET n.record_id = n.uuid RETURN count(n)"
)
_CLAIMS = (
    "MATCH ()-[r]->() WHERE r.record_id IS NULL AND r.uuid IS NOT NULL "
    "SET r.record_id = r.uuid RETURN count(r)"
)
_UNIDENTIFIED = (
    "MATCH (n:Entity) WHERE n.record_id IS NULL AND n.uuid IS NULL RETURN count(n)"
)


@dataclass(frozen=True, slots=True)
class RecordIdBackfill:
    entities: int = 0
    claims: int = 0
    # Entities with neither identity; no known release wrote these.
    unidentified: int = 0


def backfill_record_ids(database: Any, base: str) -> RecordIdBackfill:
    """Copy ``uuid`` to ``record_id`` in ``base`` and every ``base:<pot>`` graph."""
    entities = claims = unidentified = 0
    # Not ``list_graphs()``: the embedded client turns any failure into ``[]``.
    for name in sorted(database.connection.execute_command("GRAPH.LIST")):
        if name != base and not name.startswith(f"{base}:"):
            continue
        graph = database.select_graph(name)
        entities += _count(graph.query(_ENTITIES))
        claims += _count(graph.query(_CLAIMS))
        unidentified += _count(graph.ro_query(_UNIDENTIFIED))
    return RecordIdBackfill(entities, claims, unidentified)


def _count(result: Any) -> int:
    return int(result.result_set[0][0]) if result.result_set else 0


__all__ = ["RecordIdBackfill", "backfill_record_ids"]
