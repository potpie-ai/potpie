"""Give ``embedded`` records written before ``record_id`` existed their ``record_id``.

Releases up to 2.0.1 stored entities and claims in ``graph.json`` with neither
``record_id`` nor ``uuid``. Later engines refuse to update such records, so
every write that touches one fails. Each gets a ``uuid5`` derived from where it
sits, the way a snapshot import names records that arrive without one, so the
same file always gets the same ids. Records that have an id keep it.
"""

from __future__ import annotations

import uuid
from io import StringIO
from pathlib import Path

from ._local_json_atomic import (
    durable_json_replace,
    locked_json_store,
    strict_json_load,
)


def backfill_embedded_record_ids(path: Path) -> tuple[int, int]:
    """Fill missing ids in the ``graph.json`` at ``path``; return (entities, claims)."""
    with locked_json_store(path):
        payload = strict_json_load(StringIO(path.read_text(encoding="utf-8")))
        entities = claims = 0
        properties = payload.setdefault("entity_properties", [])
        known = {(pot_id, key) for pot_id, key, _ in properties}
        # An entity with labels but no properties has no row to hold its id.
        for pot_id, key, _labels in payload.get("labels", []):
            if (pot_id, key) not in known:
                properties.append([pot_id, key, {}])
                known.add((pot_id, key))
        for pot_id, key, props in properties:
            if props.get("record_id") or props.get("uuid"):
                props.setdefault("record_id", props.get("uuid"))
                props.setdefault("uuid", props["record_id"])
                continue
            props["record_id"] = props["uuid"] = str(
                uuid.uuid5(uuid.NAMESPACE_URL, f"potpie:legacy:entity:{pot_id}:{key}")
            )
            entities += 1
        for position, row in enumerate(payload.get("rows", [])):
            if row.get("record_id") or row.get("uuid"):
                continue
            row["record_id"] = str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    f"potpie:legacy:claim:{row.get('pot_id')}:{position}:"
                    f"{row.get('claim_key')}",
                )
            )
            claims += 1
        if entities or claims:
            durable_json_replace(path, payload)
        return entities, claims


__all__ = ["backfill_embedded_record_ids"]
