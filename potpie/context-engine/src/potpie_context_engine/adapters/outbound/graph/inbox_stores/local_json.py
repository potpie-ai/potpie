"""Local JSON graph inbox store."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from potpie_context_engine.adapters.outbound.local_paths import default_home
from potpie_context_engine.adapters.outbound.graph._local_json_atomic import (
    durable_json_replace,
    locked_json_store,
    strict_json_load,
)
from potpie_context_engine.core.graph_inbox import GraphInboxItem
from potpie_context_engine.core.mutation_execution import MutationPersistenceError

_REPAIR = "The file was left unchanged; repair it or move it aside, then retry."


@dataclass(slots=True)
class LocalJsonGraphInboxStore:
    home: Path = field(default_factory=default_home)

    @property
    def _path(self) -> Path:
        return self.home / "graph_inbox.json"

    def save(self, item: GraphInboxItem) -> None:
        with locked_json_store(self._path):
            state = self._load()
            items = state.setdefault("items", {})
            by_pot = items.setdefault(item.pot_id, {})
            by_pot[item.item_id] = item.to_dict()
            self._save(state)

    def get(self, *, pot_id: str, item_id: str) -> GraphInboxItem | None:
        raw = self._load().get("items", {}).get(pot_id, {}).get(item_id)
        if not isinstance(raw, dict):
            return None
        return GraphInboxItem.from_dict(raw)

    def compare_and_set(
        self,
        *,
        expected: GraphInboxItem,
        replacement: GraphInboxItem,
    ) -> bool:
        """Swap one item under the store lock; the claim lease depends on it."""
        key = (expected.pot_id, expected.item_id)
        if key != (replacement.pot_id, replacement.item_id):
            raise ValueError("inbox compare-and-set cannot change item identity")
        with locked_json_store(self._path):
            state = self._load()
            by_pot = state.setdefault("items", {}).setdefault(expected.pot_id, {})
            raw = by_pot.get(expected.item_id)
            if not isinstance(raw, dict):
                return False
            if GraphInboxItem.from_dict(raw) != expected:
                return False
            by_pot[replacement.item_id] = replacement.to_dict()
            self._save(state)
            return True

    def list(
        self,
        *,
        pot_id: str,
        status: tuple[str, ...] = (),
        claimed_by: str | None = None,
        suspected_subgraph: str | None = None,
        source_ref: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        limit: int | None = None,
    ) -> tuple[GraphInboxItem, ...]:
        by_pot = self._load().get("items", {}).get(pot_id, {})
        if not isinstance(by_pot, dict):
            return ()
        records = [
            GraphInboxItem.from_dict(raw)
            for raw in by_pot.values()
            if isinstance(raw, dict)
        ]
        status_filter = {value for value in status if value}
        if status_filter:
            records = [record for record in records if record.status in status_filter]
        if claimed_by:
            records = [record for record in records if record.claimed_by == claimed_by]
        if suspected_subgraph:
            records = [
                record
                for record in records
                if suspected_subgraph in record.suspected_subgraphs
            ]
        if source_ref:
            records = [
                record
                for record in records
                if source_ref in record.source_refs or source_ref in record.evidence
            ]
        if since or until:
            records = [
                record
                for record in records
                if _record_in_window(record, since=since, until=until)
            ]
        records.sort(key=_sort_time, reverse=True)
        if limit is not None and limit >= 0:
            records = records[:limit]
        return tuple(records)

    def _load(self) -> dict[str, Any]:
        # Only a missing file is an empty inbox. Reading anything else as empty
        # would let the next save overwrite every queued item.
        try:
            with self._path.open(encoding="utf-8") as stream:
                data = strict_json_load(stream)
        except FileNotFoundError:
            return {"items": {}}
        except (OSError, ValueError) as exc:
            raise MutationPersistenceError(
                f"graph inbox store unreadable at {self._path}: {exc}. {_REPAIR}"
            ) from exc
        if not isinstance(data, dict) or not isinstance(
            data.setdefault("items", {}), dict
        ):
            raise MutationPersistenceError(
                f"graph inbox store at {self._path} is not an inbox document. {_REPAIR}"
            )
        return data

    def _save(self, data: dict[str, Any]) -> None:
        try:
            durable_json_replace(self._path, data)
        except ValueError as exc:
            # Older saves allowed NaN and Infinity, which no longer serialize.
            raise MutationPersistenceError(
                f"graph inbox store at {self._path} cannot be saved: {exc}. {_REPAIR}"
            ) from exc


def _record_in_window(
    record: GraphInboxItem,
    *,
    since: datetime | None,
    until: datetime | None,
) -> bool:
    for value in (record.created_at, record.claimed_at, record.closed_at):
        if value is None:
            continue
        if since is not None and value < since:
            continue
        if until is not None and value > until:
            continue
        return True
    return False


def _sort_time(record: GraphInboxItem) -> datetime:
    return record.closed_at or record.claimed_at or record.created_at


__all__ = ["LocalJsonGraphInboxStore"]
