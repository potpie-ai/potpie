"""High-level Python ContextEngine and OperationEndpoint backed by Rust (C2/C4)."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from potpie_rs import _native
from potpie_rs.outcomes import Failure, Outcome, Success, decode_error


@dataclass(frozen=True, slots=True)
class EndpointResponse:
    status: int
    headers: dict[str, str]
    body: bytes

    def json(self) -> Any:
        return json.loads(self.body)


class ContextEngine:
    """Context-bound high-level Python SDK releasing the GIL on every Rust call."""

    def __init__(
        self,
        native: _native.NativeEngine,
        *,
        pot_id: str,
        actor_id: str = "python",
    ) -> None:
        self._native = native
        self._pot_id = pot_id
        self._actor_id = actor_id

    @property
    def pot_id(self) -> str:
        return self._pot_id

    @property
    def backend_profile(self) -> str:
        return self._native.backend_profile

    @property
    def is_closed(self) -> bool:
        return self._native.is_closed

    def close(self) -> None:
        self._native.close()

    def __enter__(self) -> ContextEngine:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def call(
        self,
        operation: str,
        payload: Mapping[str, Any] | None = None,
        *,
        pot_id: str | None = None,
        actor_id: str | None = None,
    ) -> Outcome[dict[str, Any]]:
        ok, raw = self._native.dispatch(
            pot_id or self._pot_id,
            operation,
            json.dumps(dict(payload) if payload is not None else {}),
            actor_id or self._actor_id,
        )
        data = json.loads(raw)
        if ok:
            # `describe` and the journal answer with a document. Callers read its fields.
            return Success(data.get("document", data))
        return Failure(decode_error(data))

    async def acall(
        self,
        operation: str,
        payload: Mapping[str, Any] | None = None,
        *,
        pot_id: str | None = None,
        actor_id: str | None = None,
    ) -> Outcome[dict[str, Any]]:
        return await asyncio.to_thread(
            self.call,
            operation,
            payload,
            pot_id=pot_id,
            actor_id=actor_id,
        )

    # --- Agent-door convenience methods ---

    def record(
        self,
        record_type: str,
        summary: str,
        *,
        details: Mapping[str, Any] | None = None,
        scope: Mapping[str, Any] | None = None,
        source_refs: Sequence[str] = (),
        idempotency_key: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> Outcome[dict[str, Any]]:
        return self.call(
            "record",
            {
                "record_type": record_type,
                "summary": summary,
                "details": dict(details or {}),
                "scope": dict(scope or {}),
                "source_refs": list(source_refs),
                "idempotency_key": idempotency_key,
                "metadata": dict(metadata or {}),
            },
        )

    def search(
        self,
        query: str,
        *,
        include: Sequence[str] = (),
        intent: str | None = None,
        scope: Mapping[str, Any] | None = None,
        max_items: int = 12,
    ) -> Outcome[dict[str, Any]]:
        return self.call(
            "search",
            {
                "query": query,
                "include": list(include),
                "intent": intent,
                "scope": dict(scope or {}),
                "max_items": max_items,
            },
        )

    def resolve(
        self,
        task: str,
        *,
        include: Sequence[str] = (),
        intent: str | None = None,
        scope: Mapping[str, Any] | None = None,
        max_items: int = 12,
    ) -> Outcome[dict[str, Any]]:
        return self.call(
            "resolve",
            {
                "task": task,
                "include": list(include),
                "intent": intent,
                "scope": dict(scope or {}),
                "max_items": max_items,
            },
        )

    def status(self) -> Outcome[dict[str, Any]]:
        return self.call("data_plane_status")

    # --- Graph workbench convenience methods ---

    def catalog(self, *, subgraph: str | None = None) -> Outcome[dict[str, Any]]:
        return self.call("catalog", {"subgraph": subgraph})

    def describe(
        self,
        subgraph: str,
        *,
        view: str | None = None,
        include_examples: bool = False,
    ) -> Outcome[dict[str, Any]]:
        return self.call(
            "describe",
            {
                "subgraph": subgraph,
                "view": view,
                "include_examples": include_examples,
            },
        )

    def read(
        self, view: str, *, subgraph: str = "", **filters: Any
    ) -> Outcome[dict[str, Any]]:
        """Read a view. ``filters`` are the request's other fields."""
        return self.call("read", {"subgraph": subgraph, "view": view, **filters})

    def search_entities(self, query: str, **filters: Any) -> Outcome[dict[str, Any]]:
        """Find the key of an entity. ``filters`` are the request's other fields."""
        return self.call("search_entities", {"query": query, **filters})

    def quality(
        self, report: str = "summary", **filters: Any
    ) -> Outcome[dict[str, Any]]:
        """Find claims and entities that need attention."""
        return self.call("quality", {"report": report, **filters})

    def history(self, **filters: Any) -> Outcome[dict[str, Any]]:
        """List what changed, newest first. ``filters`` are the request's fields."""
        return self.call("history", filters)

    def neighborhood(
        self,
        entity_key: str,
        *,
        depth: int = 2,
        direction: str = "both",
        predicates: Sequence[str] = (),
        limit: int = 50,
    ) -> Outcome[dict[str, Any]]:
        return self.call(
            "neighborhood",
            {
                "entity_key": entity_key,
                "depth": depth,
                "direction": direction,
                "predicates": list(predicates),
                "limit": limit,
            },
        )

    def graph_slice(
        self, *, include_invalidated: bool = False, limit: int | None = None
    ) -> Outcome[dict[str, Any]]:
        return self.call(
            "graph_slice",
            {"include_invalidated": include_invalidated, "limit": limit},
        )

    def mutate(self, mutation: Mapping[str, Any]) -> Outcome[dict[str, Any]]:
        """Plan and commit a mutation in one call."""
        return self.call("mutate", {"mutation": dict(mutation)})

    def propose(
        self,
        mutation: Mapping[str, Any],
        *,
        ttl_seconds: int | None = None,
        approved_by: str | None = None,
    ) -> Outcome[dict[str, Any]]:
        """Check a mutation and store its plan."""
        return self.call(
            "propose",
            {
                "mutation": dict(mutation),
                "ttl_seconds": ttl_seconds,
                "approved_by": approved_by,
            },
        )

    def commit(self, plan_id: str, **options: Any) -> Outcome[dict[str, Any]]:
        """Write a stored plan. ``options`` are the request's other fields."""
        return self.call("commit", {"plan_id": plan_id, **options})

    def commit_status(self, plan_id: str) -> Outcome[dict[str, Any]]:
        return self.call("commit_status", {"plan_id": plan_id})

    def commits(self, *, limit: int = 50, **filters: Any) -> Outcome[dict[str, Any]]:
        """List commits, newest first. ``filters`` are the request's other fields."""
        return self.call("commits", {"limit": limit, **filters})

    def commit_show(
        self, commit_id: str, *, offset: int = 0, limit: int = 100
    ) -> Outcome[dict[str, Any]]:
        return self.call(
            "commit_show", {"commit_id": commit_id, "offset": offset, "limit": limit}
        )

    def journal_status(self) -> Outcome[dict[str, Any]]:
        return self.call("journal_status")

    def disable_rollback(self) -> Outcome[dict[str, Any]]:
        return self.call("disable_rollback")

    def revert_preview(
        self, commit_id: str, *, expected_head: str
    ) -> Outcome[dict[str, Any]]:
        return self.call(
            "revert_preview",
            {"commit_id": commit_id, "expected_head": expected_head},
        )

    def rollback_preview(
        self, target_commit_id: str, *, expected_head: str
    ) -> Outcome[dict[str, Any]]:
        return self.call(
            "rollback_preview",
            {"target_commit_id": target_commit_id, "expected_head": expected_head},
        )

    def apply_preview(self, preview_id: str) -> Outcome[dict[str, Any]]:
        return self.call("apply_preview", {"preview_id": preview_id})

    def export_snapshot(
        self, *, include_resources: bool = True
    ) -> Outcome[dict[str, Any]]:
        """The pot as data, in the ``payload`` of the result."""
        return self.call(
            "export_snapshot", {"version": 2, "include_resources": include_resources}
        )

    def import_snapshot(
        self, payload: Mapping[str, Any], *, mutation_id: str | None = None
    ) -> Outcome[dict[str, Any]]:
        return self.call(
            "import_snapshot",
            {"version": 2, "payload": dict(payload), "mutation_id": mutation_id},
        )

    def reset(self, *, mutation_id: str | None = None) -> Outcome[dict[str, Any]]:
        return self.call("reset_context", {"mutation_id": mutation_id})

    # --- Inbox convenience methods (7 ops) ---

    def inbox_add(
        self,
        summary: str,
        *,
        details: str | None = None,
        evidence: Sequence[str] = (),
        source_refs: Sequence[str] = (),
        suspected_subgraphs: Sequence[str] = (),
        created_by: Mapping[str, Any] | None = None,
    ) -> Outcome[dict[str, Any]]:
        return self.call(
            "inbox_add",
            {
                "summary": summary,
                "details": details,
                "evidence": list(evidence),
                "source_refs": list(source_refs),
                "suspected_subgraphs": list(suspected_subgraphs),
                "created_by": dict(created_by or {}),
            },
        )

    def inbox_list(
        self, *, status: Sequence[str] = (), limit: int = 50
    ) -> Outcome[dict[str, Any]]:
        return self.call("inbox_list", {"status": list(status), "limit": limit})

    def inbox_show(self, item_id: str) -> Outcome[dict[str, Any]]:
        return self.call("inbox_show", {"item_id": item_id})

    def inbox_claim(self, item_id: str, *, claimed_by: str) -> Outcome[dict[str, Any]]:
        return self.call("inbox_claim", {"item_id": item_id, "claimed_by": claimed_by})

    def inbox_mark_applied(
        self,
        item_id: str,
        *,
        closed_by: str,
        linked_plan_id: str | None = None,
        linked_mutation_id: str | None = None,
    ) -> Outcome[dict[str, Any]]:
        return self.call(
            "inbox_mark_applied",
            {
                "item_id": item_id,
                "closed_by": closed_by,
                "linked_plan_id": linked_plan_id,
                "linked_mutation_id": linked_mutation_id,
            },
        )

    def inbox_mark_rejected(
        self, item_id: str, *, closed_by: str, rejection_reason: str
    ) -> Outcome[dict[str, Any]]:
        return self.call(
            "inbox_mark_rejected",
            {
                "item_id": item_id,
                "closed_by": closed_by,
                "rejection_reason": rejection_reason,
            },
        )

    def inbox_close(
        self,
        item_id: str,
        *,
        closed_by: str,
        linked_plan_id: str | None = None,
        linked_mutation_id: str | None = None,
        rejection_reason: str | None = None,
    ) -> Outcome[dict[str, Any]]:
        return self.call(
            "inbox_close",
            {
                "item_id": item_id,
                "closed_by": closed_by,
                "linked_plan_id": linked_plan_id,
                "linked_mutation_id": linked_mutation_id,
                "rejection_reason": rejection_reason,
            },
        )

    # --- Resource & hybrid FTS5+SQ8 index convenience methods (8 ops) ---

    def resource_import(
        self,
        doc: str,
        files: Mapping[str, str],
        *,
        source_ref: str | None = None,
        source_kind: str | None = None,
        allow_degraded: bool = False,
    ) -> Outcome[dict[str, Any]]:
        """Import ``meta.json`` and its ``<section>/<seq>.txt`` chunks."""
        return self.call(
            "resource_import",
            {
                "doc": doc,
                "files": dict(files),
                "source_ref": source_ref,
                "source_kind": source_kind,
                "allow_degraded": allow_degraded,
            },
        )

    def resource_get(
        self, resource_ids: Sequence[str], *, with_neighbors: bool = False
    ) -> Outcome[dict[str, Any]]:
        return self.call(
            "resource_get",
            {"resource_ids": list(resource_ids), "with_neighbors": with_neighbors},
        )

    def resource_list(
        self, doc: str, *, section: str | None = None
    ) -> Outcome[dict[str, Any]]:
        return self.call("resource_list", {"doc": doc, "section": section})

    def resource_rm(self, doc: str) -> Outcome[dict[str, Any]]:
        return self.call("resource_rm", {"doc": doc})

    def resource_status(self) -> Outcome[dict[str, Any]]:
        return self.call("resource_status")

    def resource_index_status(self) -> Outcome[dict[str, Any]]:
        return self.call("resource_index_status")

    def resource_index_build(
        self, doc: str | None = None, *, wait: bool = False
    ) -> Outcome[dict[str, Any]]:
        return self.call("resource_index_build", {"doc": doc, "wait": wait})

    def resource_index_rebuild(self, doc: str | None = None) -> Outcome[dict[str, Any]]:
        return self.call("resource_index_rebuild", {"doc": doc})

    # --- Persistent pot catalog helpers ---

    def create_pot(self, name: str, *, set_active: bool = True) -> dict[str, Any]:
        return json.loads(self._native.create_pot(name, set_active))

    def list_pots(self) -> list[dict[str, Any]]:
        return json.loads(self._native.list_pots())


class OperationEndpoint:
    """Transport-neutral ``POST /v1/operations`` handler for Python embedding hosts."""

    def __init__(
        self,
        *,
        home_dir: str | Path,
        bearer_token: str,
        host_id: str = "managed-host",
        stateless: bool = True,
        max_request_bytes: int | None = None,
    ) -> None:
        self._native = _native.NativeEndpoint.open(
            str(home_dir),
            bearer_token,
            host_id,
            stateless,
            max_request_bytes,
        )

    def handle(self, body: bytes, headers: Mapping[str, str]) -> EndpointResponse:
        status, resp_headers, resp_body = self._native.handle(
            body, {str(k): str(v) for k, v in headers.items()}
        )
        return EndpointResponse(status=status, headers=resp_headers, body=resp_body)

    async def ahandle(
        self, body: bytes, headers: Mapping[str, str]
    ) -> EndpointResponse:
        return await asyncio.to_thread(self.handle, body, headers)

    def drain_and_stop(self) -> None:
        self._native.drain_and_stop()


def create_engine(
    *,
    pot_id: str = "default",
    home_dir: str | Path | None = None,
    backend: str = "lmdb",
    durability: str = "strict",
    max_open_pots: int = 64,
    memory_budget_mb: int | None = None,
    embedder: str | None = None,
    actor_id: str = "python",
) -> ContextEngine:
    """Create a Rust-backed ``ContextEngine`` (``backend='lmdb'`` or ``'memory'``)."""
    if backend == "memory":
        native = _native.NativeEngine.in_memory()
    elif backend == "lmdb":
        if home_dir is None:
            raise ValueError("home_dir is required when backend='lmdb'")
        native = _native.NativeEngine.open(
            str(home_dir), durability, max_open_pots, memory_budget_mb, embedder
        )
    else:
        raise ValueError(
            f"unsupported backend {backend!r}; expected 'lmdb' or 'memory'"
        )
    return ContextEngine(native, pot_id=pot_id, actor_id=actor_id)


__all__ = [
    "ContextEngine",
    "EndpointResponse",
    "OperationEndpoint",
    "create_engine",
]
