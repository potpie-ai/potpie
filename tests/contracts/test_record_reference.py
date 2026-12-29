"""What the Python engine makes of a record, frozen for the Rust port.

``record_cases.json`` holds record requests, each with the ID, the operations
and the lowered write, or the refusal, that the reference gives. The Rust test
``crates/potpie-core/tests/record_reference.rs`` reads the same file. After a
deliberate change, or to answer a new input::

    uv run python -m tests.contracts.test_record_reference
"""

# ruff: noqa: S101 - pytest contract tests use assertions intentionally.

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from potpie_context_engine.core.agent_context_port import (
    build_context_record_source_id,
)
from potpie_context_engine.core.entity_canonicalization import (
    canonicalize_reconciliation_plan,
)
from potpie_context_engine.core.ports.agent_context import RecordRequest
from potpie_context_engine.core.record_to_semantic import record_to_semantic_request
from potpie_context_engine.core.semantic_mutation_lowering import (
    lower_semantic_request,
)
from potpie_context_engine.core.semantic_mutation_validator import (
    validate_semantic_request,
)
from potpie_context_engine.core.semantic_mutations import SemanticMutationRequest

CASES = Path(__file__).with_name("record_cases.json")
NOW = datetime(2026, 1, 2, 3, 4, 5, 6, tzinfo=timezone.utc)


def write(request: SemanticMutationRequest) -> dict[str, Any] | None:
    """The entities and claims that the request writes, unless it is invalid."""
    plan = validate_semantic_request(request)
    if not plan.ok:
        return None
    plan.prepared_at = NOW
    batch = lower_semantic_request(request, plan).batch
    canonicalize_reconciliation_plan(batch)
    return {
        "entities": {
            one.entity_key: {"labels": list(one.labels), "properties": one.properties}
            for one in batch.entity_upserts
        },
        "claims": [
            {
                "subject": one.from_entity_key,
                "predicate": one.edge_type,
                "object": one.to_entity_key,
                "properties": one.properties,
            }
            for one in batch.edge_upserts
        ],
    }


def answer(given: dict[str, Any]) -> dict[str, Any]:
    source_id = build_context_record_source_id(
        record_type=given["record_type"],
        summary=given["summary"],
        scope=given["scope"],
        source_refs=given["source_refs"],
        idempotency_key=given["idempotency_key"],
        details=given["details"],
    )
    # The port keeps a retry key without the space around it.
    key = (given["idempotency_key"] or "").strip() or None
    request = RecordRequest(
        **{
            **given,
            "source_refs": tuple(given["source_refs"]),
            "idempotency_key": key,
        },
    )
    try:
        semantic = record_to_semantic_request(
            request, record_type=given["record_type"], source_id=source_id
        )
    except ValueError as exc:
        return {"id": source_id, "error": str(exc)}
    return {
        "id": source_id,
        "operations": [dict(op.raw) for op in semantic.operations],
        "write": write(semantic),
    }


def test_the_frozen_answers_are_the_engines() -> None:
    for case in json.loads(CASES.read_text(encoding="utf-8")):
        assert answer(case["given"]) == case["answer"], case["name"]


if __name__ == "__main__":
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    for case in cases:
        case["answer"] = answer(case["given"])
    CASES.write_text(
        json.dumps(cases, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
