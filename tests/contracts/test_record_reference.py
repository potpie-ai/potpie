"""What the Python engine makes of a record, frozen for the Rust port.

``record_cases.json`` holds record requests, each with the ID and operations,
or the refusal, that the reference gives. The Rust test
``crates/potpie-core/tests/record_reference.rs`` reads the same file. After a
deliberate change, or to answer a new input::

    uv run python -m tests.contracts.test_record_reference
"""

# ruff: noqa: S101 - pytest contract tests use assertions intentionally.

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from potpie_context_engine.core.agent_context_port import (
    build_context_record_source_id,
)
from potpie_context_engine.core.ports.agent_context import RecordRequest
from potpie_context_engine.core.record_to_semantic import record_to_semantic_request

CASES = Path(__file__).with_name("record_cases.json")


def answer(given: dict[str, Any]) -> dict[str, Any]:
    source_id = build_context_record_source_id(
        record_type=given["record_type"],
        summary=given["summary"],
        scope=given["scope"],
        source_refs=given["source_refs"],
        idempotency_key=given["idempotency_key"],
        details=given["details"],
    )
    request = RecordRequest(
        **{**given, "source_refs": tuple(given["source_refs"])},
    )
    try:
        semantic = record_to_semantic_request(
            request, record_type=given["record_type"], source_id=source_id
        )
    except ValueError as exc:
        return {"id": source_id, "error": str(exc)}
    return {"id": source_id, "operations": [dict(op.raw) for op in semantic.operations]}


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
