from __future__ import annotations

# ruff: noqa: S101 - pytest unit tests use assertions intentionally.

import dataclasses
from dataclasses import dataclass

import pytest

from potpie.runtime import (
    ENGINE_OPERATION_CATALOG,
    PROTOCOL_VERSION,
    AuthenticationError,
    ContextSelector,
    DaemonInternalError,
    DaemonStatusPayload,
    DaemonStatusRequest,
    DaemonStatusResult,
    EngineOperation,
    EngineOperationRequest,
    FailureResponse,
    HandshakePayload,
    HandshakeRequest,
    HandshakeResult,
    ProtocolError,
    ShutdownPayload,
    ShutdownRequest,
    ShutdownResult,
    SuccessResponse,
    decode_request,
    decode_response,
    encode_request,
    encode_response,
    operation_capabilities,
    operation_catalog_fingerprint,
)
from potpie.runtime.operations import _type_schema
from potpie_context_engine.core.graph_restore import RestorePlan
from potpie_context_engine.requests import EngineRequest
from potpie_context_engine import DomainError, Failure, Success
from potpie_context_engine.core.agent_envelope import (
    AgentEnvelope,
    CoverageReport,
    EvidenceItem,
)
from potpie_context_engine.requests import SearchRequest


@pytest.mark.parametrize("operation", list(EngineOperation))
def test_every_engine_operation_round_trips_without_python_class_identity(
    operation: EngineOperation,
) -> None:
    request_type = ENGINE_OPERATION_CATALOG[operation].request_type
    request = EngineOperationRequest(
        protocol_version=PROTOCOL_VERSION,
        request_id=f"request-{operation.value}",
        operation=operation,
        selector=ContextSelector(kind="explicit", value="context-a"),
        payload=request_type(),
    )

    document = encode_request(request)
    decoded = decode_request(document)

    assert "class" not in str(document).lower()
    assert "module" not in document
    assert isinstance(decoded, Success)
    assert decoded.value == request


def test_the_callers_repository_travels_only_when_set() -> None:
    """A request sent from inside a checkout names its repository; one that
    names none carries no key, so a host that predates the field still
    accepts it."""
    request = EngineOperationRequest(
        protocol_version=PROTOCOL_VERSION,
        request_id="search-1",
        operation=EngineOperation.SEARCH,
        selector=ContextSelector(kind="explicit", value="context-a"),
        payload=SearchRequest(query="typed"),
        repository="github.com/acme/checkout",
    )

    document = encode_request(request)
    decoded = decode_request(document)

    assert document["repository"] == "github.com/acme/checkout"
    assert isinstance(decoded, Success) and decoded.value == request
    plain = encode_request(dataclasses.replace(request, repository=None))
    assert "repository" not in plain


def test_the_daemon_handshake_covers_every_optional_request_field() -> None:
    """A daemon refuses a request field it predates, so the catalog
    fingerprint names every optional one: a new field changes the
    fingerprint and the older daemon fails the handshake instead."""
    from potpie.runtime.operations import ENVELOPE_OPTIONAL_FIELDS

    optional = {
        field.name
        for field in dataclasses.fields(EngineOperationRequest)
        if field.default is None and field.name != "compatibility_ticket"
    }
    assert optional == ENVELOPE_OPTIONAL_FIELDS


@pytest.mark.parametrize(
    "protocol_request",
    [
        HandshakeRequest(
            protocol_version=PROTOCOL_VERSION,
            request_id="handshake-1",
            payload=HandshakePayload(expected_instance_id="instance-1"),
        ),
        ShutdownRequest(
            protocol_version=PROTOCOL_VERSION,
            request_id="shutdown-1",
            payload=ShutdownPayload(reason="test"),
        ),
        DaemonStatusRequest(
            protocol_version=PROTOCOL_VERSION,
            request_id="status-1",
            payload=DaemonStatusPayload(),
        ),
    ],
)
def test_control_requests_round_trip(protocol_request: object) -> None:
    document = encode_request(protocol_request)  # type: ignore[arg-type]
    decoded = decode_request(document)

    assert isinstance(decoded, Success)
    assert decoded.value == protocol_request


def test_engine_success_response_round_trips_to_the_catalog_result_type() -> None:
    request = EngineOperationRequest(
        protocol_version=PROTOCOL_VERSION,
        request_id="search-1",
        operation=EngineOperation.SEARCH,
        selector=ContextSelector(kind="explicit", value="context-a"),
        payload=SearchRequest(query="typed"),
    )
    result = AgentEnvelope(
        pot_id="context-a",
        intent="search",
        items=(
            EvidenceItem(
                include="raw_graph",
                candidate_key="claim-1",
                score=0.9,
                payload={"summary": "typed"},
                coverage_status="complete",
            ),
        ),
        coverage=(CoverageReport(include="raw_graph", status="complete"),),
    )
    response = SuccessResponse(
        protocol_version=PROTOCOL_VERSION,
        request_id=request.request_id,
        outcome=Success(result),
    )

    decoded = decode_response(encode_response(response), request=request)

    assert isinstance(decoded, Success)
    assert decoded.value == response
    assert isinstance(decoded.value.outcome.value, AgentEnvelope)


def test_handshake_success_response_round_trips_to_typed_result() -> None:
    request = HandshakeRequest(
        protocol_version=PROTOCOL_VERSION,
        request_id="handshake-1",
        payload=HandshakePayload(expected_instance_id="instance-1"),
    )
    result = HandshakeResult(
        protocol_min=1,
        protocol_max=1,
        instance_id="instance-1",
        lifecycle_state="ready",
        capabilities=operation_capabilities(),
        operation_catalog_fingerprint=operation_catalog_fingerprint(),
        compatibility_ticket="test-ticket",
    )
    response = SuccessResponse(
        protocol_version=PROTOCOL_VERSION,
        request_id=request.request_id,
        outcome=Success(result),
    )

    decoded = decode_response(encode_response(response), request=request)

    assert isinstance(decoded, Success)
    assert decoded.value == response


def test_shutdown_success_response_round_trips_to_typed_result() -> None:
    request = ShutdownRequest(
        protocol_version=PROTOCOL_VERSION,
        request_id="shutdown-1",
        payload=ShutdownPayload(),
    )
    response = SuccessResponse(
        protocol_version=PROTOCOL_VERSION,
        request_id=request.request_id,
        outcome=Success(ShutdownResult(accepted=True)),
    )

    decoded = decode_response(encode_response(response), request=request)

    assert isinstance(decoded, Success)
    assert decoded.value == response


def test_daemon_status_success_response_round_trips_to_typed_result() -> None:
    request = DaemonStatusRequest(
        protocol_version=PROTOCOL_VERSION,
        request_id="status-1",
        payload=DaemonStatusPayload(),
    )
    response = SuccessResponse(
        protocol_version=PROTOCOL_VERSION,
        request_id=request.request_id,
        outcome=Success(
            DaemonStatusResult(
                instance_id="instance-1",
                pid=42,
                lifecycle_state="ready",
                backend_profile="embedded",
                ui_url="http://127.0.0.1:8765",
            )
        ),
    )

    decoded = decode_response(encode_response(response), request=request)

    assert isinstance(decoded, Success)
    assert decoded.value == response


@pytest.mark.parametrize(
    "error",
    [
        AuthenticationError(code="bad_token", message="bad token"),
        DomainError(code="bad_query", message="bad query"),
        ProtocolError(code="bad_envelope", message="bad envelope"),
        DaemonInternalError(code="defect", message="internal failure"),
    ],
)
def test_failure_response_preserves_structural_error_category(error: object) -> None:
    request = EngineOperationRequest(
        protocol_version=PROTOCOL_VERSION,
        request_id="search-1",
        operation=EngineOperation.SEARCH,
        selector=ContextSelector(kind="explicit", value="context-a"),
        payload=ENGINE_OPERATION_CATALOG[EngineOperation.SEARCH].request_type(),
    )
    response = FailureResponse(
        protocol_version=PROTOCOL_VERSION,
        request_id=request.request_id,
        outcome=Failure(error),  # type: ignore[arg-type]
    )

    decoded = decode_response(encode_response(response), request=request)

    assert isinstance(decoded, Success)
    assert decoded.value == response


@pytest.mark.parametrize(
    ("document", "code"),
    [
        ({}, "request_envelope_malformed"),
        (
            {
                "protocol_version": 1,
                "request_id": "request-1",
                "operation": "not.registered",
                "payload": {},
            },
            "operation_unknown",
        ),
        (
            {
                "protocol_version": 1,
                "request_id": "request-1",
                "operation": "search",
                "selector": {"kind": "explicit", "value": "context-a"},
                "payload": {},
                "unexpected": True,
            },
            "request_envelope_malformed",
        ),
    ],
)
def test_malformed_or_unknown_request_is_typed_protocol_failure(
    document: dict[str, object], code: str
) -> None:
    outcome = decode_request(document)

    assert isinstance(outcome, Failure)
    assert outcome.error.code == code


def test_response_requires_exactly_one_outcome_shape() -> None:
    request = HandshakeRequest(
        protocol_version=1,
        request_id="handshake-1",
        payload=HandshakePayload(),
    )
    malformed = {
        "protocol_version": 1,
        "request_id": "handshake-1",
        "outcome": {"ok": True, "value": {}, "error": {}},
    }

    outcome = decode_response(malformed, request=request)

    assert isinstance(outcome, Failure)
    assert outcome.error.code == "response_envelope_malformed"


def test_wire_schema_descriptor_changes_for_field_and_type_drift() -> None:
    @dataclass(frozen=True)
    class Original:
        value: str

    @dataclass(frozen=True)
    class FieldAdded:
        value: str
        count: int = 0

    @dataclass(frozen=True)
    class TypeChanged:
        value: int

    original = _type_schema(Original)

    assert _type_schema(FieldAdded) != original
    assert _type_schema(TypeChanged) != original


def test_no_operation_request_can_carry_a_server_only_restore_type() -> None:
    """Restore plans, records and previews are rebuilt and checked server-side.

    A request type that could hold one would let a caller choose what a
    rollback writes, so none may reference them, however deeply.
    """
    from potpie.runtime.operations import _server_only_types, request_wire_types

    server_only = _server_only_types()
    for operation, spec in ENGINE_OPERATION_CATALOG.items():
        assert not request_wire_types(spec.request_type) & server_only, operation


@dataclass(frozen=True, slots=True)
class _SmugglingRequest(EngineRequest):
    plans: tuple[RestorePlan, ...] = ()


def test_the_wire_type_walk_sees_a_nested_restore_plan() -> None:
    from potpie.runtime.operations import _server_only_types, request_wire_types

    found = request_wire_types(_SmugglingRequest) & _server_only_types()

    assert RestorePlan in found
    assert {kind.__name__ for kind in found} >= {"RestoreRecord", "JournalRecord"}


@pytest.mark.parametrize(
    ("payload", "code"),
    [
        # A field the request type does not declare is named, not dropped.
        (
            {"preview_id": "rollback-preview:1", "plan": {"records": []}},
            "request_fields_unsupported",
        ),
        (
            {"preview_id": {"type": "RestorePlan", "value": {}}},
            "operation_payload_malformed",
        ),
        (
            {
                "preview_id": {
                    "__type__": "dataclass",
                    "class": "potpie_context_engine.core.graph_restore:RestorePlan",
                    "value": {},
                }
            },
            "operation_payload_malformed",
        ),
    ],
)
def test_restore_payloads_are_refused_by_the_typed_codec(payload, code) -> None:
    from potpie_context_engine.requests import ApplyPreviewRequest

    document = encode_request(
        EngineOperationRequest(
            protocol_version=PROTOCOL_VERSION,
            request_id="apply-1",
            operation=EngineOperation.APPLY_PREVIEW,
            selector=ContextSelector(kind="explicit", value="context-a"),
            payload=ApplyPreviewRequest(preview_id="rollback-preview:1"),
        )
    )
    document["payload"] = payload

    decoded = decode_request(document)

    assert isinstance(decoded, Failure)
    assert decoded.error.code == code
