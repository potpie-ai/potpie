"""The fast daemon client, and the typed client finishing what it sent."""

# ruff: noqa: S101 - pytest tests use assertions intentionally.

from __future__ import annotations

import socket
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from potpie_context_engine import Failure, Success
from potpie_context_engine.core.agent_envelope import AgentEnvelope
from potpie_context_engine.requests import SearchRequest

from potpie.daemon.discovery import load_daemon_connection
from potpie.runtime import catalog_snapshot
from potpie.runtime.codec import encode_response
from potpie.runtime import fast_client
from potpie.runtime.fast_client import FastDaemonClient, RecordedExchange, success_value
from potpie.runtime.protocol import HandshakeResult, SuccessResponse
from potpie.runtime.recorded_transport import (
    RECORDED_REQUEST_MISMATCH,
    recorded_engine_client,
)
from potpie.runtime.runtime_endpoint import RuntimeEndpoint
from tests.support.scripted_daemon import DROP, ScriptedDaemon, scripted_daemon

pytestmark = pytest.mark.unit

ENVELOPE = AgentEnvelope(pot_id="pot_1", intent="debugging", items=(), coverage=())
PAYLOAD = {"query": "retry policy", "max_items": 3}
REQUEST = SearchRequest(query="retry policy", max_items=3)


def _answer(_request: dict[str, Any]) -> object:
    response = SuccessResponse(
        protocol_version=3, request_id="-", outcome=Success(ENVELOPE)
    )
    return encode_response(response)["outcome"]


@pytest.fixture
def daemon(tmp_path: Path) -> Iterator[ScriptedDaemon]:
    with scripted_daemon(tmp_path, _answer) as daemon:
        yield daemon


@pytest.fixture
def client(daemon: ScriptedDaemon, tmp_path: Path) -> Iterator[FastDaemonClient]:
    assert catalog_snapshot.store(tmp_path)
    snapshot = catalog_snapshot.load_verified(tmp_path)
    assert snapshot is not None
    connection = load_daemon_connection(tmp_path)
    client = FastDaemonClient(
        endpoint=connection.discovery.endpoint,
        bearer_token=connection.bearer_token,
        expected_instance_id=connection.discovery.instance_id,
        snapshot=snapshot,
    )
    yield client
    client.close()


def _search(client: FastDaemonClient) -> RecordedExchange:
    assert client.handshake()
    prepared = client.prepare("search", selector=("active", None), payload=PAYLOAD)
    return client.dispatch(prepared)


async def _replay(exchange: RecordedExchange) -> Any:
    """The typed client the full CLI finishes ``exchange`` with."""
    typed = recorded_engine_client(exchange)
    assert (await typed.handshake()).ok
    return typed


def _handshake_with(daemon: ScriptedDaemon, **changes: Any) -> None:
    answer = daemon.outcome

    def outcome(request: dict[str, Any]) -> Any:
        result = answer(request)
        if request["operation"] == "daemon.handshake":
            result["value"].update(changes)
        return result

    daemon.outcome = outcome  # type: ignore[method-assign]


@pytest.mark.parametrize(
    "changes",
    [
        {"operation_catalog_fingerprint": "0" * 64},
        {"instance_id": "another-daemon"},
        {"lifecycle_state": "draining"},
        {"protocol_min": 4, "protocol_max": 4},
        {"capabilities": []},
        {"compatibility_ticket": ""},
        {"compatibility_ticket": "  "},
        {"daemon_build": {"version": "9"}},
    ],
    ids=lambda changes: "+".join(changes),
)
def test_a_daemon_that_is_not_exactly_compatible_is_not_sent_an_operation(
    changes: dict[str, Any], daemon: ScriptedDaemon, client: FastDaemonClient
) -> None:
    _handshake_with(daemon, **changes)

    assert client.handshake() is False
    with pytest.raises(RuntimeError):
        client.prepare("search", selector=("active", None), payload=PAYLOAD)
    assert daemon.operations("search") == []


def test_a_success_is_read_from_the_recorded_exchange(
    daemon: ScriptedDaemon, client: FastDaemonClient
) -> None:
    exchange = _search(client)

    assert success_value(exchange) == _answer({})["value"]
    [sent] = daemon.operations("search")
    assert sent["payload"] == PAYLOAD
    assert sent["compatibility_ticket"]


async def test_the_typed_client_finishes_a_recorded_exchange_without_the_socket(
    daemon: ScriptedDaemon, client: FastDaemonClient
) -> None:
    exchange = _search(client)
    received = len(daemon.received)

    outcome = await (await _replay(exchange)).search(REQUEST)

    assert outcome == Success(ENVELOPE)
    assert len(daemon.received) == received


async def test_a_recorded_exchange_answers_only_the_request_that_was_sent(
    daemon: ScriptedDaemon, client: FastDaemonClient
) -> None:
    exchange = _search(client)
    received = len(daemon.received)

    outcome = await (await _replay(exchange)).search(
        SearchRequest(query="another question", max_items=3)
    )

    assert isinstance(outcome, Failure)
    assert outcome.error.code == RECORDED_REQUEST_MISMATCH
    assert outcome.error.details["dispatched"] is True
    assert len(daemon.received) == received


async def test_a_lost_reply_is_replayed_as_lost_not_sent_again(
    daemon: ScriptedDaemon, client: FastDaemonClient
) -> None:
    daemon.answer = lambda _request: DROP
    exchange = _search(client)

    assert exchange.failure_code == "daemon_connection_lost"
    assert success_value(exchange) is None
    outcome = await (await _replay(exchange)).search(REQUEST)

    assert isinstance(outcome, Failure)
    assert outcome.error.code == "daemon_connection_lost"
    assert len(daemon.operations("search")) == 1


@pytest.mark.parametrize(
    "changes",
    [{"request_id": "someone-else"}, {"protocol_version": 3.0}],
    ids=lambda changes: "+".join(changes),
)
def test_an_answer_the_typed_client_would_reject_is_not_a_success(
    changes: dict[str, Any], client: FastDaemonClient
) -> None:
    exchange = _search(client)
    assert isinstance(exchange.operation_response, dict)
    assert success_value(exchange) is not None
    exchange.operation_response.update(changes)

    assert success_value(exchange) is None


@pytest.mark.parametrize(
    "body", [b"not json", b"[" * 200_000], ids=["not json", "nested too deep"]
)
async def test_an_unreadable_answer_is_recorded_as_sent_and_unreadable(
    body: bytes, daemon: ScriptedDaemon, client: FastDaemonClient
) -> None:
    daemon.answer = lambda _request: body
    exchange = _search(client)

    assert exchange.sent
    assert exchange.failure_code == "daemon_response_not_json"
    outcome = await (await _replay(exchange)).search(REQUEST)

    assert isinstance(outcome, Failure)
    assert outcome.error.code == "daemon_response_not_json"
    assert outcome.error.details["dispatched"] is True


async def test_an_operation_no_connection_could_carry_is_recorded_as_not_sent(
    tmp_path: Path,
) -> None:
    assert catalog_snapshot.store(tmp_path)
    snapshot = catalog_snapshot.load_verified(tmp_path)
    assert snapshot is not None
    with scripted_daemon(tmp_path, _answer) as daemon:
        daemon.close_after_reply = True
        connection = load_daemon_connection(tmp_path)
        client = FastDaemonClient(
            endpoint=connection.discovery.endpoint,
            bearer_token=connection.bearer_token,
            expected_instance_id=connection.discovery.instance_id,
            snapshot=snapshot,
        )
        assert client.handshake()
        prepared = client.prepare("search", selector=("active", None), payload=PAYLOAD)
    # The daemon is gone and it closed the handshake's connection.
    exchange = client.dispatch(prepared)
    client.close()

    assert daemon.operations("search") == []
    assert exchange.sent is False
    outcome = await (await _replay(exchange)).search(REQUEST)
    assert isinstance(outcome, Failure)
    assert outcome.error.code == "daemon_unavailable"
    assert outcome.error.details == {"dispatched": False, "outcome_unknown": False}


def test_the_handshake_bound_does_not_apply_to_the_operation(
    daemon: ScriptedDaemon, tmp_path: Path
) -> None:
    def slow(request: dict[str, Any]) -> object:
        time.sleep(0.6)
        return _answer(request)

    daemon.answer = slow
    assert catalog_snapshot.store(tmp_path)
    snapshot = catalog_snapshot.load_verified(tmp_path)
    assert snapshot is not None
    connection = load_daemon_connection(tmp_path)
    client = FastDaemonClient(
        endpoint=connection.discovery.endpoint,
        bearer_token=connection.bearer_token,
        expected_instance_id=connection.discovery.instance_id,
        snapshot=snapshot,
        handshake_timeout_s=0.2,
    )
    assert client.handshake()
    prepared = client.prepare("search", selector=("active", None), payload=PAYLOAD)
    exchange = client.dispatch(prepared)
    client.close()

    assert success_value(exchange) is not None


def test_a_daemon_that_never_answers_the_handshake_is_given_up_on_early(
    tmp_path: Path,
) -> None:
    assert catalog_snapshot.store(tmp_path)
    snapshot = catalog_snapshot.load_verified(tmp_path)
    assert snapshot is not None
    # Connections are accepted by the system and never read.
    with socket.create_server(("127.0.0.1", 0)) as silent:
        client = FastDaemonClient(
            endpoint=RuntimeEndpoint(
                kind="tcp", address="127.0.0.1", port=silent.getsockname()[1]
            ),
            bearer_token="token",  # noqa: S106 - no daemon reads it
            expected_instance_id="instance",
            snapshot=snapshot,
            timeout_s=60.0,
            handshake_timeout_s=0.2,
        )
        started = time.monotonic()
        compatible = client.handshake()
        waited = time.monotonic() - started
        client.close()

    assert not compatible
    # Far below ``timeout_s``, which is what the full client then waits.
    assert waited < 20.0


@pytest.mark.parametrize(
    ("operation", "payload", "answered"),
    [
        ("record", {"record_type": "fix", "summary": "retries need jitter"}, True),
        ("search", PAYLOAD, False),
    ],
    ids=["a write is waited for", "a read is given up on"],
)
def test_only_a_read_stops_waiting_for_a_slow_answer(
    operation: str,
    payload: dict[str, Any],
    answered: bool,
    daemon: ScriptedDaemon,
    tmp_path: Path,
) -> None:
    def slow(request: dict[str, Any]) -> object:
        time.sleep(0.6)
        return _answer(request)

    daemon.answer = slow
    assert catalog_snapshot.store(tmp_path)
    snapshot = catalog_snapshot.load_verified(tmp_path)
    assert snapshot is not None
    connection = load_daemon_connection(tmp_path)
    client = FastDaemonClient(
        endpoint=connection.discovery.endpoint,
        bearer_token=connection.bearer_token,
        expected_instance_id=connection.discovery.instance_id,
        snapshot=snapshot,
        timeout_s=0.2,
    )
    assert client.handshake()
    prepared = client.prepare(operation, selector=("active", None), payload=payload)
    exchange = client.dispatch(prepared)
    client.close()

    assert exchange.sent
    assert len(daemon.operations(operation)) == 1
    if answered:
        assert success_value(exchange) is not None
    else:
        # The same failure the typed transport reports for a read timeout.
        assert exchange.failure_code == "daemon_connection_lost"


def test_the_fast_client_expects_the_fields_the_daemon_sends() -> None:
    # The fast client declines any reply whose fields differ from these sets.
    # A field the daemon adds would turn the fast path off without failing
    # anything, so pin the sets to what the daemon actually encodes.
    handshake = HandshakeResult(
        protocol_min=3,
        protocol_max=3,
        instance_id="instance-1",
        lifecycle_state="ready",
        capabilities=("search",),
        operation_catalog_fingerprint="fingerprint",
        compatibility_ticket="ticket",
    )
    document = encode_response(
        SuccessResponse(protocol_version=3, request_id="-", outcome=Success(handshake))
    )

    assert set(document) == fast_client._RESPONSE_FIELDS
    assert set(document["outcome"]["value"]) == fast_client._HANDSHAKE_FIELDS
