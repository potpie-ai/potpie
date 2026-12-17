"""Finish, with the typed client, an exchange another client already had.

:class:`~potpie.runtime.fast_client.FastDaemonClient` sends one operation and
handles only its plain success. Every other outcome is finished here: a
:class:`~potpie.runtime.clients.DaemonEngineClient` is given a transport that
returns the recorded bodies instead of using the socket, so the typed decoder,
the unknown-outcome rule for a mutation whose connection was lost, and every
error message stay the ones the typed client already has.

Nothing is ever sent from here. The transport answers only the two requests
that were recorded, and only when the typed client builds them identically;
any other request is a dispatched transport failure, never a second attempt.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable

from potpie.runtime.clients import DaemonEngineClient
from potpie.runtime.codec import encode_request, response_from_document
from potpie.runtime.fast_client import RecordedExchange
from potpie.runtime.protocol import (
    HandshakeRequest,
    ProtocolRequest,
    ProtocolResponse,
    TransportFailure,
)
from potpie.runtime.resource_manager import ContextSelector

#: The recorded request is not the one the typed client would have sent.
RECORDED_REQUEST_MISMATCH = "recorded_request_mismatch"


class RecordedTransport:
    """Answer the recorded handshake and operation; refuse anything else."""

    def __init__(self, exchange: RecordedExchange) -> None:
        self._exchange = exchange

    async def send(self, request: ProtocolRequest) -> ProtocolResponse:
        exchange = self._exchange
        if isinstance(request, HandshakeRequest):
            _require_same(request, exchange.handshake_request)
            return response_from_document(exchange.handshake_response, request=request)
        _require_same(request, exchange.operation_request)
        if exchange.failure_code is not None:
            raise TransportFailure(code=exchange.failure_code, dispatched=exchange.sent)
        return response_from_document(exchange.operation_response, request=request)


def recorded_engine_client(exchange: RecordedExchange) -> DaemonEngineClient:
    """A typed client bound to the recorded selector that replays ``exchange``.

    It reuses the recorded request IDs, in order, so each recorded response
    passes the same correlation check it would have passed on the socket.
    """
    selector = exchange.operation_request["selector"]
    return DaemonEngineClient(
        selector=ContextSelector(kind=selector["kind"], value=selector["value"]),
        transport=RecordedTransport(exchange),
        expected_instance_id=exchange.expected_instance_id,
        request_id_factory=_recorded_request_ids(exchange),
    )


def _recorded_request_ids(exchange: RecordedExchange) -> Callable[[], str]:
    recorded = iter(
        (
            exchange.handshake_request["request_id"],
            exchange.operation_request["request_id"],
        )
    )

    def next_request_id() -> str:
        # A third request has no recorded answer; a fresh ID makes sure it
        # matches none.
        return next(recorded, None) or str(uuid.uuid4())

    return next_request_id


def _require_same(request: ProtocolRequest, recorded: dict[str, object]) -> None:
    if _plain(encode_request(request)) != _plain(recorded):
        raise TransportFailure(code=RECORDED_REQUEST_MISMATCH, dispatched=True)


def _plain(document: object) -> object:
    return json.loads(json.dumps(document, sort_keys=True))


__all__ = [
    "RECORDED_REQUEST_MISMATCH",
    "RecordedTransport",
    "recorded_engine_client",
]
