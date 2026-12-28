"""A small synchronous daemon client for ``resolve``, ``search`` and ``record``.

It speaks the same protocol as :class:`~potpie.runtime.clients.DaemonEngineClient`:
one authenticated handshake with this install's catalog fingerprint, then one
operation envelope carrying the ticket. It differs in what it loads. The
fingerprint comes from a verified :mod:`~potpie.runtime.catalog_snapshot`
instead of the catalog, the transport is ``http.client`` instead of an async
HTTP stack, and only the two result types these operations return are
imported.

It answers one case: a compatible daemon returning a success it can decode.
For everything else it reports nothing itself. Before the operation is sent
it declines, and the caller runs the full client. After the operation is
sent it hands back the :class:`RecordedExchange`, which the full client
replays through its own decoding and error handling (see
:mod:`~potpie.runtime.recorded_transport`), so the request is never sent
twice and no failure is described by two implementations.
"""

from __future__ import annotations

import http.client
import json
import socket
import uuid
from typing import Any

from potpie.runtime.catalog_snapshot import CatalogSnapshot
from potpie.runtime.protocol_version import (
    PROTOCOL_MAX_VERSION,
    PROTOCOL_MIN_VERSION,
    PROTOCOL_VERSION,
)
from potpie.runtime.runtime_endpoint import RuntimeEndpoint

HANDSHAKE_OPERATION = "daemon.handshake"
OPERATIONS_PATH = "/v1/operations"

_RESPONSE_FIELDS = frozenset({"protocol_version", "request_id", "outcome"})
_HANDSHAKE_FIELDS = frozenset(
    {
        "protocol_min",
        "protocol_max",
        "instance_id",
        "lifecycle_state",
        "capabilities",
        "operation_catalog_fingerprint",
        "compatibility_ticket",
    }
)


class RecordedExchange:
    """One handshake and one operation, exactly as they crossed the socket.

    ``operation_response`` is the parsed response body. ``failure_code`` is
    set instead when no usable body came back after the operation request
    left: the daemon may have acted on it. ``sent`` is ``False`` only when
    the request is known not to have left, because no connection could be
    opened for it.
    """

    __slots__ = (
        "expected_instance_id",
        "failure_code",
        "handshake_request",
        "handshake_response",
        "operation_request",
        "operation_response",
        "sent",
    )

    def __init__(
        self,
        *,
        expected_instance_id: str,
        handshake_request: dict[str, Any],
        handshake_response: dict[str, Any],
        operation_request: dict[str, Any],
    ) -> None:
        self.expected_instance_id = expected_instance_id
        self.handshake_request = handshake_request
        self.handshake_response = handshake_response
        self.operation_request = operation_request
        self.operation_response: object = None
        self.failure_code: str | None = None
        self.sent = True


class PreparedOperation:
    """An encoded operation request that has not been sent yet."""

    __slots__ = ("body", "exchange")

    def __init__(self, *, body: bytes, exchange: RecordedExchange) -> None:
        self.body = body
        self.exchange = exchange


class FastDaemonClient:
    """Handshake once, send one context operation, keep what was exchanged.

    ``timeout_s`` bounds every step except the wait for a write's answer, as
    in :class:`~potpie.runtime.transport.HttpDaemonTransport`: a write keeps
    running in the daemon after a client stops waiting, so giving up would
    only turn a long write into an unknown outcome.

    ``handshake_timeout_s`` bounds the handshake alone. A caller that gets no
    handshake hands the command to the full client, which waits ``timeout_s``
    for its own. A daemon that never answers would otherwise cost the user
    both waits. Nothing but the handshake is sent by then, so giving up early
    loses only speed.
    """

    def __init__(
        self,
        *,
        endpoint: RuntimeEndpoint,
        bearer_token: str,
        expected_instance_id: str,
        snapshot: CatalogSnapshot,
        timeout_s: float = 30.0,
        handshake_timeout_s: float = 5.0,
    ) -> None:
        self._endpoint = endpoint
        self._bearer_token = bearer_token
        self._expected_instance_id = expected_instance_id
        self._snapshot = snapshot
        self._timeout_s = timeout_s
        self._connection = _connection(endpoint, min(handshake_timeout_s, timeout_s))
        self._handshake_request: dict[str, Any] | None = None
        self._handshake_response: dict[str, Any] | None = None
        self._ticket: str | None = None

    def close(self) -> None:
        try:
            self._connection.close()
        except OSError:
            pass

    def handshake(self) -> bool:
        """``True`` when the daemon serves exactly this install's catalog.

        Anything short of that is ``False``, whatever the reason: the full
        client names it. Nothing but the handshake has been sent.
        """
        request = {
            "protocol_version": PROTOCOL_VERSION,
            "request_id": str(uuid.uuid4()),
            "operation": HANDSHAKE_OPERATION,
            "payload": {
                "client_protocol_min": PROTOCOL_MIN_VERSION,
                "client_protocol_max": PROTOCOL_MAX_VERSION,
                "expected_instance_id": self._expected_instance_id,
                "client_operation_catalog_fingerprint": self._snapshot.fingerprint,
            },
        }
        try:
            response = json.loads(self._post(request))
        except (OSError, http.client.HTTPException, ValueError, RecursionError):
            return False
        value = _success_value(response, request)
        if not isinstance(value, dict) or set(value) != _HANDSHAKE_FIELDS:
            return False
        capabilities = value["capabilities"]
        ticket = value["compatibility_ticket"]
        if (
            value["instance_id"] != self._expected_instance_id
            or value["lifecycle_state"] != "ready"
            or not _is_int(value["protocol_min"])
            or not _is_int(value["protocol_max"])
            or not value["protocol_min"] <= PROTOCOL_VERSION <= value["protocol_max"]
            or value["operation_catalog_fingerprint"] != self._snapshot.fingerprint
            or not isinstance(ticket, str)
            or not ticket.strip()
            or not isinstance(capabilities, list)
            or not all(isinstance(item, str) for item in capabilities)
            or not self._snapshot.capabilities <= set(capabilities)
        ):
            return False
        self._handshake_request = request
        self._handshake_response = response
        self._ticket = ticket
        # The daemon answers, so the operation gets the full bound.
        self._connection.timeout = self._timeout_s
        if self._connection.sock is not None:
            self._connection.sock.settimeout(self._timeout_s)
        return True

    def prepare(
        self,
        operation: str,
        *,
        selector: tuple[str, str | None],
        payload: dict[str, Any],
    ) -> PreparedOperation:
        """Build and encode one operation request. Sends nothing.

        Raises when there was no compatible handshake or the payload cannot
        be encoded, which is the last point a caller may still turn back.
        """
        if (
            self._ticket is None
            or self._handshake_request is None
            or self._handshake_response is None
        ):
            raise RuntimeError("a compatible handshake is required")
        kind, value = selector
        request = {
            "protocol_version": PROTOCOL_VERSION,
            "request_id": str(uuid.uuid4()),
            "operation": operation,
            "selector": {"kind": kind, "value": value},
            "payload": payload,
            "destructive_intent": None,
            "compatibility_ticket": self._ticket,
        }
        return PreparedOperation(
            body=_encode(request),
            exchange=RecordedExchange(
                expected_instance_id=self._expected_instance_id,
                handshake_request=self._handshake_request,
                handshake_response=self._handshake_response,
                operation_request=request,
            ),
        )

    def dispatch(self, prepared: PreparedOperation) -> RecordedExchange:
        """Send the prepared operation once and record what came back.

        Never raises an ``Exception``. When the daemon closed the handshake's
        connection and no new one can be opened, nothing left this process
        and the exchange says so (``sent`` is ``False``). From the first byte
        on the daemon may have acted, so a lost connection or an unreadable
        body is recorded as the dispatched failure the typed transport
        reports for it.
        """
        exchange = prepared.exchange
        try:
            if self._connection.sock is None:
                self._connection.connect()
        except Exception:  # noqa: BLE001 - no connection, so nothing was sent.
            exchange.failure_code = "daemon_unavailable"
            exchange.sent = False
            return exchange
        operation = exchange.operation_request["operation"]
        try:
            raw = self._post_body(
                prepared.body,
                wait_for_answer=operation not in self._snapshot.read_operations,
            )
        except (OSError, http.client.HTTPException):
            exchange.failure_code = "daemon_connection_lost"
            return exchange
        except Exception:  # noqa: BLE001 - still dispatched, still recorded.
            exchange.failure_code = "daemon_transport_failed"
            return exchange
        try:
            exchange.operation_response = json.loads(raw)
        except (ValueError, RecursionError):
            exchange.failure_code = "daemon_response_not_json"
        return exchange

    def _post(self, document: dict[str, Any]) -> bytes:
        return self._post_body(_encode(document))

    def _post_body(self, body: bytes, *, wait_for_answer: bool = False) -> bytes:
        self._connection.request(
            "POST",
            OPERATIONS_PATH,
            body=body,
            headers={
                "Authorization": f"Bearer {self._bearer_token}",
                "Content-Type": "application/json",
            },
        )
        if wait_for_answer and self._connection.sock is not None:
            # The request is out. Connecting and sending were bounded; the
            # answer is waited for.
            self._connection.sock.settimeout(None)
        return self._connection.getresponse().read()


def success_value(exchange: RecordedExchange) -> object:
    """The operation's result value, or ``None`` unless it is a plain success.

    ``None`` covers a typed failure, a lost connection and every malformed
    envelope alike. The full client tells them apart.
    """
    if exchange.failure_code is not None:
        return None
    return _success_value(exchange.operation_response, exchange.operation_request)


def _success_value(response: object, request: dict[str, Any]) -> object:
    if not isinstance(response, dict) or set(response) != _RESPONSE_FIELDS:
        return None
    if (
        response["request_id"] != request["request_id"]
        # ``3.0 == 3`` in JSON as in Python; the typed decoder wants an integer.
        or not _is_int(response["protocol_version"])
        or response["protocol_version"] != request["protocol_version"]
    ):
        return None
    outcome = response["outcome"]
    if (
        not isinstance(outcome, dict)
        or outcome.get("ok") is not True
        or set(outcome) != {"ok", "value"}
    ):
        return None
    return outcome["value"]


def _encode(document: dict[str, Any]) -> bytes:
    # The same body ``codec.encode_http_body`` produces.
    return json.dumps(
        document, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


class _UnixConnection(http.client.HTTPConnection):
    """HTTP over the daemon's private Unix socket."""

    def __init__(self, path: str, timeout: float) -> None:
        super().__init__("localhost", timeout=timeout)
        self._path = path

    def connect(self) -> None:
        connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        connection.settimeout(self.timeout)
        try:
            connection.connect(self._path)
        except BaseException:
            connection.close()
            raise
        self.sock = connection


def _connection(
    endpoint: RuntimeEndpoint, timeout: float
) -> http.client.HTTPConnection:
    if endpoint.kind == "uds":
        return _UnixConnection(endpoint.address, timeout)
    return http.client.HTTPConnection(endpoint.address, endpoint.port, timeout=timeout)


__all__ = [
    "HANDSHAKE_OPERATION",
    "FastDaemonClient",
    "PreparedOperation",
    "RecordedExchange",
    "success_value",
]
