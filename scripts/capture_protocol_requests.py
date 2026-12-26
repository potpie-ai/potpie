"""Record what a released Potpie client puts on the wire for every operation.

Run it with the Python of a venv that holds the release, isolated from this
checkout, so the release's own request types, codec and transport are used::

    <venv>/bin/python -I scripts/capture_protocol_requests.py <output.json>

Each operation is sent twice through the release's HTTP transport to a local
recorder: once with only its defaults and once with every field set. The
recorder keeps the parsed bodies. Request IDs and tickets are fixed values and
the bearer token is never written, so the output holds no credentials and a
second run produces the same file.
"""

from __future__ import annotations

import asyncio
import json
import sys
import threading
import types
from collections.abc import Mapping, Sequence
from dataclasses import MISSING, fields, is_dataclass
from datetime import datetime, timezone
from enum import Enum
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.metadata import version
from pathlib import Path
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints

from potpie.runtime import protocol
from potpie.runtime.operations import (
    ENGINE_OPERATION_CATALOG,
    operation_catalog_fingerprint,
)
from potpie.runtime.resource_manager import ContextSelector, DestructiveIntent
from potpie.runtime.transport import HttpDaemonTransport, RuntimeEndpoint

TICKET = "captured-ticket"
MOMENT = datetime(2026, 1, 2, 3, 4, 5, 678901, tzinfo=timezone.utc)


def sample(annotation: object, name: str) -> object:
    """A value of ``annotation`` that differs from any field's default."""
    origin, args = get_origin(annotation), get_args(annotation)
    if annotation is Any or annotation is object:
        return {"nested": [1, "two", None]}
    if origin in (Union, types.UnionType):
        return sample(next(a for a in args if a is not type(None)), name)
    if origin is Literal:
        return args[-1]
    if origin in (tuple, list, Sequence):
        item = sample(args[0] if args else str, name)
        return [item] if origin is list else (item,)
    if origin in (dict, Mapping):
        return {"key": sample(args[1] if len(args) == 2 else Any, name)}
    if annotation is bool:
        return True
    if annotation is int:
        return 7
    if annotation is float:
        return 0.25
    if annotation is datetime:
        return MOMENT
    if isinstance(annotation, type) and issubclass(annotation, Enum):
        return list(annotation)[-1]
    if isinstance(annotation, type) and is_dataclass(annotation):
        return filled(annotation)
    return f"{name}-value"


def filled(model: type) -> object:
    hints = get_type_hints(model)
    values = {}
    for item in fields(model):
        value = sample(hints[item.name], item.name)
        if item.default is not MISSING and value == item.default:
            value = not value if isinstance(value, bool) else value
        values[item.name] = value
    return model(**values)


def requests() -> list[object]:
    number = protocol.PROTOCOL_VERSION
    found: list[object] = [
        protocol.HandshakeRequest(
            protocol_version=number,
            request_id="handshake",
            payload=protocol.HandshakePayload(),
        ),
        protocol.ShutdownRequest(
            protocol_version=number,
            request_id="shutdown",
            payload=protocol.ShutdownPayload(),
            compatibility_ticket=TICKET,
        ),
    ]
    if hasattr(protocol, "DaemonStatusRequest"):
        found.append(
            protocol.DaemonStatusRequest(
                protocol_version=number,
                request_id="status",
                payload=protocol.DaemonStatusPayload(),
                compatibility_ticket=TICKET,
            )
        )
    selectors = {
        "defaults": ContextSelector(kind="active"),
        "filled": ContextSelector(kind="explicit", value="pot-1"),
    }

    def add(request_type: type, operation: Any, spec: Any) -> None:
        for shape, selector in selectors.items():
            request_id = f"{operation}:{shape}"
            model = spec.request_type
            found.append(
                request_type(
                    protocol_version=number,
                    request_id=request_id,
                    operation=operation,
                    selector=selector,
                    payload=model() if shape == "defaults" else filled(model),
                    destructive_intent=(
                        DestructiveIntent(
                            confirmed=True,
                            operation=str(operation),
                            selector=selector,
                            request_id=request_id,
                        )
                        if spec.destructive
                        else None
                    ),
                    compatibility_ticket=TICKET,
                )
            )

    for operation, spec in ENGINE_OPERATION_CATALOG.items():
        add(protocol.EngineOperationRequest, operation, spec)
    found.append(
        protocol.EngineOperationRequest(
            protocol_version=number,
            request_id="search:repository",
            operation=next(o for o in ENGINE_OPERATION_CATALOG if o == "search"),
            selector=ContextSelector(kind="repository", value="github.com/acme/api"),
            payload=ENGINE_OPERATION_CATALOG["search"].request_type(query="ledger"),
            compatibility_ticket=TICKET,
        )
    )
    try:
        from potpie.runtime.host_operations import HOST_OPERATION_CATALOG
    except ModuleNotFoundError:
        return found
    for operation, spec in HOST_OPERATION_CATALOG.items():
        add(protocol.HostOperationRequest, operation, spec)
    return found


async def capture() -> list[dict[str, Any]]:
    received: list[dict[str, Any]] = []

    class Recorder(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802 - http.server's name
            body = self.rfile.read(int(self.headers["Content-Length"]))
            received.append({"path": self.path, "body": json.loads(body)})
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *_arguments: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Recorder)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    transport = HttpDaemonTransport(
        endpoint=RuntimeEndpoint(
            kind="tcp", address="127.0.0.1", port=server.server_address[1]
        ),
        bearer_token="x" * 43,
    )
    sent = requests()
    try:
        for request in sent:
            try:
                await transport.send(request)
            except protocol.TransportFailure as failure:
                # ``{}`` is no typed answer; only the request matters here.
                if not failure.dispatched:
                    raise
    finally:
        await transport.close()
        server.shutdown()
        server.server_close()
    if len(received) != len(sent):
        raise SystemExit(f"sent {len(sent)} requests, recorded {len(received)}")
    return received


def main() -> None:
    received = asyncio.run(capture())
    if {item["path"] for item in received} != {"/v1/operations"}:
        raise SystemExit("a request left for another path")
    document = {
        "release": version("potpie"),
        "protocol_version": protocol.PROTOCOL_VERSION,
        "operation_catalog_fingerprint": operation_catalog_fingerprint(),
        "requests": [item["body"] for item in received],
    }
    Path(sys.argv[1]).write_text(
        json.dumps(document, indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
