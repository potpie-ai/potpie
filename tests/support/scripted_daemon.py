"""A stand-in local daemon whose answers a test scripts.

It speaks protocol 3 over loopback HTTP with the real discovery and credential
records, so both the typed daemon client and the fast client reach it the way
they reach a daemon. It answers the handshake itself and hands every other
request to the test, and it keeps everything it was sent, which is how a test
counts dispatches.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from potpie.daemon.discovery import (
    canonical_discovery,
    write_daemon_credential,
    write_daemon_discovery,
)
from potpie.runtime.operations import (
    operation_capabilities,
    operation_catalog_fingerprint,
)
from potpie.runtime.runtime_endpoint import RuntimeEndpoint

INSTANCE_ID = "5a1d3c0e-0000-4000-8000-0000000000aa"
BEARER_TOKEN = "scripted-daemon-token-0123456789abcdef-0123456789"
TICKET = "scripted-ticket"

#: Close the connection without answering: the request arrived, the reply did not.
DROP = object()
#: An answer of ``bytes`` is sent as the whole response body, as it is.

Answer = Callable[[dict[str, Any]], Any]


def success(value: object) -> dict[str, object]:
    return {"ok": True, "value": value}


def failure(
    *,
    category: str,
    code: str,
    message: str,
    retry_posture: str = "not_applicable",
) -> dict[str, object]:
    return {
        "ok": False,
        "error": {
            "category": category,
            "code": code,
            "message": message,
            "details": {},
            "recommended_next_action": None,
            "retry_posture": retry_posture,
        },
    }


class ScriptedDaemon:
    """What the stand-in was sent, and how it answers operations."""

    def __init__(self, answer: Answer, *, fingerprint: str | None = None) -> None:
        self.answer = answer
        self.fingerprint = fingerprint or operation_catalog_fingerprint()
        #: ``(request document, User-Agent)`` in arrival order.
        self.received: list[tuple[dict[str, Any], str]] = []
        #: Close each connection after its reply, as a daemon may at any time.
        self.close_after_reply = False

    def operations(self, name: str) -> list[dict[str, Any]]:
        return [
            request for request, _agent in self.received if request["operation"] == name
        ]

    def user_agents(self, name: str) -> list[str]:
        return [
            agent for request, agent in self.received if request["operation"] == name
        ]

    def outcome(self, request: dict[str, Any]) -> Any:
        if request["operation"] == "daemon.handshake":
            return success(
                {
                    "protocol_min": 3,
                    "protocol_max": 3,
                    "instance_id": INSTANCE_ID,
                    "lifecycle_state": "ready",
                    "capabilities": list(operation_capabilities()),
                    "operation_catalog_fingerprint": self.fingerprint,
                    "compatibility_ticket": TICKET,
                }
            )
        return self.answer(request)


@contextmanager
def scripted_daemon(
    home: Path, answer: Answer, *, fingerprint: str | None = None
) -> Iterator[ScriptedDaemon]:
    """Serve ``answer`` and publish discovery for it under ``home``."""
    daemon = ScriptedDaemon(answer, fingerprint=fingerprint)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        # A connection that a client left open must not hold up the close.
        timeout = 5

        def do_POST(self) -> None:  # noqa: N802 - http.server's name
            length = int(self.headers.get("Content-Length", "0"))
            sent = self.rfile.read(length)
            # A daemon answers only its operations path, and only its bearer.
            if self.path != "/v1/operations":
                self.send_error(404)
                return
            if self.headers.get("Authorization") != f"Bearer {BEARER_TOKEN}":
                self.send_error(401)
                return
            request = json.loads(sent)
            daemon.received.append((request, self.headers.get("User-Agent", "")))
            outcome = daemon.outcome(request)
            if outcome is DROP:
                self.close_connection = True
                self.connection.close()
                return
            body = (
                outcome
                if isinstance(outcome, bytes)
                else json.dumps(
                    {
                        "protocol_version": request["protocol_version"],
                        "request_id": request["request_id"],
                        "outcome": outcome,
                    }
                ).encode()
            )
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            if daemon.close_after_reply:
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_arguments: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    # Closing the server waits for every request it is still handling. A
    # handler that outlived the daemon reported its client's hang-up on the
    # stderr of whichever test ran next in the same process.
    server.daemon_threads = False
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
    )
    thread.start()
    try:
        home.mkdir(parents=True, exist_ok=True)
        home.chmod(0o700)
        write_daemon_credential(home, BEARER_TOKEN)
        write_daemon_discovery(
            home,
            canonical_discovery(
                home=home,
                instance_id=INSTANCE_ID,
                pid=1,
                endpoint=RuntimeEndpoint(
                    kind="tcp", address="127.0.0.1", port=server.server_address[1]
                ),
            ),
        )
        yield daemon
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


__all__ = [
    "BEARER_TOKEN",
    "DROP",
    "INSTANCE_ID",
    "TICKET",
    "ScriptedDaemon",
    "failure",
    "scripted_daemon",
    "success",
]
