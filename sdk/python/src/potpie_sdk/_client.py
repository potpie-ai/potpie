"""Protocol 3 of Potpie over HTTP. ``spec/rust-port/protocol.md`` defines it."""

from __future__ import annotations

import http.client
import ipaddress
import json
import os
import shutil
import socket
import stat
import subprocess
import threading
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import date
from http import HTTPStatus
from pathlib import Path
from typing import Any, Literal, Union
from urllib.parse import urlsplit

PROTOCOL = 3
# The catalog of Potpie 2.1.0. A daemon of that release asks for it, and a
# native one does not.
CATALOG_FINGERPRINT = "56c78985c175f30d68e0a2a92b6517bb0baf809646d59292304cb480c1d51b0b"
INSTALL = (
    "install Potpie as https://docs.potpie.ai/products/potpie/installation/ "
    "describes, then run 'potpie setup'"
)
# How a daemon refuses the token or the ticket of the one before it. It checks
# both before it runs anything.
RESTARTED = ("daemon_authentication_failed", "compatibility_ticket_invalid")
DISCOVERY_SCHEMA = 1
MAX_REQUEST_BYTES = 64 << 20
# These change nothing, so a caller can safely repeat them (PRO-14).
READS = frozenset(
    """
    catalog commit_show commit_status commits data_plane_status describe
    graph_slice history host.grant_list host.pot_list host.pot_status
    host.source_list host.whoami inbox_list inbox_show inspect journal_status
    neighborhood processing_status quality read resolve resource_get
    resource_index_status resource_list resource_status search search_entities
    verify_commit
    """.split()
)


@dataclass(frozen=True)
class Error:
    """Why an operation failed.

    With ``retry_posture == "unknown"``, a change may have happened. Look before
    you run the operation again.
    """

    code: str
    message: str
    details: Mapping[str, Any] = field(default_factory=dict)
    recommended_next_action: str | None = None
    retry_posture: str = "not_applicable"
    category: str = "protocol_transport"


@dataclass(frozen=True)
class Success:
    value: dict[str, Any]
    ok: Literal[True] = True


@dataclass(frozen=True)
class Failure:
    error: Error
    ok: Literal[False] = False


Outcome = Union[Success, Failure]


class _Failed(Exception):
    def __init__(self, error: Error) -> None:
        super().__init__(error.message)
        self.error = error


class _NothingSent(Exception):
    """No connection opened, so no operation ran."""


class _UnixConnection(http.client.HTTPConnection):
    def __init__(self, path: str, timeout: float) -> None:
        super().__init__("localhost", timeout=timeout)
        self._path = path

    def connect(self) -> None:
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self._path)


@dataclass(frozen=True)
class _Session:
    """A daemon after its handshake. A restart of the daemon ends it."""

    transport: Mapping[str, Any]
    token: str
    ticket: str = ""
    capabilities: frozenset[str] = frozenset()


class PotpieClient:
    """Calls one pot. Threads can share a client.

    ``pot`` is a name or an ID. ``repository`` is a remote URL, and selects the
    pot of that repository. If no pot has it, every call fails with
    ``repository_not_registered``. Without both, the active pot is used.

    With ``url`` and ``token`` the client calls that managed host. Otherwise it
    calls the daemon of ``home``, which is ``$CONTEXT_ENGINE_HOME`` or
    ``~/.potpie``.
    """

    def __init__(
        self,
        *,
        pot: str | None = None,
        repository: str | None = None,
        home: str | os.PathLike[str] | None = None,
        url: str | None = None,
        token: str | None = None,
        start_daemon: bool = True,
        timeout: float = 60.0,
    ) -> None:
        if pot is not None and repository is not None:
            raise ValueError("name a pot or a repository, and not both")
        if url is None and token is not None:
            raise ValueError("a token needs the url of its managed host")
        if url is not None and home is not None:
            raise ValueError("name a home or a url, and not both")
        self._pot = pot
        self._repository = repository
        chosen = home or os.environ.get("CONTEXT_ENGINE_HOME") or "~/.potpie"
        self._home = Path(chosen).expanduser()
        self._url = _managed_url(url) if url is not None else None
        self._token = token
        self._start_daemon = start_daemon
        self._timeout = timeout
        self._session: _Session | None = None
        self._lock = threading.Lock()

    def resolve(self, task: str, **fields: Any) -> Outcome:
        """Gets the context for a task."""
        return self.call("resolve", {"task": task, **fields})

    def search(self, query: str, **fields: Any) -> Outcome:
        """Looks up a phrase or an entity."""
        return self.call("search", {"query": query, **fields})

    def record(self, record_type: str, summary: str, **fields: Any) -> Outcome:
        """Writes a decision, a fix, a preference or another fact."""
        named = {"record_type": record_type, "summary": summary}
        return self.call("record", {**named, **fields})

    def status(self) -> Outcome:
        """Says whether the pot is ready and what it holds."""
        return self.call("data_plane_status")

    def call(
        self,
        operation: str,
        payload: Mapping[str, Any] | None = None,
        *,
        confirm: bool = False,
    ) -> Outcome:
        """Runs any operation of the catalog, once.

        An operation that deletes or replaces data needs ``confirm=True``.
        """
        try:
            if operation.startswith("daemon."):
                answer = self._control(operation)
            elif self._url is not None:
                answer = self._send(operation, payload, confirm, None)
            else:
                answer = self._call_daemon(operation, payload, confirm)
        except _Failed as failed:
            return Failure(failed.error)
        return Success(answer)

    def _control(self, operation: str) -> dict[str, Any]:
        """Asks the daemon about itself. That is about no pot (PRO-1)."""
        if operation != "daemon.status" or self._url is not None:
            message = f"this client does not send '{operation}'"
            next_action = "run 'potpie daemon status', 'stop' or 'restart'"
            error = Error(
                "not_implemented", message, {}, next_action, category="protocol"
            )
            raise _Failed(error)
        return self._with_daemon(self._daemon_status)

    def _daemon_status(self, session: _Session) -> dict[str, Any]:
        request = _envelope("daemon.status")
        request["payload"] = {}
        request["compatibility_ticket"] = session.ticket
        return self._exchange(request, session)

    def _call_daemon(
        self, operation: str, payload: Mapping[str, Any] | None, confirm: bool
    ) -> dict[str, Any]:
        return self._with_daemon(
            lambda session: self._send(operation, payload, confirm, session)
        )

    def _with_daemon(
        self, send: Callable[[_Session], dict[str, Any]]
    ) -> dict[str, Any]:
        session = self._session
        if session is not None:
            try:
                return send(session)
            except _NothingSent:
                pass
            except _Failed as failed:
                if failed.error.code not in RESTARTED:
                    raise
        # The daemon restarted. Every case above proves that nothing ran.
        session = self._connect(session)
        try:
            return send(session)
        except _NothingSent as failed:
            raise _Failed(_unreachable(failed)) from None

    def _connect(self, stale: _Session | None) -> _Session:
        with self._lock:
            if self._session is not None and self._session is not stale:
                return self._session
            try:
                session = self._shake_hands()
            except (_NothingSent, FileNotFoundError) as absent:
                if not self._start_daemon:
                    raise _Failed(_unreachable(absent)) from None
                self._start()
                try:
                    session = self._shake_hands()
                except (_NothingSent, FileNotFoundError) as failed:
                    raise _Failed(_unreachable(failed)) from None
            self._session = session
            return session

    def _shake_hands(self) -> _Session:
        try:
            discovery = json.loads(_read_private(self._home / "discovery.json"))
            token = _read_private(self._home / "daemon.credential").strip()
            instance, transport = _read_discovery(discovery)
            session = _Session(transport=transport, token=token)
        except FileNotFoundError:
            raise
        except (KeyError, OSError, TypeError, ValueError) as error:
            message = f"the files of the daemon in {self._home} cannot be used: {error}"
            raise _Failed(
                Error(
                    "local_state_unreadable",
                    message,
                    recommended_next_action="run 'potpie daemon restart'",
                    category="resource_lifecycle",
                )
            ) from None
        request = _envelope("daemon.handshake")
        request["payload"] = {
            "client_protocol_min": PROTOCOL,
            "client_protocol_max": PROTOCOL,
            "client_operation_catalog_fingerprint": CATALOG_FINGERPRINT,
            "expected_instance_id": instance,
        }
        answer = self._exchange(request, session)
        ticket, capabilities = (
            answer.get("compatibility_ticket"),
            answer.get("capabilities"),
        )
        if not isinstance(ticket, str) or not isinstance(capabilities, list):
            message = "the daemon answered the handshake with something else"
            raise _Failed(Error("response_malformed", message, category="protocol"))
        return _Session(
            transport=session.transport,
            token=token,
            ticket=ticket,
            capabilities=frozenset(map(str, capabilities)),
        )

    def _start(self) -> None:
        program = shutil.which("potpie")
        if program is None:
            message = "the potpie command is not on PATH"
            raise _Failed(
                Error("potpie_not_installed", message, recommended_next_action=INSTALL)
            )
        try:
            done = subprocess.run(  # noqa: S603 - the user's own potpie
                [program, "--json", "daemon", "start"],
                env={**os.environ, "CONTEXT_ENGINE_HOME": str(self._home)},
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=self._timeout,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            message = f"cannot start the daemon: {error}"
            raise _Failed(Error("daemon_start_failed", message)) from None
        if done.returncode == 0:
            return
        try:
            said = json.loads(done.stdout)
            code, message = said["code"], said["message"]
            next_action = said.get("recommended_next_action")
        except (KeyError, TypeError, ValueError):
            code, next_action = "daemon_start_failed", None
            message = done.stderr.decode(errors="replace").strip()[-500:]
        raise _Failed(Error(code, message, recommended_next_action=next_action))

    def _send(
        self,
        operation: str,
        payload: Mapping[str, Any] | None,
        confirm: bool,
        session: _Session | None,
    ) -> dict[str, Any]:
        if session is not None and operation not in session.capabilities:
            message = f"the local daemon does not serve '{operation}'"
            raise _Failed(Error("not_implemented", message, category="protocol"))
        selector: dict[str, Any] = {"kind": "active", "value": None}
        if self._pot is not None:
            selector = {"kind": "explicit", "value": self._pot}
        elif self._repository is not None and session is not None:
            selector = {"kind": "repository", "value": self._repository}
        elif self._repository is not None:
            selector = {"kind": "explicit", "value": self._pot_of_repository()}
        request = _envelope(operation)
        request["selector"] = selector
        request["payload"] = dict(payload or {})
        request["compatibility_ticket"] = session.ticket if session else None
        if confirm:
            request["destructive_intent"] = {
                "confirmed": True,
                "operation": operation,
                "selector": selector,
                "request_id": request["request_id"],
            }
        try:
            return self._exchange(request, session)
        except _NothingSent as failed:
            if session is not None:
                raise
            raise _Failed(_unreachable(failed)) from None

    def _pot_of_repository(self) -> str:
        """Asks a managed host, which would use the active pot if none has the
        repository (SEL-8)."""
        request = _envelope("host.pot_list")
        request["selector"] = {"kind": "active", "value": None}
        request["payload"] = {"repo": self._repository}
        request["compatibility_ticket"] = None
        try:
            pot = self._exchange(request, None).get("repo_default_pot_id")
        except _NothingSent as failed:
            raise _Failed(_unreachable(failed)) from None
        if isinstance(pot, str) and pot:
            return pot
        raise _Failed(
            Error(
                "repository_not_registered",
                "the repository has no default pot on this host",
                recommended_next_action=(
                    "check its spelling, run 'potpie pot default set', or name the pot"
                ),
                category="selection",
            )
        )

    def _exchange(
        self, request: dict[str, Any], session: _Session | None
    ) -> dict[str, Any]:
        body = json.dumps(request, default=_encode).encode()
        # A host can close the connection before a longer request is sent, and
        # then its answer is lost.
        if len(body) > MAX_REQUEST_BYTES:
            raise _too_large()
        headers = {
            "Content-Type": "application/json",
            "X-Request-Id": request["request_id"],
        }
        token = session.token if session else self._token
        if token:
            headers["Authorization"] = f"Bearer {token}"
        connection, path = self._open(session)
        try:
            connection.connect()
        except (OSError, http.client.HTTPException) as error:
            connection.close()
            raise _NothingSent(str(error)) from None
        try:
            connection.request("POST", path, body, headers)
            response = connection.getresponse()
            raw = response.read()
        except (OSError, http.client.HTTPException) as error:
            raise _lost(request, f"the host did not answer: {error!r}") from None
        finally:
            connection.close()
        if response.status == HTTPStatus.REQUEST_ENTITY_TOO_LARGE:
            raise _too_large()
        return _read_answer(request, raw)

    def _open(self, session: _Session | None) -> tuple[http.client.HTTPConnection, str]:
        if session is None:
            url = urlsplit(self._url or "")
            kind = (
                http.client.HTTPSConnection
                if url.scheme == "https"
                else http.client.HTTPConnection
            )
            path = f"{url.path}/v1/operations"
            return kind(url.hostname or "", url.port, timeout=self._timeout), path
        transport = session.transport
        if transport.get("kind") == "uds":
            connection: http.client.HTTPConnection = _UnixConnection(
                transport["address"], self._timeout
            )
        else:
            connection = http.client.HTTPConnection(
                transport["address"], transport["port"], timeout=self._timeout
            )
        return connection, "/v1/operations"


def _envelope(operation: str) -> dict[str, Any]:
    return {
        "protocol_version": PROTOCOL,
        "request_id": f"req-{uuid.uuid4().hex}",
        "operation": operation,
    }


def _encode(value: Any) -> str:
    if isinstance(value, (date, Path)):
        return str(value)
    raise TypeError(f"{type(value).__name__} is not a JSON value")


def _read_answer(request: dict[str, Any], raw: bytes) -> dict[str, Any]:
    try:
        answer = json.loads(raw)
        outcome = answer["outcome"]
        if answer["request_id"] != request["request_id"]:
            raise ValueError("it answers another request")
        if outcome["ok"] is True:
            return dict(outcome["value"])
        said = outcome["error"]
        error = Error(
            code=said["code"],
            message=said["message"],
            details=said.get("details") or {},
            recommended_next_action=said.get("recommended_next_action"),
            retry_posture=said.get("retry_posture") or "not_applicable",
            category=said["category"],
        )
    except (KeyError, TypeError, ValueError) as unreadable:
        raise _lost(request, f"the answer cannot be read: {unreadable}") from None
    raise _Failed(error)


def _lost(request: dict[str, Any], message: str) -> _Failed:
    is_safe = request["operation"] in READS or request["operation"].startswith(
        "daemon."
    )
    return _Failed(
        Error(
            code="connection_lost",
            message=message,
            details={"outcome_unknown": not is_safe},
            recommended_next_action=(
                "run the operation again"
                if is_safe
                else "look whether the change happened before you run it again"
            ),
            retry_posture="safe" if is_safe else "unknown",
        )
    )


def _unreachable(why: Exception) -> Error:
    return Error(
        code="host_unreachable",
        message=f"no Potpie host answers: {why}",
        recommended_next_action="run 'potpie status', or check the url",
        retry_posture="safe",
    )


def _too_large() -> _Failed:
    """No host reads such a request to its end, so nothing of it ran."""
    message = "the request is larger than the host accepts"
    next_action = "send less in one request"
    return _Failed(
        Error("request_too_large", message, {}, next_action, category="protocol")
    )


def _read_discovery(found: Any) -> tuple[str, dict[str, Any]]:
    """Checks where the daemon listens before the token goes there."""
    if found["schema_version"] != DISCOVERY_SCHEMA:
        raise ValueError("discovery.json is from another release")
    instance, transport = found["instance_id"], found["transport"]
    kind, address, port = transport["kind"], transport["address"], transport.get("port")
    if not isinstance(instance, str) or not isinstance(address, str) or not address:
        raise ValueError("discovery.json names no address")
    if kind == "tcp":
        if type(port) is not int or not 0 < port < 1 << 16:
            raise ValueError("discovery.json names no port")
        if not _is_this_machine(address):
            raise ValueError("discovery.json names another machine")
    elif kind != "uds":
        raise ValueError(f"discovery.json names the transport {kind!r}")
    return instance, {"kind": kind, "address": address, "port": port}


def _read_private(path: Path) -> str:
    """Reads a file that only this user can have written."""
    with open(path, encoding="utf-8") as file:
        if os.name == "posix":
            found = os.fstat(file.fileno())
            if not stat.S_ISREG(found.st_mode):
                raise ValueError(f"{path} is not a file")
            if found.st_uid != os.getuid() or found.st_mode & 0o077:
                raise ValueError(f"{path} must belong to you alone")
        return file.read()


def _managed_url(url: str) -> str:
    parts = urlsplit(url)
    if parts.username or parts.password or parts.query or parts.fragment:
        raise ValueError("the url of a host has no credentials, query or fragment")
    if not parts.hostname:
        raise ValueError(f"{url!r} is not the url of a host")
    if parts.scheme != "https" and not (
        parts.scheme == "http" and _is_this_machine(parts.hostname)
    ):
        raise ValueError("a managed host needs https, or its key could be read")
    return url.rstrip("/")


def _is_this_machine(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False
