"""Authenticated local HTTP transport for the typed daemon protocol."""

from __future__ import annotations

import asyncio
import ipaddress
import secrets
import ssl
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import httpx

from potpie.runtime.codec import decode_response, encode_http_body
from potpie.runtime.operations import (
    ENGINE_OPERATION_CATALOG,
    SafetyClass,
    effective_operation_spec,
)
from potpie.runtime.protocol import (
    EngineOperationRequest,
    ProtocolRequest,
    ProtocolResponse,
    TransportFailure,
)
from potpie_context_engine import Failure


def generate_bearer_token() -> str:
    """Generate one 256-bit local bearer secret for a daemon boot."""

    return secrets.token_urlsafe(32)


@dataclass(frozen=True, slots=True)
class RuntimeEndpoint:
    kind: Literal["uds", "tcp"]
    address: str
    port: int | None = None

    def __post_init__(self) -> None:
        if self.kind == "uds":
            if self.port is not None:
                raise ValueError("Unix-domain endpoints cannot carry a TCP port")
            if not Path(self.address).is_absolute():
                raise ValueError("Unix-domain socket paths must be absolute")
            return
        try:
            address = ipaddress.ip_address(self.address)
        except ValueError as exc:
            raise ValueError("TCP endpoint address must be a loopback IP") from exc
        if not address.is_loopback:
            raise ValueError("daemon TCP endpoint must be loopback-only")
        if self.port is None or not 0 < self.port <= 65535:
            raise ValueError("TCP endpoint requires a valid port")

    @property
    def display(self) -> str:
        if self.kind == "uds":
            return self.address
        host = f"[{self.address}]" if ":" in self.address else self.address
        return f"{host}:{self.port}"


class HttpDaemonTransport:
    """Send one typed protocol over authenticated UDS or loopback TCP HTTP.

    ``timeout_s`` bounds every request except the wait for a write's answer.
    A read that times out is safe to retry, but a write keeps running in the
    daemon after the client stops waiting, so giving up only turns a long
    import or repair into an unknown outcome that invites a second write.
    Connecting and sending stay bounded, so a daemon that is down still fails
    fast.
    """

    def __init__(
        self,
        *,
        endpoint: RuntimeEndpoint,
        bearer_token: str,
        timeout_s: float = 30.0,
    ) -> None:
        if not bearer_token:
            raise ValueError("daemon bearer token must not be empty")
        if timeout_s <= 0:
            raise ValueError("daemon timeout must be positive")
        self.endpoint = endpoint
        self._bearer_token = bearer_token
        self._timeout = httpx.Timeout(timeout_s)
        self._write_timeout = httpx.Timeout(timeout_s, read=None)
        self._client: httpx.AsyncClient | None = None
        self._client_lock = asyncio.Lock()

    async def send(self, request: ProtocolRequest) -> ProtocolResponse:
        client = await self._get_client()
        try:
            response = await client.post(
                "/v1/operations",
                content=encode_http_body(request),
                headers={
                    "Authorization": f"Bearer {self._bearer_token}",
                    "Content-Type": "application/json",
                },
                timeout=self._timeout_for(request),
            )
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout) as exc:
            raise TransportFailure(code="daemon_unavailable", dispatched=False) from exc
        except (
            httpx.ReadError,
            httpx.ReadTimeout,
            httpx.RemoteProtocolError,
            httpx.WriteError,
            httpx.WriteTimeout,
        ) as exc:
            raise TransportFailure(
                code="daemon_connection_lost", dispatched=True
            ) from exc
        except httpx.RequestError as exc:
            raise TransportFailure(
                code="daemon_transport_failed", dispatched=True
            ) from exc

        try:
            document = response.json()
        except ValueError as exc:
            raise TransportFailure(
                code="daemon_response_not_json", dispatched=True
            ) from exc
        decoded = decode_response(document, request=request)
        if isinstance(decoded, Failure):
            raise TransportFailure(
                code=decoded.error.code,
                dispatched=True,
            )
        return decoded.value

    def _timeout_for(self, request: ProtocolRequest) -> httpx.Timeout:
        if isinstance(request, EngineOperationRequest):
            spec = effective_operation_spec(
                ENGINE_OPERATION_CATALOG[request.operation], request.payload
            )
            if spec.safety is not SafetyClass.SHARED_CONTEXT_READ:
                return self._write_timeout
        return self._timeout

    async def close(self) -> None:
        async with self._client_lock:
            client, self._client = self._client, None
        if client is not None:
            await client.aclose()

    async def __aenter__(self) -> HttpDaemonTransport:
        await self._get_client()
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.close()

    async def _get_client(self) -> httpx.AsyncClient:
        async with self._client_lock:
            if self._client is not None:
                return self._client
            # The daemon speaks plain HTTP on a Unix socket or loopback, so
            # TLS is never negotiated. httpx otherwise builds its default
            # context here, and loading the CA bundle is most of the cost of
            # the first request. This context trusts no CA: if a request were
            # ever sent over TLS it would be refused, not sent unverified.
            no_tls = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
            if self.endpoint.kind == "uds":
                transport = httpx.AsyncHTTPTransport(
                    uds=self.endpoint.address, verify=no_tls
                )
                base_url = "http://localhost"
            else:
                transport = httpx.AsyncHTTPTransport(verify=no_tls)
                base_url = f"http://{self.endpoint.display}"
            self._client = httpx.AsyncClient(
                transport=transport,
                base_url=base_url,
                timeout=self._timeout,
            )
            return self._client


__all__ = ["HttpDaemonTransport", "RuntimeEndpoint", "generate_bearer_token"]
