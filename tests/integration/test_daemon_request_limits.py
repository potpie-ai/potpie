"""The local daemon's request body limit is explicit and typed.

aiohttp's own default (1 MiB) used to refuse a large request, such as a
resource import of a big chunk directory, as a malformed envelope. The daemon
now takes ``max_request_bytes`` (64 MiB by default) and answers a larger body
with a typed 413 ``request_too_large``.
"""

# ruff: noqa: S101 - pytest integration tests use assertions intentionally.

from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import pytest

from potpie.runtime import (
    CanonicalDaemonRuntime,
    ContextSelector,
    DaemonEngineClient,
    EngineOperation,
    EngineOperationRequest,
    HttpDaemonTransport,
    OperationCoordinator,
    PROTOCOL_VERSION,
    RuntimeEndpoint,
    RuntimeOwnershipLock,
    generate_bearer_token,
)
from potpie.runtime.endpoint import DEFAULT_MAX_REQUEST_BYTES
from potpie.runtime import codec
from potpie.runtime import endpoint as runtime_endpoint
from potpie.runtime.protocol import TransportFailure
from potpie_context_engine import Success
from potpie_context_engine.core.agent_envelope import AgentEnvelope
from potpie_context_engine.requests import ResourceImportRequest, SearchRequest
from tests.conftest import free_port


class _Echo:
    async def handle(self, request, *, authentication):
        del authentication
        return Success(
            AgentEnvelope(
                pot_id="pot_1",
                intent="search",
                items=(),
                coverage=(),
                metadata={"query_length": len(request.payload.query)},
            )
        )


@asynccontextmanager
async def _runtime(tmp_path: Path, **options):
    endpoint = RuntimeEndpoint(kind="tcp", address="127.0.0.1", port=free_port())
    token = generate_bearer_token()
    runtime = CanonicalDaemonRuntime(
        endpoint=endpoint,
        bearer_token=token,
        operation_handler=_Echo(),
        ownership=RuntimeOwnershipLock(tmp_path / "runtime.lock"),
        instance_id="instance-1",
        coordinator=OperationCoordinator(),
        **options,
    )
    await runtime.start()
    serve = asyncio.create_task(runtime.serve_until_shutdown())
    try:
        yield endpoint, token
    finally:
        await runtime.request_shutdown()
        await asyncio.wait_for(serve, timeout=2)


def test_the_default_limit_is_the_managed_host_limit() -> None:
    assert DEFAULT_MAX_REQUEST_BYTES == 64 * 1024 * 1024


def test_resource_client_counts_json_escaping_before_dispatch(monkeypatch) -> None:
    request = EngineOperationRequest(
        request_id="escaped-import",
        protocol_version=PROTOCOL_VERSION,
        selector=ContextSelector(kind="explicit", value="pot_1"),
        operation=EngineOperation.RESOURCE_IMPORT,
        payload=ResourceImportRequest(doc="guide", files={"body/0000.txt": '"' * 256}),
    )
    wire = codec.encode_http_body(request)
    assert wire.count(b'\\"') == 256
    monkeypatch.setattr(codec, "DEFAULT_MAX_REQUEST_BYTES", len(wire) - 1)
    with pytest.raises(TransportFailure) as exc:
        codec.encode_http_body(request)
    assert exc.value.code == "request_too_large"
    assert exc.value.dispatched is False


@pytest.mark.anyio
async def test_a_request_over_one_mebibyte_is_served(tmp_path: Path) -> None:
    async with _runtime(tmp_path) as (endpoint, token):
        transport = HttpDaemonTransport(endpoint=endpoint, bearer_token=token)
        client = DaemonEngineClient(
            selector=ContextSelector(kind="explicit", value="pot_1"),
            transport=transport,
            expected_instance_id="instance-1",
        )
        assert isinstance(await client.handshake(), Success)

        outcome = await client.search(SearchRequest(query="q" * (2 * 1024 * 1024)))

        assert isinstance(outcome, Success)
        assert outcome.value.metadata == {"query_length": 2 * 1024 * 1024}
        await transport.close()


@pytest.mark.anyio
async def test_a_large_body_does_not_hold_up_other_requests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One event loop serves every request and the graph explorer, so a large
    body must be decoded off it: a small request sent while a large one is
    being decoded is answered first."""
    parse = runtime_endpoint._parse
    finished: list[str] = []

    def slow_parse(body: bytes) -> object:
        if len(body) > 1024 * 1024:
            time.sleep(1.0)
            finished.append("large")
        return parse(body)

    monkeypatch.setattr(runtime_endpoint, "_parse", slow_parse)
    async with _runtime(tmp_path) as (endpoint, token):
        transports = [
            HttpDaemonTransport(endpoint=endpoint, bearer_token=token) for _ in range(2)
        ]
        large, small = (
            DaemonEngineClient(
                selector=ContextSelector(kind="explicit", value="pot_1"),
                transport=transport,
                expected_instance_id="instance-1",
            )
            for transport in transports
        )
        assert isinstance(await large.handshake(), Success)
        assert isinstance(await small.handshake(), Success)

        search = asyncio.create_task(
            large.search(SearchRequest(query="q" * (2 * 1024 * 1024)))
        )
        await asyncio.sleep(0.3)
        assert isinstance(await small.handshake(), Success)
        finished.append("small")

        assert isinstance(await search, Success)
        assert finished == ["small", "large"]
        for transport in transports:
            await transport.close()


@pytest.mark.anyio
async def test_a_request_over_the_limit_is_a_typed_413(tmp_path: Path) -> None:
    async with _runtime(tmp_path, max_request_bytes=4096) as (endpoint, token):
        async with httpx.AsyncClient(
            base_url=f"http://{endpoint.address}:{endpoint.port}"
        ) as client:
            response = await client.post(
                "/v1/operations",
                json={"request_id": "big-1", "padding": "x" * 8192},
                headers={"Authorization": f"Bearer {token}"},
            )

    body = response.json()
    assert response.status_code == 413
    assert body["outcome"]["error"]["category"] == "protocol"
    assert body["outcome"]["error"]["code"] == "request_too_large"
    assert body["outcome"]["error"]["details"] == {"max_bytes": 4096}
