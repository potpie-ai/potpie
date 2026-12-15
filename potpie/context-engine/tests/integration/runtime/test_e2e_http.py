"""End-to-end tests that drive the **FastAPI HTTP layer** with a real
ingestion-server container bound via ``app.dependency_overrides``.

Every other e2e test calls the use-case/adapter layer directly; this module
is the only one that traverses the real entrypoint — auth + hardening
middleware, request validation, the policy tenant boundary, deps wiring, and
unsupported legacy graph-query handling. Deterministic: no LLM, no Postgres
(DB-backed endpoints are covered at the service layer by the batching and
pipeline suites).
"""

from __future__ import annotations

import asyncio

import pytest

from potpie_context_engine.core.context_events import EventRef
from potpie_context_engine.core.graph_mutations import EdgeUpsert, EntityUpsert
from potpie_context_engine.core.reconciliation import MutationBatch

pytestmark = pytest.mark.integration

API = "/api/v1/context"


def _seed_plan(pot_id: str) -> MutationBatch:
    """A tiny topology so reads have something deterministic to return."""
    return MutationBatch(
        event_ref=EventRef(event_id="http-seed", source_system="test", pot_id=pot_id),
        summary="http seed",
        entity_upserts=[
            EntityUpsert("service:web", ("Entity", "Service"), {"name": "web"}),
            EntityUpsert(
                "repo:acme-platform",
                ("Entity", "Repository"),
                {"name": "acme/platform"},
            ),
        ],
        edge_upserts=[
            EdgeUpsert(
                "DEFINED_IN", "service:web", "repo:acme-platform", {"path": "apps/web"}
            ),
        ],
        edge_deletes=[],
        invalidations=[],
    )


def _seed(container, pot_id: str) -> None:
    assert container.backend is not None
    asyncio.run(
        container.backend.mutation.apply_async(
            _seed_plan(pot_id),
            expected_pot_id=pot_id,
        )
    )


def _count_entities(container, pot_id: str) -> int:
    graph = container.backend.graph_provider(pot_id)
    return graph.ro_query("MATCH (e:Entity) RETURN count(e)").result_set[0][0]


@pytest.fixture()
def make_client(container, monkeypatch):
    """Factory building the real app bound to the live container.

    Auth is controlled per-call: ``allow_no_auth`` toggles the dev escape
    hatch (which also satisfies the policy tenant boundary), ``api_key`` sets
    ``CONTEXT_ENGINE_API_KEY``. The DB deps are stubbed (None) since these
    tests only touch graph-backed endpoints.
    """
    from fastapi.testclient import TestClient

    from potpie_context_engine.adapters.inbound.http import deps
    from potpie_context_engine.adapters.inbound.http.app import create_app

    def _make(*, allow_no_auth: bool = True, api_key: str | None = None) -> TestClient:
        if allow_no_auth:
            monkeypatch.setenv("CONTEXT_ENGINE_ALLOW_NO_AUTH", "1")
        else:
            monkeypatch.delenv("CONTEXT_ENGINE_ALLOW_NO_AUTH", raising=False)
        if api_key is not None:
            monkeypatch.setenv("CONTEXT_ENGINE_API_KEY", api_key)
        else:
            monkeypatch.delenv("CONTEXT_ENGINE_API_KEY", raising=False)

        app = create_app()
        app.dependency_overrides[deps.get_container_or_503] = lambda: container
        app.dependency_overrides[deps.get_db_optional] = lambda: None
        return TestClient(app, raise_server_exceptions=False)

    return _make


# ---------------------------------------------------------------------------
# Auth + policy tenant boundary (the hardening gate, fail-closed)
# ---------------------------------------------------------------------------


def test_http_auth_missing_api_key_is_503(make_client, pot_id) -> None:
    # No key configured and no dev escape hatch → refuse to serve.
    client = make_client(allow_no_auth=False, api_key=None)
    r = client.post(f"{API}/status", json={"pot_id": pot_id})
    assert r.status_code == 503


def test_http_auth_wrong_api_key_is_401(make_client, pot_id) -> None:
    client = make_client(allow_no_auth=False, api_key="s3cret")
    r = client.post(
        f"{API}/status",
        json={"pot_id": pot_id},
        headers={"X-API-Key": "WRONG"},
    )
    assert r.status_code == 401


def test_http_auth_authenticated_without_tenant_scope_is_403(
    make_client, pot_id
) -> None:
    # Correct key, but the wired resolver is NOT actor-scoped and the dev
    # escape hatch is off → the policy tenant boundary fails closed.
    client = make_client(allow_no_auth=False, api_key="s3cret")
    r = client.post(
        f"{API}/status",
        json={"pot_id": pot_id},
        headers={"X-API-Key": "s3cret"},
    )
    assert r.status_code == 403


def test_http_auth_dev_no_auth_mode_allows(make_client, pot_id) -> None:
    client = make_client(allow_no_auth=True)
    r = client.post(f"{API}/status", json={"pot_id": pot_id})
    assert r.status_code == 200


def test_http_status_reports_an_unready_graph_backend(
    settings, monkeypatch, pot_id, repo_name
) -> None:
    from fastapi.testclient import TestClient

    from potpie_context_engine.adapters.inbound.http import deps
    from potpie_context_engine.adapters.inbound.http.app import create_app
    from potpie_context_engine.bootstrap.http_projects import ExplicitPotResolution
    from potpie_context_engine.bootstrap.ingestion_server import build_ingestion_server

    monkeypatch.setenv("CONTEXT_ENGINE_FALKORDB_MODE", "server")
    monkeypatch.setenv("CONTEXT_ENGINE_ALLOW_NO_AUTH", "1")
    monkeypatch.delenv("CONTEXT_ENGINE_API_KEY", raising=False)
    unready = build_ingestion_server(
        settings=settings, pots=ExplicitPotResolution({pot_id: repo_name})
    )
    app = create_app()
    app.dependency_overrides[deps.get_container_or_503] = lambda: unready
    app.dependency_overrides[deps.get_db_optional] = lambda: None

    body = TestClient(app).post(f"{API}/status", json={"pot_id": pot_id}).json()

    assert body["ok"] is False
    assert "resolver_unavailable" in body["coverage"]["missing"]


# ---------------------------------------------------------------------------
# Query surface end-to-end (serialization + shape, not just non-null)
# ---------------------------------------------------------------------------


def test_http_reset_clears_pot_via_http(make_client, container, pot_id) -> None:
    _seed(container, pot_id)
    assert _count_entities(container, pot_id) >= 1
    client = make_client()
    response = client.post(f"{API}/reset", json={"pot_id": pot_id, "skip_ledger": True})
    assert response.status_code == 200, response.text
    assert response.json().get("ok") is True
    assert _count_entities(container, pot_id) == 0


def test_http_hardening_security_headers_present(make_client) -> None:
    client = make_client()
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.headers.get("x-content-type-options") == "nosniff"
