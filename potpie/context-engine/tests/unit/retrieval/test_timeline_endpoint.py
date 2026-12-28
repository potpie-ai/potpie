"""Unit test for ``GET /pots/{pot_id}/timeline``.

Drives the real router factory + the real read trunk (orchestrator →
TimelineReader → envelope) over the in-memory claim store, with a fake
allow-all policy and auth. No Neo4j / Postgres. Proves the endpoint wiring:
window derivation, scope anchoring, verb_class filtering, and the flattened
activity shape the UI consumes.
"""

from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from potpie_context_engine.adapters.inbound.http.api.v1.context.router import (
    _parse_window,
    create_context_router,
)
from potpie_context_engine.adapters.outbound.graph.backends.in_memory_backend import (
    InMemoryGraphBackend,
)
from potpie_context_engine.adapters.outbound.graph.in_memory_reader import (
    InMemoryClaimQueryStore,
)
from potpie_context_engine.application.services.graph_service import DefaultGraphService
from potpie_context_engine.core.ports.claim_query import ClaimRow

API = "/api/v1/context"


def _touched(
    activity: str, service: str, *, verb_class: str, fact: str, age_days: float
) -> ClaimRow:
    return ClaimRow(
        pot_id="pot-1",
        predicate="TOUCHED",
        subject_key=activity,
        object_key=service,
        valid_at=datetime.now(timezone.utc) - timedelta(days=age_days),
        evidence_strength="attested",
        source_system="github",
        source_ref=f"src:{activity}",
        fact=fact,
        properties={"verb_class": verb_class},
    )


class _AllowDecision:
    allowed = True
    reason = "ok"
    detail = None
    status_code = 200


class _AllowPolicy:
    def authorize(self, **_: Any) -> _AllowDecision:
        return _AllowDecision()


class _FakeContainer:
    def __init__(self, graph: Any) -> None:
        self.graph = graph

    def policy(self) -> _AllowPolicy:
        return _AllowPolicy()


def _client(
    *extra_rows: ClaimRow, store: InMemoryClaimQueryStore | None = None
) -> TestClient:
    if store is None:
        store = InMemoryClaimQueryStore()
    store.add_many(
        [
            _touched(
                "activity:github:pr-1",
                "service:web",
                verb_class="code_change",
                fact="PR #1 idempotency merged",
                age_days=2,
            ),
            _touched(
                "activity:deploy:rev-1",
                "service:web",
                verb_class="deployment",
                fact="Deploy rev-1 to prod",
                age_days=1,
            ),
            _touched(
                "activity:github:pr-old",
                "service:web",
                verb_class="code_change",
                fact="ancient PR",
                age_days=120,
            ),
            *extra_rows,
        ]
    )
    graph = DefaultGraphService(backend=InMemoryGraphBackend(store=store))
    container = _FakeContainer(graph)
    router = create_context_router(
        require_auth=lambda: {"user_id": "u"},
        get_container=lambda: container,  # type: ignore[arg-type]
        get_db=lambda: None,
        get_db_optional=lambda: None,
    )
    app = FastAPI()
    app.include_router(router, prefix=API)
    return TestClient(app)


def test_parse_window() -> None:
    assert _parse_window("24h") == timedelta(hours=24)
    assert _parse_window("7d") == timedelta(days=7)
    assert _parse_window("2w") == timedelta(weeks=2)
    assert _parse_window("30m") == timedelta(minutes=30)
    assert _parse_window("garbage") is None
    assert _parse_window(None) is None


def test_timeline_window_and_scope() -> None:
    client = _client()
    resp = client.get(
        f"{API}/pots/pot-1/timeline", params={"service": "web", "window": "14d"}
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    facts = {it["title"] for it in body["items"]}
    assert "PR #1 idempotency merged" in facts
    assert "Deploy rev-1 to prod" in facts
    assert "ancient PR" not in facts  # outside the 14d window
    # The UI-facing shape carries the event kind + identity.
    kinds = {it["verb_class"] for it in body["items"]}
    assert kinds == {"code_change", "deployment"}
    assert all(it["activity_key"].startswith("activity:") for it in body["items"])
    assert body["window"]["since"] is not None


def test_timeline_resolves_graph_off_the_event_loop(monkeypatch) -> None:
    resolve = DefaultGraphService.resolve

    def resolve_in_worker(self, request):
        with pytest.raises(RuntimeError):
            asyncio.get_running_loop()
        return resolve(self, request)

    monkeypatch.setattr(DefaultGraphService, "resolve", resolve_in_worker)
    response = _client().get(f"{API}/pots/pot-1/timeline")
    assert response.status_code == 200, response.text


def test_timeline_verb_class_filter() -> None:
    client = _client()
    resp = client.get(
        f"{API}/pots/pot-1/timeline",
        params={"service": "web", "window": "14d", "verb_class": "deployment"},
    )
    assert resp.status_code == 200, resp.text
    items = resp.json()["items"]
    assert len(items) == 1
    assert items[0]["verb_class"] == "deployment"


def _busy_timeline_client() -> TestClient:
    return _client(
        *(
            _touched(
                f"activity:deploy:recent-{i}",
                "service:web",
                verb_class="deployment",
                fact=f"Deploy {i}",
                age_days=0.5,
            )
            for i in range(200)
        )
    )


@pytest.mark.parametrize("service", ["web", None])
def test_timeline_verb_class_filter_applies_before_limit(service: str | None) -> None:
    params = [("verb_class", " CODE_CHANGE "), ("verb_class", "alert"), ("limit", "1")]
    if service:
        params.append(("service", service))
    resp = _busy_timeline_client().get(
        f"{API}/pots/pot-1/timeline",
        params=params,
    )
    assert resp.status_code == 200, resp.text
    assert [item["title"] for item in resp.json()["items"]] == [
        "PR #1 idempotency merged"
    ]


@pytest.mark.parametrize("limit", [1, 3])
def test_timeline_limits_and_returns_events_newest_first(limit: int) -> None:
    client = _client(
        replace(
            _touched(
                "activity:older",
                "service:web",
                verb_class="code_change",
                fact="Older high-strength event",
                age_days=1.5,
            ),
            evidence_strength="deterministic",
        ),
        _touched(
            "activity:newest",
            "service:web",
            verb_class="code_change",
            fact="Newest event",
            age_days=1,
        ),
    )
    resp = client.get(
        f"{API}/pots/pot-1/timeline",
        params={"verb_class": "code_change", "limit": limit},
    )
    assert resp.status_code == 200, resp.text
    expected = ["Newest event", "Older high-strength event", "PR #1 idempotency merged"]
    assert [item["title"] for item in resp.json()["items"]] == expected[:limit]


@pytest.mark.parametrize("service", ["web", None])
def test_default_timeline_finds_recent_events_past_old_history(
    service: str | None,
) -> None:
    history = [
        _touched(
            f"activity:old-{index}",
            "service:web",
            verb_class="code_change",
            fact=f"Old event {index}",
            age_days=90,
        )
        for index in range(600)
    ]
    latest = _touched(
        "activity:latest",
        "service:web",
        verb_class="deployment",
        fact="Latest deployment",
        age_days=100,
    )
    recent_event = datetime.now(timezone.utc) - timedelta(hours=12)
    store = InMemoryClaimQueryStore()
    store.set_entity_properties(
        pot_id=latest.pot_id,
        entity_key=latest.subject_key,
        properties={"occurred_at": recent_event.isoformat()},
    )
    response = _client(*history, latest, store=store).get(
        f"{API}/pots/pot-1/timeline", params={"service": service} if service else {}
    )
    assert response.status_code == 200, response.text
    items = response.json()["items"]
    assert [item["title"] for item in items] == [
        "Latest deployment",
        "Deploy rev-1 to prod",
        "PR #1 idempotency merged",
    ]
    assert items[0]["timestamp"] == recent_event.isoformat()


@pytest.mark.parametrize("naive", [False, True])
def test_timeline_until_anchors_default_lookback(naive: bool) -> None:
    until = datetime.now(timezone.utc) - timedelta(days=110)
    resp = _busy_timeline_client().get(
        f"{API}/pots/pot-1/timeline",
        params={
            "service": "web",
            "limit": 1,
            "until": until.replace(tzinfo=None).isoformat()
            if naive
            else until.isoformat(),
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["window"] == {
        "since": (until - timedelta(days=14)).isoformat(),
        "until": until.isoformat(),
    }
    assert [item["title"] for item in body["items"]] == ["ancient PR"]


def test_timeline_reversed_explicit_bounds_return_empty_items() -> None:
    resp = _client().get(
        f"{API}/pots/pot-1/timeline",
        params={"since": "2026-10-02T00:00:00", "until": "2026-10-01T00:00:00Z"},
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["items"] == []
