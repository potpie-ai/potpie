"""GraphBackend capability conformance.

Every backend profile must satisfy the same capability contract. The
``in_memory`` and ``embedded`` profiles implement all six capabilities (the POC
substrates); the ``embedded`` snapshot/persistence path is exercised too. The
``neo4j`` and ``embedded`` profiles that leave projections unbuilt must fail
*closed* with ``CapabilityNotImplemented`` — never a bare ``NotImplementedError``
or a silent wrong answer.

This is the suite the docs' "add a conformance run for every GraphBackend"
hook points at; new backends drop into ``FULL_PROFILES`` / ``PARTIAL_PROFILES``.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from potpie_context_engine.adapters.outbound.graph.backends import build_backend
from potpie_context_engine.adapters.outbound.graph.inbox_stores.local_json import (
    LocalJsonGraphInboxStore,
)
from potpie_context_engine.adapters.outbound.graph.plan_stores.local_sqlite import (
    LocalSqliteGraphPlanStore,
)
from potpie_context_engine.core.context_events import EventRef
from potpie_context_engine.core.errors import CapabilityNotImplemented
from potpie_context_engine.core.graph_mutations import EdgeUpsert, EntityUpsert
from potpie_context_engine.core.ports.claim_query import ClaimQueryFilter
from potpie_context_engine.core.ports.graph.backend import GraphBackend
from potpie_context_engine.core.reconciliation import MutationBatch
from potpie_context_engine.core.workbench_service import (
    GraphWorkbenchService,
)

POT = "conformance-pot"

# Profiles that implement all six capabilities end to end.
FULL_PROFILES = ["in_memory", "embedded", "ladybug"]

# Profiles with the canonical source-of-truth ports wired and projections
# deliberately fail-closed until implemented.
PARTIAL_PROFILES = ["neo4j", "falkordb", "falkordb_lite"]

# Every profile a conformance run can actually stand up here: the two POC
# substrates plus embedded FalkorDB, which needs no server. Semantic conformance
# — as opposed to capability conformance — belongs on this list, because a
# capability that answers is not the same as a capability that answers
# *correctly*. ``falkordb_lite`` earns its place: it executes the same
# ``cypher.py`` the ``neo4j`` and server-mode ``falkordb`` profiles do, so a
# behavioural bug in the shared writer fails here rather than only in
# environments CI cannot reach.
RUNNABLE_PROFILES = FULL_PROFILES + ["falkordb_lite"]


def _build(profile, tmp_path, monkeypatch):
    from tests.graph_reliability import backend_factory

    return backend_factory(profile, tmp_path, monkeypatch, require_endpoint=False)()


def _plan(summary="prefers structured logging"):
    return MutationBatch(
        event_ref=EventRef(event_id="e1", source_system="agent", pot_id=POT),
        summary=summary,
        entity_upserts=[
            EntityUpsert(entity_key="pref:logging", labels=("Preference",)),
            EntityUpsert(entity_key="svc:api", labels=("Service",)),
        ],
        edge_upserts=[
            EdgeUpsert(
                edge_type="RELATES_TO",
                from_entity_key="pref:logging",
                to_entity_key="svc:api",
                properties={"fact": summary},
            )
        ],
    )


def _semantic_payload() -> dict:
    return {
        "operations": [
            {
                "op": "link_entities",
                "subgraph": "infra_topology",
                "subject": {"key": "service:web", "type": "Service"},
                "predicate": "DEPENDS_ON",
                "object": {"key": "service:api", "type": "Service"},
                "truth": "source_observation",
                "evidence": [{"source_ref": "repo:manifest"}],
                "description": "web service depends on api service",
            }
        ]
    }


def _retract_payload() -> dict:
    """Retract exactly the claim ``_semantic_payload`` asserts."""
    return {
        "operations": [
            {
                "op": "retract_claim",
                "subgraph": "infra_topology",
                "subject": {"key": "service:web", "type": "Service"},
                "predicate": "DEPENDS_ON",
                "object": {"key": "service:api", "type": "Service"},
                "reason": "web no longer depends on api",
            }
        ]
    }


@pytest.mark.parametrize("profile", FULL_PROFILES)
def test_backend_satisfies_protocol(profile, tmp_path, monkeypatch):
    backend = _build(profile, tmp_path, monkeypatch)
    assert isinstance(backend, GraphBackend)
    assert backend.profile == profile


def test_runtime_only_backend_does_not_need_provisioning() -> None:
    from potpie_context_engine.testing import InMemoryGraphBackend

    backend = InMemoryGraphBackend()
    runtime_only = SimpleNamespace(
        profile=backend.profile,
        mutation=backend.mutation,
        claim_query=backend.claim_query,
        semantic=backend.semantic,
        inspection=backend.inspection,
        analytics=backend.analytics,
        snapshot=backend.snapshot,
        capabilities=backend.capabilities,
        bind_definition=backend.bind_definition,
    )

    assert not hasattr(runtime_only, "provision")
    assert isinstance(runtime_only, GraphBackend)


@pytest.mark.parametrize("profile", RUNNABLE_PROFILES)
def test_mutation_then_claim_query_round_trip(profile, tmp_path, monkeypatch):
    backend = _build(profile, tmp_path, monkeypatch)
    result = backend.mutation.apply(_plan(), expected_pot_id=POT)
    assert result.ok
    rows = backend.claim_query.find_claims(ClaimQueryFilter(pot_id=POT))
    assert len(rows) == 1
    assert rows[0].fact == "prefers structured logging"
    assert backend.analytics.counts(POT)["claims"] == 1


@pytest.mark.parametrize("profile", FULL_PROFILES)
async def test_apply_async_round_trips(profile, tmp_path, monkeypatch):
    # Every backend exposes the async write door; for the sync POC substrates it
    # is parity with apply(), and it is the only safe door for async stores
    # (Neo4j) called from inside an event loop (FastAPI/Celery).
    backend = _build(profile, tmp_path, monkeypatch)
    result = await backend.mutation.apply_async(_plan(), expected_pot_id=POT)
    assert result.ok
    rows = backend.claim_query.find_claims(ClaimQueryFilter(pot_id=POT))
    assert len(rows) == 1


@pytest.mark.parametrize("profile", FULL_PROFILES)
def test_workbench_commands_conform_on_runnable_backends(
    profile, tmp_path, monkeypatch
):
    backend = _build(profile, tmp_path / "backend", monkeypatch)
    workbench = GraphWorkbenchService(
        backend=backend,
        plan_store=LocalSqliteGraphPlanStore(home=tmp_path / "workbench"),
        inbox_store=LocalJsonGraphInboxStore(home=tmp_path / "workbench"),
    )

    proposal = workbench.propose(_semantic_payload(), pot_id=POT)
    assert proposal.ok is True
    assert proposal.status == "validated"
    assert backend.claim_query.find_claims(ClaimQueryFilter(pot_id=POT)) == []

    committed = workbench.commit(proposal.plan_id, pot_id=POT)
    assert committed.ok is True
    assert committed.status == "committed"
    rows = backend.claim_query.find_claims(ClaimQueryFilter(pot_id=POT))
    assert len(rows) == 1
    assert rows[0].predicate == "DEPENDS_ON"

    history = workbench.history(pot_id=POT, plan_id=proposal.plan_id)
    assert history.ok is True
    assert any(entry.plan_id == proposal.plan_id for entry in history.entries)

    inbox_item = workbench.inbox_add(
        pot_id=POT,
        summary="Review possible graph duplicate",
        suspected_subgraphs=("infra_topology",),
    )
    assert inbox_item.ok is True
    inbox_list = workbench.inbox_list(pot_id=POT, status=("pending",))
    assert len(inbox_list.items) == 1

    quality = workbench.quality(pot_id=POT, report="summary")
    assert quality.ok is True
    assert quality.metrics["counts"]["claims"] == 1


async def test_neo4j_sync_apply_refuses_inside_event_loop():
    # The Neo4j store is async; its sync apply() bridges with asyncio.run, which
    # would corrupt the driver if run on the caller's loop. Inside a loop it must
    # refuse (pointing callers at apply_async) rather than bind to a dead loop —
    # and must not even construct the writer (so no driver is required here).
    from potpie_context_engine.adapters.outbound.graph.backends.neo4j_backend import (
        _Neo4jMutation,
    )

    mutation = _Neo4jMutation(settings=object())
    with pytest.raises(RuntimeError, match="event loop"):
        mutation.apply(_plan(), expected_pot_id=POT)


@pytest.mark.parametrize("profile", FULL_PROFILES)
def test_capabilities_match_behavior(profile, tmp_path, monkeypatch):
    backend = _build(profile, tmp_path, monkeypatch)
    backend.mutation.apply(_plan(), expected_pot_id=POT)
    caps = backend.capabilities()
    assert set(caps.implemented()) == {
        "mutation",
        "claim_query",
        "semantic",
        "inspection",
        "analytics",
        "snapshot",
    }
    # each declared capability actually answers
    assert backend.semantic.search(pot_id=POT, query="logging", k=5)
    assert backend.inspection.neighborhood(pot_id=POT, entity_key="pref:logging").edges
    assert backend.analytics.counts(POT)["claims"] == 1


@pytest.mark.parametrize("profile", FULL_PROFILES)
def test_semantic_search_keeps_every_filter(profile, tmp_path, monkeypatch):
    backend = _build(profile, tmp_path, monkeypatch)
    backend.mutation.apply(_plan(), expected_pot_id=POT)
    assert backend.semantic.search(pot_id=POT, query="logging", k=5)
    for filter_ in (
        ClaimQueryFilter(pot_id=POT, exact_text_in=("no-such-text",)),
        ClaimQueryFilter(pot_id=POT, claim_key_in=("no-such-claim",)),
        ClaimQueryFilter(pot_id=POT, environment_in=("production",)),
    ):
        assert (
            backend.semantic.search(pot_id=POT, query="logging", k=5, filter_=filter_)
            == []
        )


@pytest.mark.parametrize("profile", RUNNABLE_PROFILES)
def test_reset_clears_pot(profile, tmp_path, monkeypatch):
    backend = _build(profile, tmp_path, monkeypatch)
    backend.mutation.apply(_plan(), expected_pot_id=POT)
    # hard_reset_pot purges the pot's resources only when ``ok`` is true.
    assert backend.mutation.reset_pot(POT)["ok"] is True
    assert backend.claim_query.find_claims(ClaimQueryFilter(pot_id=POT)) == []


@pytest.mark.parametrize("profile", RUNNABLE_PROFILES)
def test_source_ref_filter_ignores_case(profile, tmp_path, monkeypatch):
    backend = _build(profile, tmp_path / "backend", monkeypatch)
    workbench = GraphWorkbenchService(
        backend=backend,
        plan_store=LocalSqliteGraphPlanStore(home=tmp_path / "workbench"),
        inbox_store=LocalJsonGraphInboxStore(home=tmp_path / "workbench"),
    )
    proposal = workbench.propose(_semantic_payload(), pot_id=POT)
    assert workbench.commit(proposal.plan_id, pot_id=POT).ok is True

    def matches(*refs: str) -> int:
        return len(
            backend.claim_query.find_claims(
                ClaimQueryFilter(pot_id=POT, source_ref_in=refs)
            )
        )

    assert matches("repo:manifest") == 1
    assert matches("REPO:Manifest ") == 1
    assert matches("repo:manifes") == 0
    assert matches("repo:other") == 0


def test_embedded_persists_across_instances(tmp_path):
    from potpie_context_engine.adapters.outbound.graph.backends.embedded_backend import (
        EmbeddedGraphBackend,
    )

    EmbeddedGraphBackend(home=tmp_path).mutation.apply(_plan(), expected_pot_id=POT)
    # A fresh backend over the same home must see the persisted claim.
    rows = EmbeddedGraphBackend(home=tmp_path).claim_query.find_claims(
        ClaimQueryFilter(pot_id=POT)
    )
    assert len(rows) == 1


def test_snapshot_export_import_round_trip(tmp_path):
    backend = build_backend("in_memory")
    backend.mutation.apply(_plan(), expected_pot_id=POT)
    dest = str(tmp_path / "snap.json")
    manifest = backend.snapshot.export(pot_id=POT, destination=dest)
    assert manifest.claim_count == 1

    fresh = build_backend("in_memory")
    fresh.snapshot.import_(pot_id=POT, source=dest)
    assert len(fresh.claim_query.find_claims(ClaimQueryFilter(pot_id=POT))) == 1


def test_embedded_unbuilt_profile_fails_closed():
    """A profile that has not built a capability must raise
    CapabilityNotImplemented — proven via the neo4j projections, which are
    derivable stubs (no live driver needed to construct the stub)."""
    from potpie_context_engine.adapters.outbound.graph.backends._unimplemented import (
        UnimplementedMutation,
        UnimplementedSemantic,
    )

    stub = UnimplementedSemantic("neo4j")
    with pytest.raises(CapabilityNotImplemented) as exc:
        stub.search(pot_id=POT, query="x")
    assert exc.value.capability == "graph.neo4j.semantic.search"
    assert exc.value.recommended_next_action

    with pytest.raises(CapabilityNotImplemented) as exc:
        asyncio.run(
            UnimplementedMutation("neo4j").apply_async(_plan(), expected_pot_id=POT)
        )
    assert exc.value.capability == "graph.neo4j.mutation.apply_async"


@pytest.mark.parametrize("profile", RUNNABLE_PROFILES)
def test_retracted_claim_can_be_reasserted(profile, tmp_path, monkeypatch):
    """Assert → retract → assert the *same* claim must leave it live.

    This is the one sequence where the canonical writers can silently disagree
    with each other. Retraction is a soft tombstone, and the edge MERGE key
    ``(group_id, name, subject, object, source_ref)`` is identical for the
    tombstone and the re-assert — so the re-assert lands on the dead row, while
    the writer counts submitted operations and reports success. Every read
    filters ``invalid_at IS NULL``, so the claim is gone for good and nothing
    says so.

    It is parametrized over every runnable profile because the failure is
    invisible from one backend: ``in_memory`` appends a fresh row and behaves
    correctly, which is exactly why this went unnoticed while CI was green.

    The resource store reaches this on the normal path — every re-import that
    drops a section retracts it, and the next import that brings it back is a
    re-assert.
    """
    backend = _build(profile, tmp_path / "backend", monkeypatch)
    workbench = GraphWorkbenchService(
        backend=backend,
        plan_store=LocalSqliteGraphPlanStore(home=tmp_path / "workbench"),
        inbox_store=LocalJsonGraphInboxStore(home=tmp_path / "workbench"),
    )

    def commit(payload) -> None:
        proposal = workbench.propose(payload, pot_id=POT)
        assert proposal.ok is True, proposal.detail
        # verify=True reads the plan's claim keys back with
        # include_invalidated=False, which is the check that catches a write
        # that "applied" onto a tombstone.
        result = workbench.commit(
            proposal.plan_id, pot_id=POT, approved_by="conformance", verify=True
        )
        assert result.ok is True, result.detail
        assert result.status == "committed"
        # ``commit.ok`` reports only that the plan was applied, so assert the
        # readback separately: a write that lands on a tombstone applies
        # cleanly and is still missing from every read. Only the readback is
        # asserted — ``verification.ok`` also folds in quality drift, and
        # retracting the pot's only claim legitimately orphans an entity.
        if result.verification is not None:
            assert result.verification.missing_claim_keys == ()

    def live_claims():
        return backend.claim_query.find_claims(
            ClaimQueryFilter(pot_id=POT, predicate_in=("DEPENDS_ON",))
        )

    commit(_semantic_payload())
    assert len(live_claims()) == 1

    commit(_retract_payload())
    assert live_claims() == []

    commit(_semantic_payload())
    rows = live_claims()
    assert len(rows) == 1, "re-asserting a retracted claim must bring it back"
    assert rows[0].invalid_at is None
    assert rows[0].fact


@pytest.mark.parametrize("profile", RUNNABLE_PROFILES)
def test_reasserted_claim_carries_no_stale_invalidation_metadata(
    profile, tmp_path, monkeypatch
):
    """A revived claim must not still explain itself as retracted.

    Clearing ``invalid_at`` alone would make the row *readable* while it still
    carried ``invalidation_reason`` / ``invalidated_by`` — a live claim whose
    own properties say it was withdrawn, which is worse to debug than the
    invisible version because every read now surfaces the contradiction.
    """
    backend = _build(profile, tmp_path / "backend", monkeypatch)
    workbench = GraphWorkbenchService(
        backend=backend,
        plan_store=LocalSqliteGraphPlanStore(home=tmp_path / "workbench"),
        inbox_store=LocalJsonGraphInboxStore(home=tmp_path / "workbench"),
    )
    for payload in (_semantic_payload(), _retract_payload(), _semantic_payload()):
        proposal = workbench.propose(payload, pot_id=POT)
        workbench.commit(proposal.plan_id, pot_id=POT, approved_by="conformance")

    rows = backend.claim_query.find_claims(
        ClaimQueryFilter(pot_id=POT, predicate_in=("DEPENDS_ON",))
    )
    assert len(rows) == 1
    row = rows[0]
    assert row.invalid_at is None
    for dead_mark in (
        "invalidation_reason",
        "invalidated_by",
        "expired_at",
        "superseded_by_object",
        "supersession_reason",
        "deleted_by",
    ):
        assert not row.properties.get(dead_mark), (
            f"revived claim still carries {dead_mark}"
        )
    history = backend.claim_query.find_claims(
        ClaimQueryFilter(
            pot_id=POT, predicate_in=("DEPENDS_ON",), include_invalidated=True
        )
    )
    assert len(history) == 2
    assert len({claim.record_id for claim in history}) == 2
    assert sum(claim.invalid_at is not None for claim in history) == 1


@pytest.mark.parametrize("profile", PARTIAL_PROFILES)
def test_partial_backend_profiles_fail_closed_for_unbuilt_projections(
    profile, tmp_path, monkeypatch
):
    backend = _build(profile, tmp_path, monkeypatch)
    assert isinstance(backend, GraphBackend)
    expected = {
        "neo4j": {"mutation", "claim_query", "semantic", "analytics", "snapshot"},
        # FalkorDB profiles implement structural inspection (graph explorer /
        # ``potpie graph inspect``) over the canonical RELATES_TO edges.
        "falkordb": {
            "mutation",
            "claim_query",
            "semantic",
            "analytics",
            "inspection",
            "snapshot",
        },
        "falkordb_lite": {
            "mutation",
            "claim_query",
            "semantic",
            "analytics",
            "inspection",
            "snapshot",
        },
    }[profile]
    assert set(backend.capabilities().implemented()) == expected
    if "inspection" in expected:
        # Implemented: answers without raising (empty pot → empty slice).
        sl = backend.inspection.neighborhood(pot_id=POT, entity_key="pref:logging")
        assert sl.pot_id == POT
    else:
        with pytest.raises(CapabilityNotImplemented):
            backend.inspection.neighborhood(pot_id=POT, entity_key="pref:logging")


@pytest.mark.parametrize("profile", RUNNABLE_PROFILES)
def test_path_is_shortest_undirected_and_honors_predicates(
    profile, tmp_path, monkeypatch
):
    backend = _build(profile, tmp_path / "backend", monkeypatch)
    workbench = GraphWorkbenchService(
        backend=backend,
        plan_store=LocalSqliteGraphPlanStore(home=tmp_path / "workbench"),
        inbox_store=LocalJsonGraphInboxStore(home=tmp_path / "workbench"),
    )

    def link(subject: str, predicate: str, obj: str, obj_type: str) -> dict:
        return {
            "op": "link_entities",
            "subgraph": "infra_topology",
            "subject": {"key": subject, "type": "Service"},
            "predicate": predicate,
            "object": {"key": obj, "type": obj_type},
            "truth": "source_observation",
            "evidence": [{"source_ref": f"repo:{subject}"}],
            "description": f"{subject} {predicate} {obj}",
        }

    # web -> api directly, and both USE one data store.
    proposal = workbench.propose(
        {
            "operations": [
                link("service:web", "DEPENDS_ON", "service:api", "Service"),
                link("service:web", "USES", "datastore:orders", "DataStore"),
                link("service:api", "USES", "datastore:orders", "DataStore"),
            ]
        },
        pot_id=POT,
    )
    assert workbench.commit(proposal.plan_id, pot_id=POT).ok
    inspection = backend.inspection

    direct = inspection.path(pot_id=POT, from_key="service:web", to_key="service:api")
    assert [e.predicate for e in direct.edges] == ["DEPENDS_ON"]

    # Only USES allowed: the long way, walking the second edge backwards.
    via_store = inspection.path(
        pot_id=POT,
        from_key="service:web",
        to_key="service:api",
        predicates=("uses",),
    )
    assert [(e.from_key, e.predicate, e.to_key) for e in via_store.edges] == [
        ("service:web", "USES", "datastore:orders"),
        ("service:api", "USES", "datastore:orders"),
    ]
    assert {n.key for n in via_store.nodes} == {
        "service:web",
        "datastore:orders",
        "service:api",
    }
    assert via_store.edges[1].properties.get("source_refs") == ["repo:service:api"]

    too_short = inspection.path(
        pot_id=POT,
        from_key="service:web",
        to_key="service:api",
        max_depth=1,
        predicates=("USES",),
    )
    assert too_short.edges == ()
    missing = inspection.path(pot_id=POT, from_key="service:web", to_key="service:gone")
    assert missing.edges == () and missing.nodes == ()
