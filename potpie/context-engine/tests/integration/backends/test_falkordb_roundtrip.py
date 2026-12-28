"""Live FalkorDBLite round-trip: write → read → reset against embedded Redis.

Uses the real embedded FalkorDBLite (via ``redislite``) — no server, no Docker
— with one shared graph handle injected into both writer + reader, exactly how
``build_container`` wires the Lite backend. Skips cleanly if FalkorDBLite isn't
installed.

This is the Phase-5 parity check: the same canonical Position-B operations the
Neo4j adapters expose, exercised end to end on FalkorDBLite through the real
adapters (no fakes).
"""

from __future__ import annotations

import asyncio
from dataclasses import replace
import json

import pytest

pytestmark = pytest.mark.integration

# Import name is ``redislite`` (distribution: falkordblite); skip if absent.
pytest.importorskip("redislite.falkordb_client")

from tests.embedded_falkordb import embedded_falkordb  # noqa: E402

from potpie_context_engine.adapters.outbound.graph.backends.falkordb_backend import (  # noqa: E402
    FalkorDBGraphBackend,
)
from potpie_context_engine.adapters.outbound.graph.falkordb_pots import (  # noqa: E402
    ensure_pot_indexes,
)
from potpie_context_engine.adapters.outbound.graph.falkordb_reader import (  # noqa: E402
    FalkorDBClaimQueryStore,
)
from potpie_context_engine.adapters.outbound.graph.falkordb_writer import (  # noqa: E402
    FalkorDBGraphWriter,
)
from potpie_context_engine.core.workbench_service import GraphWorkbenchService  # noqa: E402
from potpie_context_engine.core.graph_mutations import (  # noqa: E402
    EdgeUpsert,
    EntityUpsert,
    InvalidationOp,
    ProvenanceRef,
)
from potpie_context_engine.core.ports.claim_query import ClaimQueryFilter  # noqa: E402
from potpie_context_engine.core.reconciliation import MutationBatch  # noqa: E402


class _Settings:
    """Minimal enabled settings; graph is injected so paths aren't consulted."""

    def is_enabled(self) -> bool:
        return True

    def falkordb_graph_name(self) -> str:
        return "context_graph"


class _FakeEmbedder:
    name = "fake-integration-embedder"
    dimensions = 3

    def embed(self, text: str) -> tuple[float, ...]:
        t = text.lower()
        if "auth" in t or "login" in t:
            return (1.0, 0.0, 0.0)
        return (0.0, 1.0, 0.0)

    def embed_many(self, texts):
        return [self.embed(t) for t in texts]


class _UnusedPlanStore:
    def save(self, _record) -> None:
        raise AssertionError("plan store should not be used")

    def get(self, *, pot_id: str, plan_id: str):
        raise AssertionError("plan store should not be used")

    def list(self, **_kwargs):
        raise AssertionError("plan store should not be used")


@pytest.fixture()
def shared_graph(tmp_path):
    # The async writer queries from worker threads, so the pool ends up with
    # several connections and redislite's own close() would leave the server up.
    with embedded_falkordb(tmp_path / "context_graph.db") as db:
        yield db.select_graph("context_graph")


def test_search_profile_reports_the_actual_reads_without_replaying_them(
    shared_graph, monkeypatch
) -> None:
    from potpie_context_engine.application.services.graph_service import (
        DefaultGraphService,
    )
    from potpie_context_engine.core.ports.agent_context import SearchRequest

    shared_graph.query(
        "CREATE (src:Entity {group_id:$gid, entity_key:'service:private-api'}) "
        "WITH src UNWIND $edges AS e CREATE (src)"
        "-[:RELATES_TO {group_id:$gid, name:'DEPENDS_ON', subject_key:'service:private-api', "
        "object_key:e.dst, claim_key:e.dst, subgraph:'infra_topology', valid_until:e.expiry}]->"
        "(:Entity {group_id:$gid, entity_key:e.dst})",
        params={
            "gid": "private-pot",
            "edges": [
                {"dst": "private-live", "expiry": None},
                {"dst": "private-old", "expiry": "2000-01-01T00:00:00Z"},
            ],
        },
    )
    service = DefaultGraphService(
        FalkorDBGraphBackend(_Settings(), graph_provider=lambda _pot: shared_graph)
    )
    request = SearchRequest(
        pot_id="private-pot",
        query="private question",
        include=("infra_topology",),
        scope={"service": "private-api"},
    )
    # Use the driver's own record sets and times as the oracle, not the
    # counters in the profiler. A later predicate pushdown may fetch fewer.
    observed = []
    replays = []
    # Reads go through GRAPH.RO_QUERY.
    query = shared_graph.ro_query
    native_profile = shared_graph.profile

    def observe(cypher, *, params):
        result = query(cypher, params=params)
        observed.append(
            (cypher.strip(), len(result.result_set), result.run_time_ms, params)
        )
        return result

    def observe_replay(cypher, *, params):
        replays.append((cypher.strip(), params, len(observed)))
        return native_profile(cypher, params=params)

    monkeypatch.setattr(shared_graph, "ro_query", observe)
    monkeypatch.setattr(shared_graph, "profile", observe_replay)
    plain = service.search(request)
    baseline = [(text, rows) for text, rows, _, _ in observed]
    observed.clear()
    traced = service.search(replace(request, profile=True))
    assert traced.items == plain.items
    assert [i.payload["object_key"] for i in traced.items] == ["private-live"]
    profile = traced.metadata["search_profile"]
    statements = [s for s in profile["spans"] if s["name"] == "statement"]
    assert profile["statement_count"] == len(statements) == len(observed) > 0
    assert not replays and "db_plan" not in profile
    assert [s["statement_number"] for s in statements] == list(
        range(1, len(observed) + 1)
    )
    assert (
        [
            (profile["templates"][s["template_id"]], s["rows_returned"])
            for s in statements
        ]
        == baseline
        == [(text, rows) for text, rows, _, _ in observed]
    )
    assert [s.get("db_ms", 0) for s in statements] == [ms for _, _, ms, _ in observed]
    lookup = next(
        s for s in profile["spans"] if s.get("filters", {}).get("subject_key_in")
    )
    assert lookup["rows_after_filter"] == lookup["rows_kept"] == 1
    assert any(
        s["parent_id"] == lookup["id"] and s["bindings"].get("subjects") == 1
        for s in statements
    )
    # A claim read binds only the filters its query tests: nothing checked
    # on hydrated rows, and no flag, reaches the statement or its shape.
    first_match = next(s for s in statements if s["operation"] == "claim_match")
    _, _, _, params = observed[first_match["statement_number"] - 1]
    assert {"include_retired", "include_invalid", "query_time"}.isdisjoint(params)
    bindings = first_match["bindings"]
    assert bindings.keys() == params.keys()
    assert "objects" not in bindings
    assert "private" not in json.dumps(profile)

    # Rescoring is a later statement, selected here by its bindings.
    number = next(
        n for n, (_, _, _, binds) in enumerate(observed, 1) if binds.get("claim_keys")
    )
    assert number > 1
    observed.clear()
    diagnosed = service.search(replace(request, profile_plan=number))
    assert diagnosed.items == plain.items
    trace = diagnosed.metadata["search_profile"]
    text, rows, _, binds = observed[number - 1]
    assert replays == [(text, binds, len(baseline))]  # only after all retrievals
    assert len(observed) == trace["statement_count"] == len(baseline)
    plan = trace["db_plan"]
    selected = next(s for s in trace["spans"] if s["id"] == plan["span_id"])
    assert selected["statement_number"] == plan["statement_number"] == number
    assert plan["kind"] == "replayed_actual" and plan["status"] == "ok"
    assert plan["operators"][0]["rows"] == rows == 1
    assert any(op["depth"] > 0 and op["db_ms"] >= 0 for op in plan["operators"])
    assert "private" not in json.dumps(trace)

    def denied(*args, **kwargs):
        raise RuntimeError("private binding in DB error")

    monkeypatch.setattr(shared_graph, "profile", denied)
    unavailable = service.search(replace(request, profile_plan=number))
    trace = unavailable.metadata["search_profile"]
    assert (
        unavailable.items == plain.items and trace["db_plan"]["status"] == "unavailable"
    )
    assert "private" not in json.dumps(trace)


def test_write_read_reset_roundtrip(shared_graph) -> None:
    settings = _Settings()
    # One shared embedded handle into both adapters (as build_container does).
    writer = FalkorDBGraphWriter(settings, graph=shared_graph)
    reader = FalkorDBClaimQueryStore(settings, graph=shared_graph)
    pot = "potA"
    prov = ProvenanceRef(pot_id=pot, source_event_id="e1", source_system="agent")

    assert writer.enabled is True

    async def _seed() -> dict:
        assert await writer.ensure_indexes() is True
        n_ent = await writer.upsert_entities(
            pot,
            [
                EntityUpsert("service:web", ("Entity", "Service"), {"name": "web"}),
                EntityUpsert("service:auth", ("Entity", "Service"), {"name": "auth"}),
            ],
            prov,
        )
        n_edge = await writer.upsert_edges(
            pot,
            [
                EdgeUpsert(
                    "DEPENDS_ON",
                    "service:web",
                    "service:auth",
                    {"fact": "web depends on auth"},
                )
            ],
            prov,
        )
        # Duplicate identical edge upsert must not create a second live claim.
        await writer.upsert_edges(
            pot,
            [
                EdgeUpsert(
                    "DEPENDS_ON",
                    "service:web",
                    "service:auth",
                    {"fact": "web depends on auth"},
                )
            ],
            prov,
        )
        return {"n_ent": n_ent, "n_edge": n_edge}

    out = asyncio.run(_seed())
    assert out["n_ent"] == 2
    assert out["n_edge"] == 1

    rows = reader.find_claims(
        ClaimQueryFilter(pot_id=pot, predicate_in=("DEPENDS_ON",))
    )
    assert len(rows) == 1
    assert rows[0].predicate == "DEPENDS_ON"
    assert rows[0].subject_key == "service:web"
    assert rows[0].object_key == "service:auth"
    assert rows[0].fact == "web depends on auth"

    labels = reader.entity_labels(
        pot_id=pot, entity_keys=["service:web", "service:auth"]
    )
    assert "Service" in labels["service:web"]

    # Resolve raw invalidation inside the atomic backend. The low-level writer
    # consumes frozen closures and cannot select correction targets itself.
    backend = FalkorDBGraphBackend(settings, graph_provider=lambda _pot: shared_graph)
    invalidated = backend.mutation.apply(
        MutationBatch(
            invalidations=[
                InvalidationOp(
                    target_entity_key=None,
                    target_edge=("DEPENDS_ON", "service:web", "service:auth"),
                    reason="test",
                )
            ]
        ),
        expected_pot_id=pot,
    )
    assert invalidated.ok
    assert (
        invalidated.execution.version_after == invalidated.execution.version_before + 1
    )
    assert (
        reader.find_claims(ClaimQueryFilter(pot_id=pot, predicate_in=("DEPENDS_ON",)))
        == []
    )
    history = reader.find_claims(
        ClaimQueryFilter(
            pot_id=pot, predicate_in=("DEPENDS_ON",), include_invalidated=True
        )
    )
    assert len(history) == 1
    assert history[0].record_id == rows[0].record_id
    assert history[0].valid_at == rows[0].valid_at
    assert history[0].invalid_at is not None

    # reset_pot clears the partition with the Neo4j-parity result contract.
    final = asyncio.run(writer.reset_pot(pot))
    assert final["ok"] is True
    assert final["group_id_nodes_remaining"] == 0


def test_entity_upsert_rejects_canonical_labels_conflicting_with_key(
    shared_graph,
) -> None:
    settings = _Settings()
    writer = FalkorDBGraphWriter(settings, graph=shared_graph)
    reader = FalkorDBClaimQueryStore(settings, graph=shared_graph)
    pot = "potRetype"
    prov = ProvenanceRef(pot_id=pot, source_event_id="e1", source_system="agent")
    key = "environment:production"

    async def _write() -> None:
        await writer.upsert_entities(
            pot,
            [
                EntityUpsert(
                    key,
                    (
                        "Entity",
                        "Activity",
                        "ConfigVariable",
                        "DeploymentTarget",
                        "Environment",
                    ),
                    {"name": "production"},
                )
            ],
            prov,
        )

    asyncio.run(_write())

    assert set(reader.entity_labels(pot_id=pot, entity_keys=[key])[key]) == {
        "Entity",
        "Environment",
    }


def test_direct_upsert_refuses_a_key_whose_node_lost_its_entity_label(
    shared_graph,
) -> None:
    writer = FalkorDBGraphWriter(_Settings(), graph=shared_graph)
    pot = "potUnlabeled"
    prov = ProvenanceRef(pot_id=pot, source_event_id="e1", source_system="agent")
    item = EntityUpsert("service:db", ("Entity", "Service"), {"name": "db"})

    asyncio.run(writer.upsert_entities(pot, [item], prov))
    shared_graph.query(
        "MATCH (e:Entity {group_id:$pot,entity_key:'service:db'}) REMOVE e:Entity",
        params={"pot": pot},
    )
    with pytest.raises(ValueError, match="missing its Entity label"):
        asyncio.run(writer.upsert_entities(pot, [item], prov))
    assert shared_graph.ro_query(
        "MATCH (e {group_id:$pot,entity_key:'service:db'}) RETURN count(e)",
        params={"pot": pot},
    ).result_set == [[1]]


def test_entity_label_repair_cleans_existing_pollution(shared_graph) -> None:
    settings = _Settings()
    backend = FalkorDBGraphBackend(
        settings,
        graph_provider=lambda _pot: shared_graph,
    )
    workbench = GraphWorkbenchService(
        backend=backend,
        plan_store=_UnusedPlanStore(),
    )
    reader = FalkorDBClaimQueryStore(settings, graph=shared_graph)
    pot = "potRepairLabels"
    key = "environment:production"
    shared_graph.query(
        "MERGE (e:Entity {group_id: $gid, entity_key: $key}) "
        "SET e:Activity:ConfigVariable:DeploymentTarget:Environment, "
        "e.record_id = 'fixture-environment', e.uuid = 'fixture-environment'",
        params={"gid": pot, "key": key},
    )

    before = workbench.quality(pot_id=pot, report="entity-label-drift")
    report = backend.analytics.repair(pot, targets=["entity_labels"])
    after = workbench.quality(pot_id=pot, report="entity-label-drift")

    assert before.status == "degraded"
    assert before.findings[0].entity_keys == (key,)
    assert report.repaired == {"entity_labels": 1}
    assert after.status == "ok"
    assert after.findings == ()
    assert set(reader.entity_labels(pot_id=pot, entity_keys=[key])[key]) == {
        "Entity",
        "Environment",
    }


def test_vector_search_orders_by_cosine_distance(shared_graph) -> None:
    settings = _Settings()
    embedder = _FakeEmbedder()
    writer = FalkorDBGraphWriter(settings, graph=shared_graph, embedder=embedder)
    reader = FalkorDBClaimQueryStore(settings, graph=shared_graph, embedder=embedder)
    pot = "potV"
    prov = ProvenanceRef(pot_id=pot, source_event_id="e1", source_system="agent")

    # A pot this small has no vector index of its own accord; this is the
    # search a large pot gets.
    ensure_pot_indexes(
        shared_graph, vector_dimensions=embedder.dimensions, vector_min_facts=0
    )

    async def _seed() -> None:
        await writer.upsert_entities(
            pot,
            [
                EntityUpsert("service:web", ("Entity", "Service"), {}),
                EntityUpsert("service:auth", ("Entity", "Service"), {}),
                EntityUpsert("service:db", ("Entity", "Service"), {}),
            ],
            prov,
        )
        await writer.upsert_edges(
            pot,
            [
                EdgeUpsert(
                    "DEPENDS_ON",
                    "service:web",
                    "service:auth",
                    {"fact": "web depends on auth login"},
                ),
                EdgeUpsert(
                    "DEPENDS_ON",
                    "service:web",
                    "service:db",
                    {"fact": "web stores data in database"},
                ),
            ],
            prov,
        )

    asyncio.run(_seed())

    rows = reader.find_claims(
        ClaimQueryFilter(pot_id=pot, fact_query="login auth", limit=2)
    )

    assert [r.object_key for r in rows] == ["service:auth", "service:db"]
    assert rows[0].properties["semantic_similarity"] == pytest.approx(1.0)
    assert rows[1].properties["semantic_similarity"] == pytest.approx(0.0)


@pytest.mark.parametrize("fact_query", [None, "login auth"])
def test_source_ref_filters_accept_legacy_scalars(shared_graph, fact_query) -> None:
    """Exercise real Cypher with mixed stored types and case-insensitive OR matching."""
    settings = _Settings()
    ensure_pot_indexes(
        shared_graph, vector_dimensions=_FakeEmbedder.dimensions, vector_min_facts=0
    )
    for key, refs, primary, gid in [
        ("scalar", "ref:a", "ref:primary", "p1"),
        ("array", ["ref:b", "ref:c"], "ref:other", "p1"),
        ("missing", None, "ref:d", "p1"),
        ("empty", [], "ref:empty", "p1"),
        ("substring", "ref:ab", "ref:none", "p1"),
        ("mixed", ["Ref:Mixed"], " Ref:Upper ", "p1"),
        ("other-pot", "ref:a", "ref:primary", "p2"),
    ]:
        shared_graph.query(
            "CREATE (a:Entity {group_id: $gid, entity_key: $key})"
            "-[r:RELATES_TO {group_id: $gid, name: 'DEPENDS_ON',"
            " subject_key: $key, object_key: 'service:auth', claim_key: $key,"
            " fact: 'login auth', source_ref: $primary, source_refs: $refs}]->"
            "(b:Entity {group_id: $gid, entity_key: 'service:auth'}) "
            "SET r.fact_embedding = vecf32([1.0, 0.0, 0.0])",
            params={"gid": gid, "key": key, "refs": refs, "primary": primary},
        )
    reader = FalkorDBClaimQueryStore(
        settings, graph=shared_graph, embedder=_FakeEmbedder()
    )
    # The lexical read and exact ranking return the same claims, so a broken
    # index filter would pass unseen: check what the index query returned.
    ranked: list[list] = []
    nearest = reader._nearest_by_index

    def recording(*args, **kwargs):
        scored = nearest(*args, **kwargs)
        ranked.append([row for _, row in scored])
        return scored

    reader._nearest_by_index = recording
    for refs, expected in [
        (("ref:a",), {"scalar"}),
        (("ref:c",), {"array"}),
        (("ref:a", "ref:c", "ref:d"), {"scalar", "array", "missing"}),
        (("ref:primary",), {"scalar"}),
        (("REF:A",), {"scalar"}),
        (("ref:mixed",), {"mixed"}),
        (("ref:upper",), {"mixed"}),
        ((), {"scalar", "array", "missing", "empty", "substring", "mixed"}),
    ]:
        rows = reader.find_claims(
            ClaimQueryFilter(
                pot_id="p1", source_ref_in=refs, fact_query=fact_query, limit=20
            )
        )
        assert {row.claim_key for row in rows} == expected
        if fact_query:
            assert {row.claim_key for row in ranked.pop()} == expected
        if "scalar" in expected:
            assert next(
                row for row in rows if row.claim_key == "scalar"
            ).source_refs == ("ref:a",)
    if not fact_query:
        assert (
            reader.find_claims(
                ClaimQueryFilter(pot_id="p1", source_ref_in=("ref:unknown",))
            )
            == []
        )


@pytest.mark.parametrize("refs", ["ref:a", ["ref:a", "ref:b"]])
def test_writer_persists_source_refs_as_native_arrays(shared_graph, refs) -> None:
    writer = FalkorDBGraphWriter(_Settings(), graph=shared_graph)
    prov = ProvenanceRef(pot_id="p1", source_event_id="e1", source_system="agent")

    async def seed():
        await writer.upsert_entities(
            "p1",
            [
                EntityUpsert("service:web", ("Entity", "Service"), {}),
                EntityUpsert("service:auth", ("Entity", "Service"), {}),
            ],
            prov,
        )
        await writer.upsert_edges(
            "p1",
            [
                EdgeUpsert(
                    "DEPENDS_ON", "service:web", "service:auth", {"source_refs": refs}
                )
            ],
            prov,
        )

    asyncio.run(seed())
    result = shared_graph.query("MATCH ()-[r:RELATES_TO]->() RETURN r.source_refs")
    assert result.result_set == [[[refs] if isinstance(refs, str) else refs]]
    reader = FalkorDBClaimQueryStore(_Settings(), graph=shared_graph)
    assert (
        len(reader.find_claims(ClaimQueryFilter(pot_id="p1", source_ref_in=("ref:a",))))
        == 1
    )


@pytest.mark.parametrize("same_source", [True, False])
@pytest.mark.parametrize("separate_batches", [True, False])
def test_environment_claims_survive_normalization_storage_and_reassertion(
    shared_graph, same_source, separate_batches
):
    from potpie_context_engine.core.entity_canonicalization import (
        canonicalize_reconciliation_plan,
    )
    from potpie_context_engine.core.reconciliation import MutationBatch

    writer = FalkorDBGraphWriter(
        _Settings(), graph=shared_graph, embedder=_FakeEmbedder()
    )
    reader = FalkorDBClaimQueryStore(_Settings(), graph=shared_graph)
    prov = ProvenanceRef(pot_id="env-test", source_event_id="seed")
    edges = [
        EdgeUpsert(
            "CONFIGURES",
            "service:api",
            "config:mode",
            {
                "claim_key": f"claim:{env}",
                "environment": env,
                "source_ref": "fixture:config" if same_source else f"fixture:{env}",
                "fact": fact,
            },
        )
        for env, fact in [("prod", "auth production"), ("staging", "sandbox only")]
    ]

    async def write():
        await writer.upsert_entities(
            "env-test",
            [
                EntityUpsert("service:api", ("Entity", "Service")),
                EntityUpsert("config:mode", ("Entity", "ConfigVariable")),
            ],
            prov,
        )
        batches = [[edge] for edge in edges] if separate_batches else [edges]
        for group in batches:
            batch = MutationBatch(edge_upserts=group)
            canonicalize_reconciliation_plan(batch)
            await writer.upsert_edges("env-test", batch.edge_upserts, prov)
        await writer.upsert_edges("env-test", edges, prov)

    asyncio.run(write())
    claims = reader.find_claims(ClaimQueryFilter(pot_id="env-test"))
    assert len(claims) == 2
    assert {row.claim_key: row.fact for row in claims} == {
        "claim:prod": "auth production",
        "claim:staging": "sandbox only",
    }
    vectors = shared_graph.query(
        "MATCH ()-[r:RELATES_TO]->() RETURN r.claim_key, "
        "vec.cosineDistance(r.fact_embedding, vecf32([1, 0, 0]))"
    ).result_set
    # FalkorDBLite 0.13.1 on ARM64 returns ~1e-10 rather than 0.0 for equal vectors.
    assert dict(vectors) == pytest.approx(
        {"claim:prod": 0.0, "claim:staging": 1.0}, abs=1e-6
    )

    from potpie_context_engine.adapters.outbound.graph.falkordb_inspection import (
        FalkorDBInspection,
    )

    inspection = FalkorDBInspection(settings=_Settings(), graph=shared_graph)
    neighborhood = inspection.neighborhood(
        pot_id="env-test", entity_key="service:api", depth=2
    )
    assert len(neighborhood.edges) == 2
    assert {edge.properties["claim_key"] for edge in neighborhood.edges} == {
        "claim:prod",
        "claim:staging",
    }


def test_vector_search_finds_a_pot_ranked_below_other_pots(shared_graph) -> None:
    """The index ranks every pot together; another pot's closer claims must
    not hide this pot's matches or cut its page short."""
    settings = _Settings()
    writer = FalkorDBGraphWriter(settings, graph=shared_graph, embedder=_FakeEmbedder())
    assert asyncio.run(writer.ensure_indexes()) is True
    for gid, count, vector in [
        ("noise", 60, [1.0, 0.0, 0.0]),
        ("mine", 12, [0.8, 0.6, 0.0]),
    ]:
        for i in range(count):
            shared_graph.query(
                "CREATE (a:Entity {group_id: $gid, entity_key: $key})"
                "-[r:RELATES_TO {group_id: $gid, name: 'DEPENDS_ON',"
                " subject_key: $key, object_key: 'service:auth', claim_key: $key,"
                " fact: 'login auth'}]->"
                "(b:Entity {group_id: $gid, entity_key: 'service:auth'}) "
                "SET r.fact_embedding = vecf32($vector)",
                params={"gid": gid, "key": f"service:{gid}{i}", "vector": vector},
            )
    reader = FalkorDBClaimQueryStore(
        settings, graph=shared_graph, embedder=_FakeEmbedder()
    )

    def no_fallback(*_args):
        raise AssertionError("vector query unexpectedly fell back to lexical")

    reader._find_claims_lexical = no_fallback

    page = reader.find_claims(
        ClaimQueryFilter(pot_id="mine", fact_query="login auth", limit=2)
    )
    everything = reader.find_claims(
        ClaimQueryFilter(pot_id="mine", fact_query="login auth")
    )

    assert len(page) == 2
    assert len(everything) == 12
    assert {row.pot_id for row in page + everything} == {"mine"}
    assert page[0].properties["semantic_similarity"] == pytest.approx(0.8, abs=1e-6)


def test_neighborhood_keeps_only_current_claims_and_whole_edges(shared_graph) -> None:
    from potpie_context_engine.adapters.outbound.graph.falkordb_inspection import (
        FalkorDBInspection,
    )

    for src, tgt, extra in [
        ("hub", "n1", {}),
        ("hub", "n2", {}),
        ("hub", "later", {"valid_at": "2999-01-01T00:00:00+00:00"}),
        ("hub", "ended", {"valid_until": "2000-01-01T00:00:00+00:00"}),
        ("n1", "c1", {}),
        ("c1", "c2", {}),
        ("c2", "c3", {}),
        ("c3", "c4", {}),
    ]:
        shared_graph.query(
            "MERGE (a:Entity {group_id: 'p', entity_key: $src}) "
            "MERGE (b:Entity {group_id: 'p', entity_key: $tgt}) "
            "CREATE (a)-[r:RELATES_TO {group_id: 'p', name: 'LINKS',"
            " subject_key: $src, object_key: $tgt, claim_key: $src + '>' + $tgt}]->(b) "
            "SET r += $extra",
            params={"src": src, "tgt": tgt, "extra": extra},
        )
    inspection = FalkorDBInspection(settings=_Settings(), graph=shared_graph)

    def walk(**kwargs):
        sl = inspection.neighborhood(pot_id="p", entity_key="hub", **kwargs)
        edges = {(e.from_key, e.to_key) for e in sl.edges}
        nodes = {n.key for n in sl.nodes}
        assert {key for edge in edges for key in edge} <= nodes
        return edges, nodes, sl.truncated

    # Claims not yet valid, or no longer valid, are not current structure.
    assert walk(depth=1) == ({("hub", "n1"), ("hub", "n2")}, {"hub", "n1", "n2"}, False)
    # A capped walk keeps each kept edge's far end.
    assert walk(depth=1, limit=1) == ({("hub", "n1")}, {"hub", "n1"}, True)
    # Four hops is the cap; the chain goes one further.
    assert walk(depth=4)[2] is False
    edges, nodes, truncated = walk(depth=9)
    assert truncated is True
    assert "c4" not in nodes and ("c2", "c3") in edges
    # A chain that ends at the depth cap is complete.
    chain = inspection.neighborhood(
        pot_id="p", entity_key="n1", depth=9, direction="out"
    )
    assert len(chain.edges) == 4 and chain.truncated is False


def test_slice_limit_counts_only_current_edges(shared_graph) -> None:
    from potpie_context_engine.adapters.outbound.graph.falkordb_inspection import (
        FalkorDBInspection,
    )

    for tgt, extra in [
        ("b", {"valid_until": "2000-01-01T00:00:00+00:00"}),
        ("c", {"valid_at": "2999-01-01T00:00:00+00:00"}),
        ("d", {}),
    ]:
        shared_graph.query(
            "MERGE (a:Entity {group_id: 'q', entity_key: 'a'}) "
            "MERGE (b:Entity {group_id: 'q', entity_key: $tgt}) "
            "CREATE (a)-[r:RELATES_TO {group_id: 'q', name: 'LINKS',"
            " subject_key: 'a', object_key: $tgt, claim_key: $tgt}]->(b) "
            "SET r += $extra",
            params={"tgt": tgt, "extra": extra},
        )
    inspection = FalkorDBInspection(settings=_Settings(), graph=shared_graph)

    sl = inspection.slice(pot_id="q", filter_=ClaimQueryFilter(pot_id="q", limit=1))

    assert [(e.from_key, e.to_key) for e in sl.edges] == [("a", "d")]
    assert sl.truncated is False


def test_filtered_slice_keeps_only_edges_with_both_ends_shown(shared_graph) -> None:
    from potpie_context_engine.adapters.outbound.graph.falkordb_inspection import (
        FalkorDBInspection,
    )

    settings = _Settings()
    for src, tgt in [("a", "gone"), ("a", "b")]:
        shared_graph.query(
            "MERGE (a:Entity {group_id: 'r', entity_key: $src}) "
            "MERGE (b:Entity {group_id: 'r', entity_key: $tgt}) "
            "CREATE (a)-[:RELATES_TO {group_id: 'r', name: 'LINKS', environment: 'prod',"
            " subject_key: $src, object_key: $tgt, claim_key: $tgt}]->(b)",
            params={"src": src, "tgt": tgt},
        )
    shared_graph.query(
        "MATCH (e:Entity {group_id: 'r', entity_key: 'gone'}) SET e.retired = true"
    )
    inspection = FalkorDBInspection(
        settings=settings,
        graph=shared_graph,
        claim_query=FalkorDBClaimQueryStore(settings, graph=shared_graph),
    )

    def shown(**kwargs):
        sl = inspection.slice(
            pot_id="r",
            filter_=ClaimQueryFilter(pot_id="r", environment_in=("prod",), **kwargs),
        )
        edges = {(e.from_key, e.to_key) for e in sl.edges}
        assert {k for edge in edges for k in edge} <= {n.key for n in sl.nodes}
        return edges

    # A retired end hides its claim, unless the caller asks for retired ones.
    assert shown() == {("a", "b")}
    assert shown(include_retired=True) == {("a", "b"), ("a", "gone")}
