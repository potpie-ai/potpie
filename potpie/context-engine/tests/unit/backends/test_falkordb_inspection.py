"""Unit tests for the FalkorDB graph-inspection adapter.

A fake graph handle returns canned ``result_set`` rows (the FalkorDB row shape
``_records_from_result`` normalizes), so these run without redislite.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from potpie_context_engine.adapters.outbound.graph.falkordb_inspection import (
    FalkorDBInspection,
)
from potpie_context_engine.core.ports.claim_query import ClaimQueryFilter, ClaimRow

POT = "pot_test"


class _FakeResult:
    def __init__(self, names: list[str], rows: list[list[Any]]) -> None:
        self.header = [[1, n] for n in names]
        self.result_set = rows


class _FakeGraph:
    """Routes the inspection cyphers to canned results by content."""

    def __init__(self) -> None:
        self.queries: list[str] = []

    def query(self, cypher: str, params: dict[str, Any] | None = None) -> _FakeResult:
        self.queries.append(cypher)
        if "$frontier" in cypher:  # neighborhood incident edges
            return _FakeResult(
                ["source", "target", "predicate"],
                [["person:y", "repo:x", "PERFORMED"]],
            )
        if "$keys" in cypher:  # hydrate nodes
            return _FakeResult(
                ["key", "labels", "props"],
                [
                    ["repo:x", ["Entity", "Repository"], {"name": "x"}],
                    ["person:y", ["Entity", "Person"], {"name": "y"}],
                ],
            )
        if "a.entity_key AS source" in cypher:  # slice edges
            return _FakeResult(
                ["source", "target", "predicate"],
                [["person:y", "repo:x", "PERFORMED"]],
            )
        # slice nodes
        return _FakeResult(
            ["key", "labels", "props"],
            [
                [
                    "repo:x",
                    ["Entity", "Repository"],
                    {"name": "x", "fact_embedding": [0.1] * 64, "group_id": POT},
                ],
                ["person:y", ["Entity", "Person"], {"name": "y"}],
            ],
        )


class _ScopedClaimQuery:
    def __init__(self) -> None:
        self.filters: list[ClaimQueryFilter] = []

    def find_claims(self, filter_: ClaimQueryFilter) -> list[ClaimRow]:
        self.filters.append(filter_)
        return [
            ClaimRow(
                pot_id=POT,
                predicate="DEPLOYED_TO",
                subject_key="service:web",
                object_key="environment:prod",
                claim_key="c1",
                subgraph="deployments",
                valid_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
            )
        ]


class _CapGraph:
    def __init__(self, *, extra_node: bool = False, extra_edge: bool = False) -> None:
        self.extra_node = extra_node
        self.extra_edge = extra_edge

    def query(self, cypher: str, params: dict[str, Any] | None = None) -> _FakeResult:
        params = params or {}
        if "a.entity_key AS source" in cypher:
            edge_count = params["limit"] - (0 if self.extra_edge else 1)
            rows = [["person:y", "repo:x", "PERFORMED"]] * edge_count
            return _FakeResult(["source", "target", "predicate"], rows)
        node_count = params["limit"] - (0 if self.extra_node else 1)
        rows = [["repo:x", ["Entity", "Repository"], {"name": "x"}]] * node_count
        return _FakeResult(["key", "labels", "props"], rows)


def test_slice_returns_nodes_and_edges_and_strips_embeddings() -> None:
    insp = FalkorDBInspection(settings=object(), graph=_FakeGraph())
    sl = insp.slice(pot_id=POT, filter_=ClaimQueryFilter(pot_id=POT))
    assert sl.pot_id == POT
    assert {n.key for n in sl.nodes} == {"repo:x", "person:y"}
    repo = next(n for n in sl.nodes if n.key == "repo:x")
    assert ("Entity", "Repository") == repo.labels
    # embedding + group_id are dropped from the explorer payload
    assert "fact_embedding" not in repo.properties
    assert "group_id" not in repo.properties
    assert repo.properties["name"] == "x"
    assert len(sl.edges) == 1
    e = sl.edges[0]
    assert (e.from_key, e.predicate, e.to_key) == ("person:y", "PERFORMED", "repo:x")


def test_neighborhood_bfs_collects_incident_edges_and_hydrates() -> None:
    insp = FalkorDBInspection(settings=object(), graph=_FakeGraph())
    sl = insp.neighborhood(pot_id=POT, entity_key="repo:x", depth=1)
    assert {n.key for n in sl.nodes} == {"repo:x", "person:y"}
    assert len(sl.edges) == 1
    assert sl.edges[0].predicate == "PERFORMED"


def test_neighborhood_clamps_depth() -> None:
    g = _FakeGraph()
    insp = FalkorDBInspection(settings=object(), graph=g)
    # depth far over the cap must not loop unbounded (one frontier round here
    # since the fake always returns the same edge → BFS converges immediately).
    insp.neighborhood(pot_id=POT, entity_key="repo:x", depth=99)
    incident_rounds = sum(1 for q in g.queries if "$frontier" in q)
    assert 1 <= incident_rounds <= 4


def test_slice_uses_claim_query_for_scoped_filters() -> None:
    claim_query = _ScopedClaimQuery()
    insp = FalkorDBInspection(
        settings=object(),
        graph=_FakeGraph(),
        claim_query=claim_query,
    )

    sl = insp.slice(
        pot_id=POT,
        filter_=ClaimQueryFilter(pot_id=POT, subgraph_in=("deployments",), limit=1),
    )

    assert claim_query.filters
    assert claim_query.filters[0].limit == 2
    assert len(sl.edges) == 1
    assert sl.edges[0].predicate == "DEPLOYED_TO"
    assert {node.key for node in sl.nodes} == {"repo:x", "person:y"}
    assert sl.truncated is False


def test_slice_keeps_unscoped_limit_on_full_graph_path() -> None:
    claim_query = _ScopedClaimQuery()
    insp = FalkorDBInspection(
        settings=object(),
        graph=_FakeGraph(),
        claim_query=claim_query,
    )

    sl = insp.slice(
        pot_id=POT,
        filter_=ClaimQueryFilter(pot_id=POT, limit=1),
    )

    assert claim_query.filters == []
    assert {node.key for node in sl.nodes} == {"repo:x", "person:y"}
    assert len(sl.edges) == 1


def test_slice_does_not_mark_exact_cap_as_truncated() -> None:
    insp = FalkorDBInspection(settings=object(), graph=_CapGraph())

    sl = insp.slice(pot_id=POT, filter_=ClaimQueryFilter(pot_id=POT))

    assert sl.truncated is False


def test_slice_marks_over_cap_results_as_truncated() -> None:
    insp = FalkorDBInspection(
        settings=object(),
        graph=_CapGraph(extra_node=True, extra_edge=True),
    )

    sl = insp.slice(pot_id=POT, filter_=ClaimQueryFilter(pot_id=POT))

    assert sl.truncated is True


def test_in_memory_neighborhood_preserves_parallel_claims() -> None:
    from potpie_context_engine.adapters.outbound.graph.backends.in_memory_backend import (
        _Inspection,
        InMemoryClaimQueryStore,
    )

    store = InMemoryClaimQueryStore()
    store.rows.extend(
        ClaimRow(
            pot_id=POT,
            predicate="CONFIGURES",
            subject_key="service:api",
            object_key="config:mode",
            claim_key=f"claim:{env}",
            environment=env,
        )
        for env in ("prod", "staging")
    )
    result = _Inspection(store).neighborhood(
        pot_id=POT, entity_key="service:api", depth=2
    )
    assert len(result.edges) == 2
    assert {edge.properties["claim_key"] for edge in result.edges} == {
        "claim:prod",
        "claim:staging",
    }


class _UnorderedGraph:
    """Answers the frontier query with rows in a shuffled order."""

    def query(self, cypher: str, params: dict[str, Any] | None = None) -> _FakeResult:
        if "$frontier" in cypher:
            return _FakeResult(
                ["source", "target", "predicate"],
                [
                    ["repo:x", "docsection:readme#1", "SECTION_OF"],
                    ["repo:x", "service:b", "DEPENDS_ON"],
                    ["document:d", "repo:x", "MENTIONS"],
                    ["repo:x", "service:a", "DEPENDS_ON"],
                ],
            )
        return _FakeResult(["key", "labels", "props"], [])


def test_falkordb_neighborhood_cuts_a_sorted_hop() -> None:
    insp = FalkorDBInspection(settings=object(), graph=_UnorderedGraph())

    cut = insp.neighborhood(pot_id=POT, entity_key="repo:x", depth=1, limit=2)
    whole = insp.neighborhood(pot_id=POT, entity_key="repo:x", depth=1, limit=4)

    # Domain edges first in key order; section and MENTIONS links last.
    assert [e.to_key for e in cut.edges] == ["service:a", "service:b"]
    assert cut.truncated is True
    assert [e.predicate for e in whole.edges][2:] == ["MENTIONS", "SECTION_OF"]
    assert whole.edges[:2] == cut.edges
    assert whole.truncated is False


def test_in_memory_neighborhood_limit_keeps_a_prefix_of_a_larger_limit() -> None:
    from potpie_context_engine.adapters.outbound.graph.backends.in_memory_backend import (
        _Inspection,
        InMemoryClaimQueryStore,
    )

    store = InMemoryClaimQueryStore()
    # Written in reverse, with a section link and a MENTIONS link written first.
    store.rows.extend(
        [
            ClaimRow(
                pot_id=POT,
                predicate="SECTION_OF",
                subject_key="docsection:a#1",
                object_key="service:hub",
                claim_key="claim:section",
            ),
            ClaimRow(
                pot_id=POT,
                predicate="MENTIONS",
                subject_key="document:a",
                object_key="service:hub",
                claim_key="claim:mention",
            ),
            *(
                ClaimRow(
                    pot_id=POT,
                    predicate="DEPENDS_ON",
                    subject_key="service:hub",
                    object_key=f"service:n{index}",
                    claim_key=f"claim:{index}",
                )
                for index in reversed(range(5))
            ),
            ClaimRow(
                pot_id=POT,
                predicate="DEPENDS_ON",
                subject_key="service:n0",
                object_key="service:far",
                claim_key="claim:far",
            ),
        ]
    )
    inspection = _Inspection(store)

    def walk(limit: int):
        return inspection.neighborhood(
            pot_id=POT, entity_key="service:hub", depth=2, limit=limit
        )

    whole = walk(50)
    assert [e.to_key for e in whole.edges[:5]] == [f"service:n{i}" for i in range(5)]
    # Hop 1 ends with the section and MENTIONS links, in key order; hop 2 follows.
    assert [e.predicate for e in whole.edges[5:7]] == ["SECTION_OF", "MENTIONS"]
    assert whole.edges[7].to_key == "service:far"
    assert whole.truncated is False
    for limit in range(1, len(whole.edges)):
        cut = walk(limit)
        assert cut.edges == whole.edges[:limit]
        assert cut.truncated is True
