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

    def ro_query(
        self, cypher: str, params: dict[str, Any] | None = None
    ) -> _FakeResult:
        self.queries.append(cypher)
        if (params or {}).get("skip"):  # every canned edge fits the first page
            return _FakeResult(["source", "target", "predicate"], [])
        if "$frontier" in cypher:  # neighborhood incident edges
            return _FakeResult(
                ["source", "target", "predicate"],
                [["person:y", "repo:x", "PERFORMED"]],
            )
        if "$keys" in cypher:  # hydrate whichever nodes are asked for
            return _FakeResult(
                ["key", "labels", "props"],
                [[key, ["Entity"], {"name": key}] for key in params["keys"]],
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

    def ro_query(
        self, cypher: str, params: dict[str, Any] | None = None
    ) -> _FakeResult:
        params = params or {}
        if params.get("skip"):  # every canned edge fits the first page
            return _FakeResult(["source", "target", "predicate"], [])
        if "a.entity_key AS source" in cypher:
            edge_count = params["limit"] - (0 if self.extra_edge else 1)
            # Both ends are among the nodes this fake returns.
            rows = [["repo:x", "repo:x", "PERFORMED"]] * edge_count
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
    # At most four hops and one probe past the cap, two directions each, and
    # each read ends with an empty page.
    assert 1 <= incident_rounds <= (4 + 1) * 2 * 2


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
    assert {node.key for node in sl.nodes} == {"service:web", "environment:prod"}
    # A filtered edge keeps the claim's own fields, not only its extras.
    assert sl.edges[0].properties["claim_key"] == "c1"
    assert sl.edges[0].properties["subgraph"] == "deployments"
    assert sl.truncated is False


def test_slice_honours_a_limit_without_other_filters() -> None:
    claim_query = _ScopedClaimQuery()
    insp = FalkorDBInspection(
        settings=object(),
        graph=_CapGraph(extra_edge=True),
        claim_query=claim_query,
    )

    sl = insp.slice(pot_id=POT, filter_=ClaimQueryFilter(pot_id=POT, limit=1))

    # A bare limit stays on the full-graph read.
    assert claim_query.filters == []
    assert len(sl.edges) == 1
    assert sl.truncated is True


def test_slice_uses_claim_query_for_any_other_filter() -> None:
    claim_query = _ScopedClaimQuery()
    insp = FalkorDBInspection(
        settings=object(), graph=_FakeGraph(), claim_query=claim_query
    )

    insp.slice(
        pot_id=POT, filter_=ClaimQueryFilter(pot_id=POT, environment_in=("prod",))
    )

    assert [f.environment_in for f in claim_query.filters] == [("prod",)]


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


def test_in_memory_neighborhood_matches_falkordb_rules() -> None:
    from potpie_context_engine.adapters.outbound.graph.backends.in_memory_backend import (
        _Inspection,
        InMemoryClaimQueryStore,
    )

    store = InMemoryClaimQueryStore()
    store.rows.extend(
        ClaimRow(
            pot_id=POT,
            predicate="LINKS",
            subject_key=src,
            object_key=tgt,
            claim_key=f"{src}>{tgt}",
            **extra,
        )
        for src, tgt, extra in [
            ("hub", "n2", {}),
            ("hub", "n1", {}),
            ("hub", "later", {"valid_at": datetime(2999, 1, 1, tzinfo=timezone.utc)}),
            (
                "hub",
                "ended",
                {"valid_until": datetime(2000, 1, 1, tzinfo=timezone.utc)},
            ),
            ("hub", "gone", {}),
            ("n1", "c1", {}),
            ("c1", "c2", {}),
            ("c2", "c3", {}),
            ("c3", "c4", {}),
        ]
    )
    # A claim touching a retired entity is hidden with it.
    store.entity_property_index[(POT, "gone")] = {"retired": True}
    inspection = _Inspection(store)

    def walk(**kwargs):
        sl = inspection.neighborhood(pot_id=POT, entity_key="hub", **kwargs)
        edges = {(e.from_key, e.to_key) for e in sl.edges}
        nodes = {n.key for n in sl.nodes}
        assert {key for edge in edges for key in edge} <= nodes
        return edges, nodes, sl.truncated

    assert walk(depth=1) == ({("hub", "n1"), ("hub", "n2")}, {"hub", "n1", "n2"}, False)
    assert walk(depth=1, limit=1) == ({("hub", "n1")}, {"hub", "n1"}, True)
    assert walk(depth=1, limit=0) == (set(), {"hub"}, True)
    assert walk(depth=4)[2] is False
    edges, nodes, truncated = walk(depth=9)
    assert truncated is True
    assert "c4" not in nodes and ("c2", "c3") in edges
    # A chain that ends at the depth cap is complete.
    chain = inspection.neighborhood(
        pot_id=POT, entity_key="n1", depth=9, direction="out"
    )
    assert len(chain.edges) == 4 and chain.truncated is False
    # A path follows only current claims too.
    assert inspection.path(pot_id=POT, from_key="hub", to_key="later").edges == ()
    assert len(inspection.path(pot_id=POT, from_key="hub", to_key="c1").edges) == 2


def test_filtered_slice_marks_retired_edges() -> None:
    class _RetiredClaims:
        def find_claims(self, filter_: ClaimQueryFilter) -> list[ClaimRow]:
            return [
                ClaimRow(
                    pot_id=POT,
                    predicate="LINKS",
                    subject_key="repo:x",
                    object_key="person:y",
                    claim_key="old",
                    retired=True,
                )
            ]

    insp = FalkorDBInspection(
        settings=object(), graph=_FakeGraph(), claim_query=_RetiredClaims()
    )

    sl = insp.slice(
        pot_id=POT, filter_=ClaimQueryFilter(pot_id=POT, include_retired=True)
    )

    assert [edge.properties.get("retired") for edge in sl.edges] == [True]


def test_filtered_slice_loads_every_end_when_the_server_cuts_reads() -> None:
    class _TwoClaims:
        def find_claims(self, filter_: ClaimQueryFilter) -> list[ClaimRow]:
            return [
                ClaimRow(
                    pot_id=POT,
                    predicate="LINKS",
                    subject_key=src,
                    object_key=tgt,
                    claim_key=src,
                    environment="prod",
                )
                for src, tgt in (("a", "b"), ("c", "d"))
            ]

    class _CutGraph(_FakeGraph):
        # The server returns at most two rows per read.
        def ro_query(self, cypher, params=None):
            result = super().ro_query(cypher, params)
            result.result_set = result.result_set[:2]
            return result

    for limit in ((2, True), (None, False)):
        insp = FalkorDBInspection(
            settings=object(), graph=_CutGraph(), claim_query=_TwoClaims()
        )
        insp._server_limit = lambda pot_id, limit=limit: limit
        sl = insp.slice(
            pot_id=POT,
            filter_=ClaimQueryFilter(pot_id=POT, environment_in=("prod",), limit=1),
        )
        assert [(e.from_key, e.to_key) for e in sl.edges] == [("a", "b")], limit
        assert sl.truncated is True


def test_filtered_slice_without_the_server_limit_flags_ends_that_did_not_load() -> None:
    class _OneClaim:
        def find_claims(self, filter_: ClaimQueryFilter) -> list[ClaimRow]:
            return [
                ClaimRow(
                    pot_id=POT,
                    predicate="LINKS",
                    subject_key="a",
                    object_key="b",
                    claim_key="a",
                    environment="prod",
                )
            ]

    class _OneRowGraph(_FakeGraph):
        # The server returns one row per read, and its limit is unreadable.
        def ro_query(self, cypher, params=None):
            result = super().ro_query(cypher, params)
            result.result_set = result.result_set[:1]
            return result

    insp = FalkorDBInspection(
        settings=object(), graph=_OneRowGraph(), claim_query=_OneClaim()
    )
    insp._server_limit = lambda pot_id: (None, False)

    sl = insp.slice(
        pot_id=POT,
        filter_=ClaimQueryFilter(pot_id=POT, environment_in=("prod",), limit=1),
    )

    assert sl.edges == ()
    assert sl.truncated is True


def test_filtered_slice_keeps_within_the_node_cap() -> None:
    class _DisjointClaims:
        def find_claims(self, filter_: ClaimQueryFilter) -> list[ClaimRow]:
            return [
                ClaimRow(
                    pot_id=POT,
                    predicate="LINKS",
                    subject_key=f"s{i}",
                    object_key=f"o{i}",
                    claim_key=f"c{i}",
                )
                for i in range(1001)
            ]

    insp = FalkorDBInspection(
        settings=object(), graph=_FakeGraph(), claim_query=_DisjointClaims()
    )

    sl = insp.slice(
        pot_id=POT, filter_=ClaimQueryFilter(pot_id=POT, environment_in=("prod",))
    )

    assert len(sl.edges) == 1000
    assert len(sl.nodes) == 2000
    assert sl.truncated is True


def test_filtered_slice_limit_counts_only_claims_with_shown_ends() -> None:
    class _HiddenFirst:
        def find_claims(self, filter_: ClaimQueryFilter) -> list[ClaimRow]:
            rows = [
                ClaimRow(
                    pot_id=POT,
                    predicate="LINKS",
                    subject_key="a",
                    object_key=tgt,
                    claim_key=tgt,
                )
                for tgt in ("hidden", "b")
            ]
            return rows[: filter_.limit]

    class _HidesOne(_FakeGraph):
        def ro_query(self, cypher, params=None):
            if params and "keys" in params:
                params = {
                    **params,
                    "keys": [k for k in params["keys"] if k != "hidden"],
                }
            return super().ro_query(cypher, params)

    insp = FalkorDBInspection(
        settings=object(), graph=_HidesOne(), claim_query=_HiddenFirst()
    )
    # The server has no row limit, so an end that did not load is hidden.
    insp._server_limit = lambda pot_id: (None, True)

    sl = insp.slice(
        pot_id=POT,
        filter_=ClaimQueryFilter(pot_id=POT, environment_in=("prod",), limit=1),
    )

    assert [(e.from_key, e.to_key) for e in sl.edges] == [("a", "b")]
    assert sl.truncated is False


def test_neighborhood_drops_edges_whose_ends_vanished_before_loading() -> None:
    class _ResetBeforeHydrate(_FakeGraph):
        def ro_query(self, cypher, params=None):
            if params and "keys" in params:  # the pot was reset meanwhile
                return _FakeResult(["key", "labels", "props"], [])
            return super().ro_query(cypher, params)

    insp = FalkorDBInspection(settings=object(), graph=_ResetBeforeHydrate())

    sl = insp.neighborhood(pot_id=POT, entity_key="repo:x", depth=1)

    assert sl.nodes == () and sl.edges == ()


def test_small_limits_still_read_edges_in_large_pages() -> None:
    expired = {"valid_until": "2000-01-01T00:00:00+00:00"}

    class _ManyExpired(_FakeGraph):
        def ro_query(self, cypher, params=None):
            if "a.entity_key AS source" in cypher:
                self.queries.append(cypher)
                rows = [["a", f"b{i}", "LINKS", expired] for i in range(2000)]
                page = rows[params["skip"] : params["skip"] + params["limit"]]
                return _FakeResult(["source", "target", "predicate", "props"], page)
            return super().ro_query(cypher, params)

    graph = _ManyExpired()
    insp = FalkorDBInspection(settings=object(), graph=graph)

    sl = insp.slice(pot_id=POT, filter_=ClaimQueryFilter(pot_id=POT, limit=0))

    assert sl.edges == ()
    # 2000 rejected rows take five pages, not one query each.
    assert sum("$skip" in q for q in graph.queries) == 5


def test_filtered_slice_refills_with_at_most_one_more_read() -> None:
    class _MostlyHidden:
        def __init__(self) -> None:
            self.limits: list[int | None] = []

        def find_claims(self, filter_: ClaimQueryFilter) -> list[ClaimRow]:
            self.limits.append(filter_.limit)
            rows = [
                ClaimRow(
                    pot_id=POT,
                    predicate="LINKS",
                    subject_key="a",
                    object_key=f"hidden{i}" if i < 5000 else "b",
                    claim_key=str(i),
                )
                for i in range(5001)
            ]
            return rows[: filter_.limit]

    class _HidesMost(_FakeGraph):
        def ro_query(self, cypher, params=None):
            if params and "keys" in params:
                params = {
                    **params,
                    "keys": [k for k in params["keys"] if not k.startswith("hidden")],
                }
            return super().ro_query(cypher, params)

    claims = _MostlyHidden()
    insp = FalkorDBInspection(settings=object(), graph=_HidesMost(), claim_query=claims)

    sl = insp.slice(
        pot_id=POT,
        filter_=ClaimQueryFilter(pot_id=POT, environment_in=("prod",), limit=1),
    )

    assert [(e.from_key, e.to_key) for e in sl.edges] == [("a", "b")]
    assert claims.limits == [2, None]


def test_paging_survives_a_server_that_cuts_pages_short() -> None:
    expired = {"valid_until": "2000-01-01T00:00:00+00:00"}

    class _CapsAtTwo(_FakeGraph):
        def ro_query(self, cypher, params=None):
            if "$frontier" in cypher:
                rows = [
                    ["hub", "old1", "LINKS", {"claim_key": "1", **expired}],
                    ["hub", "old2", "LINKS", {"claim_key": "2", **expired}],
                    ["hub", "new", "LINKS", {"claim_key": "3"}],
                ]
                # RESULTSET_SIZE=2: never more than two rows, whatever LIMIT asks.
                page = rows[params["skip"] : params["skip"] + params["limit"]][:2]
                return _FakeResult(["source", "target", "predicate", "props"], page)
            return super().ro_query(cypher, params)

    insp = FalkorDBInspection(settings=object(), graph=_CapsAtTwo())

    sl = insp.neighborhood(pot_id=POT, entity_key="hub", depth=1, limit=1)

    assert [(e.from_key, e.to_key) for e in sl.edges] == [("hub", "new")]


def test_full_slice_limit_skips_edges_past_the_node_cap() -> None:
    class _ManyNodes(_FakeGraph):
        def ro_query(self, cypher, params=None):
            if "a.entity_key AS source" in cypher:
                rows = [["k0000", "k2000", "LINKS"], ["k0001", "k0002", "LINKS"]]
                page = rows[params["skip"] : params["skip"] + params["limit"]]
                return _FakeResult(["source", "target", "predicate"], page)
            if "$keys" not in cypher:  # node page, cut at the node cap
                rows = [[f"k{i:04}", ["Entity"], {}] for i in range(2001)]
                return _FakeResult(["key", "labels", "props"], rows[: params["limit"]])
            return super().ro_query(cypher, params)

    insp = FalkorDBInspection(settings=object(), graph=_ManyNodes())

    sl = insp.slice(pot_id=POT, filter_=ClaimQueryFilter(pot_id=POT, limit=1))

    assert [(e.from_key, e.to_key) for e in sl.edges] == [("k0001", "k0002")]
    assert sl.truncated is True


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
