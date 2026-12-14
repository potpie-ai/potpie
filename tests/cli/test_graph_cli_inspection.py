"""Graph CLI inspection behavior."""

from __future__ import annotations

import json

import pytest
from potpie_context_engine.core.ports.graph.inspection import (
    GraphEdge,
    GraphNode,
    GraphSlice,
)
from typer.testing import CliRunner

from potpie.cli.commands import _common, graph
from tests.graph_cli_support import (
    _assert_graph_envelope,
    _Backend,
    _Graph,
    _Host,
    _Inspection,
)
from tests.graph_cli_support import graph_cli_state as graph_cli_state

pytestmark = pytest.mark.unit


def test_graph_neighborhood_returns_inspection_slice() -> None:
    _common.set_json(True)
    _common.set_runtime(_Host(_Graph(), backend=_Backend()))

    result = CliRunner().invoke(
        graph.graph_app,
        [
            "neighborhood",
            "--entity",
            "service:web",
            "--predicate",
            "DEPENDS_ON",
            "--direction",
            "out",
            "--depth",
            "2",
            "--limit",
            "5",
            "--detail",
            "full",
        ],
    )

    assert result.exit_code == 0
    emitted = json.loads(result.output)
    body = _assert_graph_envelope(emitted, "graph.neighborhood")
    assert body["entity_key"] == "service:web"
    assert body["predicates"] == ["DEPENDS_ON"]
    assert body["detail"] == "full"
    assert body["edges"][0]["from"] == "service:web"


def test_graph_neighborhood_defaults_to_relation_summary() -> None:
    _common.set_json(True)
    _common.set_runtime(_Host(_Graph(), backend=_Backend()))

    result = CliRunner().invoke(
        graph.graph_app,
        ["neighborhood", "--entity", "service:web", "--predicate", "DEPENDS_ON"],
    )

    assert result.exit_code == 0
    emitted = json.loads(result.output)
    body = _assert_graph_envelope(emitted, "graph.neighborhood")
    assert body["detail"] == "summary"
    assert body["relation_count"] == 1
    assert "edges" not in body
    assert body["relations"][0]["from_key"] == "service:web"
    assert body["relations"][0]["to_key"] == "service:api"
    assert body["relations"][0]["source_refs"] == ["repo:manifest"]
    assert body["relations"][0]["truth"] == "source_observation"


def test_full_neighborhood_diagnostic_redacts_credential_metadata(monkeypatch) -> None:
    def neighborhood(self, *, pot_id, entity_key, **kwargs):
        return GraphSlice(
            pot_id=pot_id,
            nodes=(
                GraphNode(
                    key=entity_key,
                    labels=("Repository",),
                    properties={
                        "owner": "acme",
                        "source_ref": "test:repository",
                        "temp_clone_token": "fixture-secret",
                        "sessionCookie": "fixture-cookie",
                    },
                ),
            ),
            edges=(),
        )

    monkeypatch.setattr(_Inspection, "neighborhood", neighborhood)
    _common.set_json(True)
    _common.set_runtime(_Host(_Graph(), backend=_Backend()))
    result = CliRunner().invoke(
        graph.graph_app,
        ["neighborhood", "--entity", "repository:shop", "--detail", "full"],
    )

    assert result.exit_code == 0, result.output
    assert "fixture-secret" not in result.output
    assert "fixture-cookie" not in result.output
    body = _assert_graph_envelope(json.loads(result.output), "graph.neighborhood")
    assert body["nodes"][0]["properties"]["owner"] == "acme"
    assert body["nodes"][0]["properties"]["source_ref"] == "test:repository"


def test_neighborhood_reports_a_missing_anchor_and_names_the_lookup(
    monkeypatch,
) -> None:
    def neighborhood(self, *, pot_id, entity_key, **kwargs):
        return GraphSlice(pot_id=pot_id, nodes=(), edges=())

    monkeypatch.setattr(_Inspection, "neighborhood", neighborhood)
    _common.set_json(True)
    _common.set_runtime(_Host(_Graph(), backend=_Backend()))
    result = CliRunner().invoke(
        graph.graph_app, ["neighborhood", "--entity", "service:missing"]
    )

    assert result.exit_code == 0, result.output
    emitted = json.loads(result.output)
    body = _assert_graph_envelope(emitted, "graph.neighborhood")
    assert body["identity_status"] == "missing"
    assert "potpie graph search-entities" in emitted["recommended_next_action"]


def test_neighborhood_full_text_shows_bounded_extra_detail_and_hidden_counts() -> None:
    payload = {
        "entity_key": "service:web",
        "identity_status": "exact",
        "detail": "full",
        "node_count": 7,
        "truncated": True,
        "relations": [
            {
                "predicate": "DEPENDS_ON",
                "from": "service:web",
                "to": f"service:{i}",
                "source_refs": [],
                "fact": f"dependency {i}",
            }
            for i in range(25)
        ],
        "nodes": [
            {
                "key": f"service:{i}",
                "labels": ["Service"],
                "properties": {"name": f"Node {i}"},
            }
            for i in range(7)
        ],
        "edges": [
            {
                "from": "service:web",
                "to": f"service:{i}",
                "predicate": "DEPENDS_ON",
                "properties": {"confidence": 0.9},
            }
            for i in range(25)
        ],
    }

    text = graph._neighborhood_human(payload)

    assert "5 relations hidden" in text
    assert "Node 0" in text
    assert '"confidence":0.9' in text
    assert "2 node details hidden" in text
    assert "20 edge details hidden" in text
    assert "completeness is unknown" in text


def test_neighborhood_full_text_spells_out_the_anchor_answer_fields() -> None:
    payload = {
        "entity_key": "fix:cookie",
        "identity_status": "exact",
        "detail": "full",
        "node_count": 1,
        "relations": [],
        "nodes": [
            {
                "key": "fix:cookie",
                "labels": ["Fix"],
                "properties": {
                    "root_cause": "Shared cookie name across daemons",
                    "fix_steps": ["Use a per-daemon cookie suffix"],
                    "verification_status": "passed",
                    "source_status": "current",
                },
            }
        ],
        "edges": [],
    }

    text = graph._neighborhood_human(payload)

    assert "root_cause: Shared cookie name across daemons" in text
    assert 'fix_steps: ["Use a per-daemon cookie suffix"]' in text
    assert "verification_status: passed" in text
    assert "source_status: current" in text


def test_neighborhood_byte_budget_preserves_fix_fields_and_exact_route() -> None:
    payload = {
        "entity_key": "fix:cookie",
        "identity_status": "exact",
        "detail": "full",
        "depth": 2,
        "direction": "both",
        "limit": 20,
        "predicates": ["VERIFIED"],
        "truncated": False,
        "node_count": 2,
        "relations": [
            {
                "predicate": "VERIFIED",
                "from_key": "activity:check",
                "to_key": "fix:cookie",
                "fact": "verified " + "x" * 3_000,
                "source_refs": ["test:verification"],
            }
            for _ in range(20)
        ],
        "nodes": [
            {
                "key": "fix:cookie",
                "labels": ["Fix"],
                "properties": {
                    "root_cause": "Shared cookie name across daemons",
                    "fix_steps": ["Use a per-daemon cookie suffix"],
                    "verification_status": "passed",
                    "unrelated": "x" * 8_000,
                },
            },
            {"key": "activity:check", "labels": ["Activity"], "properties": {}},
        ],
        "edges": [
            {
                "predicate": "VERIFIED",
                "from": "activity:check",
                "to": "fix:cookie",
                "properties": {"fact": "x" * 3_000},
            }
            for _ in range(20)
        ],
    }
    payload["relation_count"] = len(payload["relations"])

    bounded = graph._bound_neighborhood_payload(payload, pot_id="p")

    assert len(json.dumps(bounded, ensure_ascii=False).encode()) <= 32_768
    assert bounded["omitted_relation_count"] > 0
    assert bounded["omitted_field_count"] > 0
    assert (
        bounded["nodes"][0]["properties"]["root_cause"]
        == "Shared cookie name across daemons"
    )
    assert bounded["nodes"][0]["properties"]["fix_steps"] == [
        "Use a per-daemon cookie suffix"
    ]
    assert (
        "--predicate VERIFIED --unbounded --pot p" in bounded["recommended_next_action"]
    )


def test_neighborhood_cli_byte_budget_includes_workbench_envelope(monkeypatch) -> None:
    from potpie_context_engine.core.agent_envelope import DEFAULT_OUTPUT_BUDGET_BYTES

    def neighborhood(self, *, pot_id, entity_key, **kwargs):
        return GraphSlice(
            pot_id=pot_id,
            nodes=(
                GraphNode(
                    key=entity_key,
                    labels=("Fix",),
                    properties={
                        "root_cause": "Shared cookie name",
                        "fix_steps": ["Use a per-daemon suffix"],
                        "diagnostic": "x" * 8_000,
                    },
                ),
            ),
            edges=tuple(
                GraphEdge(
                    predicate="VERIFIED",
                    from_key=entity_key,
                    to_key=f"activity:check-{index}",
                    properties={"fact": "x" * 3_000, "source_refs": ["test:fix"]},
                )
                for index in range(30)
            ),
        )

    monkeypatch.setattr(_Inspection, "neighborhood", neighborhood)
    _common.set_json(True)
    _common.set_runtime(_Host(_Graph(), backend=_Backend()))
    result = CliRunner().invoke(
        graph.graph_app,
        ["neighborhood", "--entity", "fix:cookie", "--detail", "full"],
    )

    assert result.exit_code == 0, result.output
    # One output budget: the whole emitted envelope, not only the body.
    assert len(result.output.encode("utf-8")) <= DEFAULT_OUTPUT_BUDGET_BYTES
    body = _assert_graph_envelope(json.loads(result.output), "graph.neighborhood")
    assert body["nodes"][0]["properties"]["root_cause"] == "Shared cookie name"
    assert body["omitted_relation_count"] > 0


def _hub_inspection(monkeypatch, *, fact: str = "") -> None:
    """Back the CLI with the real in-memory walk over a hub and three hits."""
    from potpie_context_engine.adapters.outbound.graph.backends.in_memory_backend import (
        InMemoryClaimQueryStore,
    )
    from potpie_context_engine.adapters.outbound.graph.backends.in_memory_backend import (
        _Inspection as InMemoryInspection,
    )
    from potpie_context_engine.core.ports.claim_query import ClaimRow

    store = InMemoryClaimQueryStore()
    for anchor, degree in (("hub", 180), ("b", 30), ("c", 20), ("d", 10)):
        store.rows.extend(
            ClaimRow(
                pot_id="p",
                predicate="DEPENDS_ON",
                subject_key=f"service:{anchor}",
                object_key=f"service:{anchor}-{index:03d}",
                claim_key=f"claim:{anchor}:{index}",
                fact=fact,
                source_refs=(f"repo:{anchor}",),
            )
            for index in reversed(range(degree))
        )
    real = InMemoryInspection(store)

    def neighborhood(self, *, pot_id, **kwargs):
        return real.neighborhood(pot_id="p", **kwargs)

    monkeypatch.setattr(_Inspection, "neighborhood", neighborhood)
    _common.set_json(True)
    _common.set_runtime(_Host(_Graph(), backend=_Backend()))


def _neighborhood_body(*args: str) -> dict:
    result = CliRunner().invoke(graph.graph_app, ["neighborhood", *args])
    assert result.exit_code == 0, result.output
    return _assert_graph_envelope(json.loads(result.output), "graph.neighborhood")


def test_batched_neighborhood_shares_the_total_and_matches_single_calls(
    monkeypatch,
) -> None:
    _hub_inspection(monkeypatch)
    anchors = ["service:hub", "service:b", "service:c", "service:d"]
    entity_args = [token for key in anchors for token in ("--entity", key)]

    body = _neighborhood_body(
        *entity_args, "--entity", "service:b", "--total-limit", "100",
        "--detail", "full", "--unbounded",
    )  # fmt: skip

    assert [hit["entity_key"] for hit in body["hits"]] == anchors
    assert body["duplicate_entity_count"] == 1
    # The hub is cut to an equal share; the other hits keep every edge.
    assert [hit["relation_count"] for hit in body["hits"]] == [40, 30, 20, 10]
    assert [hit["truncated_by"] for hit in body["hits"]] == [
        "total_limit", None, None, None,
    ]  # fmt: skip
    assert body["relation_count"] == 100
    for hit in body["hits"]:
        single = _neighborhood_body(
            "--entity", hit["entity_key"], "--limit", str(hit["granted"]),
            "--detail", "full", "--unbounded",
        )  # fmt: skip
        for field in ("relations", "nodes", "edges", "truncated", "identity_status"):
            assert hit[field] == single[field], (hit["entity_key"], field)
        assert all(rel["source_refs"] for rel in hit["relations"])


def test_batched_neighborhood_output_budget_trims_the_hub_first(monkeypatch) -> None:
    _hub_inspection(monkeypatch, fact="x" * 400)

    from potpie_context_engine.core.agent_envelope import DEFAULT_OUTPUT_BUDGET_BYTES

    result = CliRunner().invoke(
        graph.graph_app,
        ["neighborhood", "--entity", "service:hub", "--entity", "service:d",
         "--limit", "200"],
    )  # fmt: skip

    assert result.exit_code == 0, result.output
    assert len(result.output.encode("utf-8")) <= DEFAULT_OUTPUT_BUDGET_BYTES
    envelope = json.loads(result.output)
    body = _assert_graph_envelope(envelope, "graph.neighborhood")
    hub, small = body["hits"]
    assert body["truncated"] is True
    assert hub["omitted_relation_count"] > 0
    # The later, smaller hit keeps every relation.
    assert small["relation_count"] == 10
    assert "omitted_relation_count" not in small
    assert "--entity service:d --depth 2" in envelope["recommended_next_action"]
    assert "--unbounded" in envelope["recommended_next_action"]


def _path_slice(self, *, pot_id, from_key, to_key, max_depth=4, predicates=()):
    # The second hop is stored against the walk: api USES orders.
    return GraphSlice(
        pot_id=pot_id,
        nodes=(
            GraphNode(key="datastore:orders", labels=("DataStore",)),
            GraphNode(key=to_key, labels=("Service",)),
            GraphNode(key=from_key, labels=("Service",)),
        ),
        edges=(
            GraphEdge(
                predicate="USES",
                from_key=from_key,
                to_key="datastore:orders",
                properties={"fact": "web reads orders", "source_refs": ["repo:web"]},
            ),
            GraphEdge(
                predicate="USES",
                from_key=to_key,
                to_key="datastore:orders",
                properties={"source_refs": ["repo:api"]},
            ),
        ),
    )


def test_graph_path_returns_ordered_cited_steps(monkeypatch) -> None:
    calls = []

    def path(self, **kwargs):
        calls.append(kwargs)
        return _path_slice(self, **kwargs)

    monkeypatch.setattr(_Inspection, "path", path, raising=False)
    _common.set_runtime(_Host(_Graph(), backend=_Backend()))
    args = ["path", "--from", "service:web", "--to", "service:api"]

    _common.set_json(True)
    result = CliRunner().invoke(
        graph.graph_app, [*args, "--predicate", "uses", "--max-depth", "3"]
    )

    assert result.exit_code == 0, result.output
    body = _assert_graph_envelope(json.loads(result.output), "graph.path")
    assert calls[0]["predicates"] == ("USES",)
    assert calls[0]["max_depth"] == 3
    assert body["status"] == "found"
    assert body["hops"] == 2
    assert body["path"] == ["service:web", "datastore:orders", "service:api"]
    assert [r["source_refs"] for r in body["relations"]] == [["repo:web"], ["repo:api"]]

    _common.set_json(False)
    text = CliRunner().invoke(graph.graph_app, args).output
    assert "service:web -[USES]-> datastore:orders [repo:web]" in text
    assert "datastore:orders <-[USES]- service:api [repo:api]" in text


def test_graph_path_without_a_path_points_at_the_neighborhood(monkeypatch) -> None:
    def path(self, *, pot_id, **kwargs):
        return GraphSlice(pot_id=pot_id)

    monkeypatch.setattr(_Inspection, "path", path, raising=False)
    _common.set_json(True)
    _common.set_runtime(_Host(_Graph(), backend=_Backend()))

    result = CliRunner().invoke(
        graph.graph_app, ["path", "--from", "service:web", "--to", "service:gone"]
    )

    assert result.exit_code == 0, result.output
    emitted = json.loads(result.output)
    body = _assert_graph_envelope(emitted, "graph.path")
    assert body["status"] == "no_path"
    assert body["path"] == []
    assert emitted["recommended_next_action"].startswith(
        "potpie graph neighborhood --entity service:web"
    )


def test_graph_path_stopped_at_the_node_cap_is_incomplete(monkeypatch) -> None:
    def path(self, *, pot_id, **kwargs):
        return GraphSlice(pot_id=pot_id, truncated=True)

    monkeypatch.setattr(_Inspection, "path", path, raising=False)
    _common.set_json(True)
    _common.set_runtime(_Host(_Graph(), backend=_Backend()))

    result = CliRunner().invoke(
        graph.graph_app, ["path", "--from", "service:web", "--to", "service:far"]
    )

    assert result.exit_code == 0, result.output
    body = _assert_graph_envelope(json.loads(result.output), "graph.path")
    assert body["status"] == "incomplete"


def test_graph_path_refuses_depth_beyond_the_backend_cap() -> None:
    _common.set_json(True)
    _common.set_runtime(_Host(_Graph(), backend=_Backend()))

    result = CliRunner().invoke(
        graph.graph_app, ["path", "--from", "a:1", "--to", "a:2", "--max-depth", "5"]
    )

    assert result.exit_code != 0
    assert "--max-depth must be between 1 and 4" in result.output


def test_graph_path_budget_keeps_every_step_and_names_the_rerun() -> None:
    payload = {
        "status": "found",
        "from_key": "service:web",
        "to_key": "service:api",
        "max_depth": 4,
        "predicates": ["USES"],
        "detail": "full",
        "hops": 2,
        "path": ["service:web", "datastore:orders", "service:api"],
        "relations": [
            {"fact": "x" * 30_000, "source_refs": [f"r:{i}" for i in range(40)]}
            for _ in range(2)
        ],
        "nodes": [
            {
                "key": "service:web",
                "labels": [],
                "properties": {"name": "web", "blob": "y" * 30_000},
            }
        ],
        "edges": [],
        "truncated": False,
    }

    bounded = graph._bound_path_payload(payload, pot_id="p")

    assert len(json.dumps(bounded).encode()) <= graph._GRAPH_BODY_BUDGET_BYTES
    assert len(bounded["relations"]) == 2
    assert bounded["nodes"][0]["properties"]["name"] == "web"
    assert bounded["truncated"] is True
    assert bounded["recommended_next_action"].endswith(
        "--predicate USES --unbounded --pot p"
    )


def test_graph_path_budget_shortens_citations_rather_than_steps() -> None:
    # Summary mode has no properties to drop; four hops of long citations
    # still exceed the budget after the field caps.
    payload = {
        "status": "found",
        "from_key": "a:0",
        "to_key": "a:4",
        "max_depth": 4,
        "predicates": [],
        "detail": "summary",
        "hops": 4,
        "path": [f"a:{i}" for i in range(5)],
        "relations": [
            {"fact": "f", "source_refs": [f"r{i}:" + "s" * 1_000 for i in range(12)]}
            for _ in range(4)
        ],
        "truncated": False,
    }

    bounded = graph._bound_path_payload(payload, pot_id="p")

    assert len(json.dumps(bounded)) <= graph._GRAPH_BODY_BUDGET_BYTES
    assert len(bounded["relations"]) == 4
    assert all(rel["source_refs"] for rel in bounded["relations"])


def test_batched_neighborhood_final_shrink_keeps_node_counts_true() -> None:
    def hit(anchor: str, leaves: int) -> dict:
        keys = [f"{anchor}:leaf{i}" for i in range(leaves)]
        return {
            "entity_key": anchor,
            "relation_count": leaves,
            "relations": [
                {"from_key": anchor, "to_key": key, "fact": "f" * 300} for key in keys
            ],
            "edges": [{"from": anchor, "to": key, "properties": {}} for key in keys],
            "nodes": [
                {"key": key, "properties": {"name": "n" * 150}}
                for key in (anchor, *keys)
            ],
            "node_count": leaves + 1,
        }

    batch = {"hits": [hit("hub", 120), hit("small", 2)]}

    graph._shrink_neighborhood_batch(batch, size=graph._emitted_size)

    assert graph._emitted_size(batch) <= graph._GRAPH_BODY_BUDGET_BYTES
    hub = batch["hits"][0]
    assert 0 < hub["relation_count"] < 120
    assert hub["node_count"] == len(hub["nodes"]) == hub["relation_count"] + 1
    assert hub["total_node_count"] == 121
    assert hub["omitted_node_count"] == 121 - hub["node_count"]
