"""Graph CLI quality behavior."""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from potpie.cli.commands import _common, graph
from tests.graph_cli_support import _assert_graph_envelope, _Graph, _Host
from tests.graph_cli_support import graph_cli_state as graph_cli_state
from tests.graph_cli_workbench_doubles import QualityRecorder, _quality_result

pytestmark = pytest.mark.unit


def test_graph_quality_summary_returns_envelope() -> None:
    _common.set_json(True)
    workbench = QualityRecorder(quality_result=_quality_result(report="summary"))
    _common.set_runtime(_Host(_Graph(), graph_workbench=workbench))

    result = CliRunner().invoke(graph.graph_app, ["quality", "summary"])

    assert result.exit_code == 0, result.output
    emitted = json.loads(result.output)
    body = _assert_graph_envelope(emitted, "graph.quality.summary")
    assert emitted["subgraph_versions"] == {"_global": 3}
    assert body["report"] == "summary"
    assert body["metrics"]["counts"]["claims"] == 3
    assert workbench.quality_calls == [
        {
            "pot_id": "p",
            "report": "summary",
            "subgraph": None,
            "limit": 50,
            "confidence_threshold": 0.5,
        }
    ]


def test_graph_quality_low_confidence_passes_filters() -> None:
    _common.set_json(True)
    workbench = QualityRecorder(
        quality_result=_quality_result(report="low-confidence", status="watch")
    )
    _common.set_runtime(_Host(_Graph(), graph_workbench=workbench))

    result = CliRunner().invoke(
        graph.graph_app,
        [
            "quality",
            "low-confidence",
            "--subgraph",
            "infra_topology",
            "--limit",
            "10",
            "--threshold",
            "0.75",
        ],
    )

    assert result.exit_code == 0, result.output
    emitted = json.loads(result.output)
    body = _assert_graph_envelope(emitted, "graph.quality.low-confidence")
    assert body["finding_count"] == 1
    assert body["findings"][0]["kind"] == "low-confidence"
    assert workbench.quality_calls == [
        {
            "pot_id": "p",
            "report": "low-confidence",
            "subgraph": "infra_topology",
            "limit": 10,
            "confidence_threshold": 0.75,
        }
    ]


class _StatsRecorder:
    def __init__(self) -> None:
        self.stats_calls: list[dict] = []

    def stats(self, **kwargs):
        from potpie_context_engine.core.graph_stats import GraphStatsResult

        self.stats_calls.append(kwargs)
        return GraphStatsResult(
            ok=True, pot_id=kwargs["pot_id"], report=kwargs["report"], status="ok"
        )


def test_graph_stats_keeps_source_refs_whole_and_refuses_an_empty_ids_file(
    tmp_path,
) -> None:
    _common.set_json(True)
    workbench = _StatsRecorder()
    _common.set_runtime(_Host(_Graph(), graph_workbench=workbench))

    result = CliRunner().invoke(
        graph.graph_app,
        ["stats", "connectivity", "--source-ref", "artifact:a,b", "--source-ref", "x"],
    )

    assert result.exit_code == 0, result.output
    assert workbench.stats_calls[0]["source_refs"] == ("artifact:a,b", "x")

    ids = tmp_path / "ids.txt"
    ids.write_text("# nothing landed\n\n", encoding="utf-8")
    result = CliRunner().invoke(
        graph.graph_app, ["stats", "connectivity", "--ids-file", str(ids)]
    )

    # An empty selector would mean the whole pot, which nobody asked for.
    assert result.exit_code != 0
    assert "lists no entity keys" in result.output
    assert len(workbench.stats_calls) == 1


def test_graph_stats_budget_trims_lists_and_keeps_totals() -> None:
    payload = {
        "ok": True,
        "report": "connectivity",
        "cohort": {"size": 600, "missing_entity_keys": ["m:" + "k" * 300] * 50},
        "metrics": {
            "coverage": {
                "covered": 0,
                "total": 600,
                "uncovered_count": 600,
                "uncovered_offset": 0,
                "next_uncovered_offset": 200,
                "uncovered": [
                    {"entity_key": f"e:{i}:" + "u" * 300, "gap": "no_live_edges"}
                    for i in range(200)
                ],
            }
        },
    }

    bounded = graph._bound_stats_payload(payload)

    assert len(json.dumps(bounded)) <= graph._GRAPH_BODY_BUDGET_BYTES
    coverage = bounded["metrics"]["coverage"]
    assert (coverage["total"], coverage["uncovered_count"]) == (600, 600)
    kept = len(coverage["uncovered"])
    assert 0 < kept < 200
    assert coverage["next_uncovered_offset"] == kept
    assert f"--uncovered-offset {kept}" in bounded["recommended_next_action"]
    assert bounded["omitted_counts"]["metrics.coverage.uncovered"] == 200 - kept


def test_graph_stats_budget_steps_past_an_entry_too_large_to_show() -> None:
    oversized = "e:" + "x" * (graph._GRAPH_BODY_BUDGET_BYTES + 100)
    payload = {
        "ok": True,
        "report": "connectivity",
        "cohort": {"size": 3},
        "metrics": {
            "coverage": {
                "covered": 0,
                "total": 3,
                "uncovered_count": 3,
                "uncovered_offset": 1,
                "next_uncovered_offset": 2,
                "uncovered": [{"entity_key": oversized, "gap": "no_live_edges"}],
            }
        },
    }

    bounded = graph._bound_stats_payload(payload)

    coverage = bounded["metrics"]["coverage"]
    assert coverage["uncovered"] == []
    assert coverage["oversized_uncovered_offsets"] == [1]
    # The hint must advance; offset 1 again would return this empty page.
    assert coverage["next_uncovered_offset"] == 2
    assert "--uncovered-offset 2" in bounded["recommended_next_action"]
