"""The ``code`` family: scanning a checkout, ranking hits, merging with memory."""

from __future__ import annotations

import subprocess

import pytest

from potpie_context_engine.adapters.outbound.code import WorkspaceScanCodeIndex
from potpie_context_engine.application.readers._common import ReadRequest
from potpie_context_engine.application.readers.code import CodeReader
from potpie_context_engine.application.services.read_orchestrator import merge_items
from potpie_context_engine.core.agent_envelope import EvidenceItem
from potpie_context_engine.core.ports.code_index import NullCodeIndex
from potpie_context_engine.domain.ranking import RankingService


@pytest.fixture
def checkout(tmp_path):
    (tmp_path / "billing").mkdir()
    (tmp_path / "billing" / "retry.py").write_text(
        "def retry_budget_for(refund):\n"
        "    # retry_budget caps attempts\n"
        "    budget = retry_budget_default()\n"
        "    return budget  # retry_budget\n"
        "\n"
        "def retry_budget():\n"
        "    return 3\n",
        encoding="utf-8",
    )
    (tmp_path / "notes.py").write_text("x = 'retry_budget mentioned once'\n")
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    return tmp_path


def test_an_exact_definition_ranks_first_and_lines_collapse_into_their_function(
    checkout,
) -> None:
    reader = CodeReader(index=WorkspaceScanCodeIndex(), ranker=RankingService())
    response = reader.read(
        ReadRequest(
            pot_id="p", query="retry_budget", max_items=5, code_roots=(str(checkout),)
        )
    )
    payloads = [item.candidate.payload for item in response.items]

    assert payloads[0]["symbol"] == "retry_budget"
    assert payloads[0]["retrieval"]["exact_symbol"] is True
    # Three matching lines inside retry_budget_for are one result, not three.
    wrapper = [p for p in payloads if p["symbol"] == "retry_budget_for"]
    assert len(wrapper) == 1 and wrapper[0]["line_matches"] >= 3
    assert response.items[0].candidate.candidate_key == (
        f"code:{checkout.name}:billing/retry.py#retry_budget"
    )


def test_no_roots_or_no_index_is_labeled_not_silent(checkout) -> None:
    req = ReadRequest(pot_id="p", query="retry_budget")
    scan = CodeReader(index=WorkspaceScanCodeIndex(), ranker=RankingService())
    missing = CodeReader(index=NullCodeIndex("off here"), ranker=RankingService())

    for reader, detail in ((scan, "no local checkout"), (missing, "off here")):
        response = reader.read(req)
        assert response.items == ()
        assert response.meta["match_mode"] == "disabled"
        assert detail in response.meta["detail"]


def _items(*families: str) -> tuple[EvidenceItem, ...]:
    return tuple(
        EvidenceItem(
            include=family,
            candidate_key=f"{family}{i}",
            score=1.0 - i / 100,
            payload={},
            coverage_status="complete",
        )
        for i, family in enumerate(families)
    )


def test_a_capped_family_yields_slots_only_while_others_can_fill_them() -> None:
    items = _items("code", "code", "code", "code", "decisions", "decisions")

    merged = merge_items(items, max_items=4, max_share={"code": 0.5})

    assert [i.candidate_key for i in merged[:4]] == [
        "code0",
        "code1",
        "decisions4",
        "decisions5",
    ]
    # Held-back items stay after the page, so continuation counts still see them.
    assert {i.candidate_key for i in merged[4:]} == {"code2", "code3"}
    # Alone, code is not capped.
    code_only = _items("code", "code", "code")
    assert merge_items(code_only, max_items=3, max_share={"code": 0.34}) == code_only


def test_score_fusion_without_caps_changes_nothing_and_rrf_interleaves() -> None:
    items = _items("code", "code", "decisions", "decisions")

    assert merge_items(items, max_items=4) == items
    rrf = merge_items(items, max_items=4, fusion="weighted_rrf")
    assert [i.include for i in rrf] == ["code", "decisions", "code", "decisions"]
    with pytest.raises(ValueError, match="unknown fusion"):
        merge_items(items, max_items=4, fusion="magic")
