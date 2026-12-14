from __future__ import annotations

from datetime import datetime, timezone

import pytest

from potpie_context_engine.adapters.outbound.graph.backends.in_memory_backend import (
    InMemoryGraphBackend,
)
from potpie_context_engine.core.errors import CapabilityNotImplemented
from potpie_context_engine.core.ports.claim_query import ClaimRow
from potpie_context_engine.core.workbench_service import GraphWorkbenchService

pytestmark = pytest.mark.unit

POT = "p"


def _service() -> tuple[GraphWorkbenchService, InMemoryGraphBackend]:
    backend = InMemoryGraphBackend()
    return GraphWorkbenchService(backend=backend, plan_store=None), backend


def _add(
    backend: InMemoryGraphBackend,
    predicate: str,
    subject: str,
    object_: str,
    *,
    invalid_at: datetime | None = None,
    temporal_diagnostics: dict[str, str] | None = None,
) -> None:
    key = f"{subject}-{object_}"
    backend.store.add(
        ClaimRow(
            pot_id=POT,
            predicate=predicate,
            subject_key=subject,
            object_key=object_,
            claim_key=key,
            record_id=key,
            source_system="github",
            source_ref=f"ref:{key}",
            invalid_at=invalid_at,
            temporal_diagnostics=temporal_diagnostics or {},
        )
    )


def test_stats_connectivity_separates_components_coverage_and_gaps() -> None:
    workbench, backend = _service()
    _add(backend, "USES", "a", "b")
    _add(backend, "DEPENDS_ON", "b", "c")
    _add(backend, "SECTION_OF", "d", "e")
    _add(backend, "RELATED_TO", "f", "f")
    _add(backend, "USES", "g", "outside")
    _add(
        backend, "USES", "i", "j", invalid_at=datetime(2026, 1, 1, tzinfo=timezone.utc)
    )
    backend.store.set_entity_label(pot_id=POT, entity_key="h", labels=("Service",))

    result = workbench.stats(pot_id=POT, entity_keys=(*"abcdefghij", "never-landed"))

    metrics = result.metrics
    assert result.cohort["size"] == 10
    assert result.cohort["missing_entity_keys"] == ["never-landed"]
    assert result.scan == {
        "scanned": 6,
        "total": 6,
        "complete": True,
        "entities_listed": True,
    }
    # One chain a-b-c; SECTION_OF is excluded by default, so d and e stay apart.
    assert metrics["components"]["count"] == 8
    assert metrics["components"]["singleton_count"] == 7
    assert metrics["components"]["size_histogram"] == {"1": 7, "3-4": 1}
    coverage = metrics["coverage"]
    assert (coverage["covered"], coverage["total"], coverage["percentage"]) == (
        3,
        10,
        30.0,
    )
    assert {item["entity_key"]: item["gap"] for item in coverage["uncovered"]} == {
        "d": "excluded_predicates_only",
        "e": "excluded_predicates_only",
        "f": "self_links_only",
        "g": "outside_cohort_only",
        "h": "no_live_edges",
        "i": "no_live_edges",
        "j": "no_live_edges",
    }
    assert metrics["attachment"]["attached"] == 1
    assert [
        (row["predicate"], row["peer_pairs"]) for row in metrics["predicate_breakdown"]
    ] == [("DEPENDS_ON", 1), ("USES", 1)]
    assert "strong_components" not in metrics


def test_stats_strong_components_follow_edge_direction() -> None:
    workbench, backend = _service()
    _add(backend, "DEPENDS_ON", "a", "b")
    _add(backend, "DEPENDS_ON", "b", "c")
    _add(backend, "DEPENDS_ON", "c", "a")
    _add(backend, "DEPENDS_ON", "c", "d")

    result = workbench.stats(pot_id=POT, strongly_connected=True)

    assert result.metrics["components"]["count"] == 1
    strong = result.metrics["strong_components"]
    assert (strong["count"], strong["singleton_count"]) == (2, 1)
    assert strong["largest"][0]["sample_entity_keys"] == ["a", "b", "c"]


def test_stats_refuses_a_revision_other_than_head() -> None:
    workbench, backend = _service()
    _add(backend, "USES", "a", "b")
    head = workbench.stats(pot_id=POT).revision

    assert workbench.stats(pot_id=POT, revision=head).revision == head
    with pytest.raises(CapabilityNotImplemented, match="head revision"):
        workbench.stats(pot_id=POT, revision=head + 1)


def test_stats_never_count_a_claim_whose_validity_is_unreadable() -> None:
    workbench, backend = _service()
    _add(backend, "USES", "a", "b")
    # A malformed stored invalid_at hydrates as None; the claim may be closed.
    _add(backend, "USES", "c", "d", temporal_diagnostics={"invalid_at": "malformed"})

    coverage = workbench.stats(pot_id=POT).metrics["coverage"]

    assert (coverage["covered"], coverage["total"]) == (2, 4)


def test_orphans_are_not_claimed_from_a_partial_scan(monkeypatch) -> None:
    from potpie_context_engine.core import graph_stats, workbench_service

    workbench, backend = _service()
    _add(backend, "USES", "a", "b")
    _add(backend, "USES", "c", "d")
    monkeypatch.setattr(
        workbench_service,
        "scan_claims",
        lambda backend, *, pot_id: graph_stats.scan_claims(
            backend, pot_id=pot_id, max_claims=1
        ),
    )

    result = workbench.quality(pot_id=POT, report="orphan-entities")

    assert result.findings == ()
    assert result.metrics["orphan_count"] is None
    assert result.status == "partial"


def test_stats_shape_counts_only_the_selected_entities() -> None:
    workbench, backend = _service()
    _add(backend, "USES", "a", "b")
    backend.store.set_entity_label(pot_id=POT, entity_key="a", labels=("Service",))
    backend.store.set_entity_label(pot_id=POT, entity_key="b", labels=("Person",))

    metrics = workbench.stats(pot_id=POT, report="shape", entity_keys=("a",)).metrics

    # The claim still counts, with both ends labelled, but b is not selected.
    assert metrics["entities"]["total"] == 1
    assert metrics["entities"]["by_label"] == {"Service": 1}
    assert metrics["entities"]["without_claims"] == 0
    assert metrics["claims"]["total"] == 1
    assert [(m["subject_label"], m["object_label"]) for m in metrics["matrix"]] == [
        ("Service", "Person")
    ]
