"""Unit tests for the aggregate-Cypher FalkorDB analytics adapter."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from potpie_context_engine.adapters.outbound.graph.backends.claim_query_analytics import (
    ClaimQueryAnalytics,
)
from potpie_context_engine.adapters.outbound.graph.backends.falkordb_analytics import (
    FalkorDBAnalytics,
)
from potpie_context_engine.core.ports.claim_query import ClaimRow

pytestmark = pytest.mark.unit


class _FakeResult:
    def __init__(self, result_set):
        self.result_set = result_set


class _AggregateGraph:
    """Answers the summary query and its stamp with canned rows."""

    def __init__(
        self,
        stamps=("2026-07-21T11:34:40.384594+00:00", "2025-11-24T00:00:00Z"),
    ):
        self.captured: list[tuple[str, dict]] = []
        self.version = 7
        self.stamps = list(stamps)

    def ro_query(self, cypher, params=None):
        self.captured.append((cypher, params or {}))
        if "PotpieRevision" in cypher:
            return _FakeResult([[[self.version], 2365]])
        if "count(DISTINCT key)" in cypher:
            return _FakeResult([[2365, 26, 3, self.stamps, 2365, 790]])
        raise AssertionError(f"unexpected query: {cypher}")

    def summaries(self) -> int:
        return sum("count(DISTINCT key)" in cypher for cypher, _ in self.captured)


class _BrokenGraph:
    def ro_query(self, cypher, params=None):
        raise RuntimeError("graph unavailable")


class _ScanClaimQuery:
    """Minimal ClaimQueryPort standing in for the fallback path."""

    def __init__(self, rows):
        self.rows = rows

    def find_claims(self, filter_):
        return list(self.rows)


def _row(valid_at=None, invalid_at=None):
    return ClaimRow(
        pot_id="p1",
        predicate="X",
        subject_key="a",
        object_key="b",
        valid_at=valid_at,
        invalid_at=invalid_at,
    )


def _fallback(rows=()):
    return ClaimQueryAnalytics(_ScanClaimQuery(rows))


def test_counts_uses_aggregate_queries() -> None:
    graph = _AggregateGraph()
    analytics = FalkorDBAnalytics(
        graph_provider=lambda _pot: graph, fallback=_fallback()
    )

    counts = analytics.counts("p1")

    assert counts == {
        "claims": 2365,
        "entities": 790,
        "predicates": 26,
        "invalidated": 3,
    }
    assert all(params == {"gid": "p1"} for _, params in graph.captured)


def test_freshness_normalizes_stamp_formats() -> None:
    graph = _AggregateGraph()
    analytics = FalkorDBAnalytics(
        graph_provider=lambda _pot: graph, fallback=_fallback()
    )

    freshness = analytics.freshness("p1")

    assert freshness["oldest"] == "2025-11-24T00:00:00+00:00"
    assert freshness["newest"] == "2026-07-21T11:34:40.384594+00:00"
    assert freshness["stamped_claims"] == 2365


def test_freshness_orders_mixed_offsets_by_time_not_text() -> None:
    # 03:00 at +05:30 is 21:30 UTC the day before, so it is the oldest stamp
    # even though it sorts last as text.
    graph = _AggregateGraph(
        stamps=(
            "2025-12-31T22:00:00Z",
            "2026-01-01T03:00:00+05:30",
            "2025-12-31T23:00:00",
        )
    )
    analytics = FalkorDBAnalytics(
        graph_provider=lambda _pot: graph, fallback=_fallback()
    )

    freshness = analytics.freshness("p1")

    assert freshness["oldest"] == "2026-01-01T03:00:00+05:30"
    assert freshness["newest"] == "2025-12-31T23:00:00+00:00"


def test_summary_is_reused_until_the_pot_revision_changes() -> None:
    graph = _AggregateGraph()
    analytics = FalkorDBAnalytics(
        graph_provider=lambda _pot: graph, fallback=_fallback()
    )

    analytics.counts("p1")
    analytics.freshness("p1")
    analytics.quality("p1")
    assert graph.summaries() == 1

    graph.version += 1  # a write to the pot
    analytics.counts("p1")
    assert graph.summaries() == 2

    analytics.counts("p2")  # another pot never reuses this one's numbers
    assert graph.summaries() == 3


def test_an_empty_pot_counts_zero() -> None:
    class _EmptyGraph:
        def ro_query(self, cypher, params=None):
            return _FakeResult([])

    analytics = FalkorDBAnalytics(
        graph_provider=lambda _pot: _EmptyGraph(), fallback=_fallback()
    )

    assert analytics.counts("p1") == {
        "claims": 0,
        "entities": 0,
        "predicates": 0,
        "invalidated": 0,
    }
    assert analytics.freshness("p1")["oldest"] is None


def test_quality_derives_from_counts() -> None:
    graph = _AggregateGraph()
    analytics = FalkorDBAnalytics(
        graph_provider=lambda _pot: graph, fallback=_fallback()
    )

    assert analytics.quality("p1") == {
        "status": "ok",
        "claim_count": 2365,
    }


def test_falls_back_to_scan_analytics_when_aggregates_fail() -> None:
    rows = [
        _row(valid_at=datetime(2026, 1, 1, tzinfo=timezone.utc)),
        _row(invalid_at=datetime(2026, 2, 1, tzinfo=timezone.utc)),
    ]
    analytics = FalkorDBAnalytics(
        graph_provider=lambda _pot: _BrokenGraph(), fallback=_fallback(rows)
    )

    counts = analytics.counts("p1")
    freshness = analytics.freshness("p1")

    assert counts["claims"] == 2
    assert counts["invalidated"] == 1
    assert freshness["stamped_claims"] == 1


def test_scan_freshness_survives_mixed_naive_and_aware_stamps() -> None:
    # Regression: naive + aware datetimes in one pot crashed min()/max().
    rows = [
        _row(valid_at=datetime(2025, 11, 24)),
        _row(valid_at=datetime(2026, 7, 21, 11, 34, tzinfo=timezone.utc)),
    ]

    freshness = _fallback(rows).freshness("p1")

    assert freshness["oldest"] == "2025-11-24T00:00:00+00:00"
    assert freshness["newest"] == "2026-07-21T11:34:00+00:00"
    assert freshness["stamped_claims"] == 2


def test_empty_scan_analytics_reports_empty_quality() -> None:
    analytics = _fallback()

    assert analytics.counts("p1")["claims"] == 0
    assert analytics.quality("p1")["status"] == "empty"
