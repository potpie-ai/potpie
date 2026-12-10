"""Aggregate-Cypher analytics for the FalkorDB claim store.

:class:`ClaimQueryAnalytics` derives ``counts``/``freshness``/``quality`` by
pulling every claim row through the claim-query port — a full scan per call,
and ``graph read``/``graph status`` make several such calls per request. On
FalkorDB the same numbers are one aggregate query each, so this adapter keeps
those calls O(1)-ish in claim count and only falls back to the scan-based
implementation when the aggregate query fails (e.g. injected test graphs that
stub ``query``). ``repair`` always delegates.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any

from potpie_context_engine.core.ports.graph.analytics import (
    RepairFinding,
    RepairReport,
)

from potpie_context_engine.adapters.outbound.graph.backends.claim_query_analytics import (
    ClaimQueryAnalytics,
)
from potpie_context_engine.adapters.outbound.graph.canonical_claim_query import parse_dt


logger = logging.getLogger(__name__)

_COUNTS_CYPHER = """
MATCH (a:Entity {group_id: $gid})-[r:RELATES_TO]->(b:Entity {group_id: $gid})
WHERE coalesce(r.retired,false)=false AND coalesce(a.retired,false)=false AND coalesce(b.retired,false)=false
RETURN count(r) AS claims,
       count(DISTINCT r.name) AS predicates,
       count(CASE WHEN r.invalid_at IS NOT NULL THEN 1 END) AS invalidated
"""

_ENTITY_COUNT_CYPHER = """
MATCH (a:Entity {group_id: $gid})-[r:RELATES_TO]->(b:Entity {group_id: $gid})
WHERE coalesce(r.retired,false)=false AND coalesce(a.retired,false)=false AND coalesce(b.retired,false)=false
WITH collect(DISTINCT r.subject_key) AS subjects, collect(DISTINCT r.object_key) AS objects
RETURN size(subjects) + size([key IN objects WHERE NOT key IN subjects]) AS entities
"""

# ``valid_at`` is stored as an ISO-8601 string that keeps the caller's offset
# (``Z``, ``+05:30``, or none), so ``min``/``max`` on the strings would order
# them lexicographically, not chronologically. Return the distinct stamps and
# compare them as datetimes instead.
_FRESHNESS_CYPHER = """
MATCH (a:Entity {group_id: $gid})-[r:RELATES_TO]->(b:Entity {group_id: $gid})
WHERE r.valid_at IS NOT NULL AND coalesce(r.retired,false)=false AND coalesce(a.retired,false)=false AND coalesce(b.retired,false)=false
RETURN collect(DISTINCT r.valid_at) AS stamps, count(r) AS stamped
"""


def _aware(value: Any) -> datetime | None:
    dt = parse_dt(value)
    if dt is None:
        return None
    # Naive stamps come from older writers and are UTC.
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


@dataclass(slots=True)
class FalkorDBAnalytics:
    """``GraphAnalyticsPort`` computed with aggregate Cypher instead of row scans."""

    graph_provider: Callable[[], Any]
    fallback: ClaimQueryAnalytics

    def _rows(self, cypher: str, pot_id: str) -> list[Any]:
        result = self.graph_provider().query(cypher, params={"gid": pot_id})
        return list(getattr(result, "result_set", []) or [])

    def counts(self, pot_id: str) -> Mapping[str, int]:
        try:
            claims, predicates, invalidated = self._rows(_COUNTS_CYPHER, pot_id)[0]
            (entities,) = self._rows(_ENTITY_COUNT_CYPHER, pot_id)[0]
        except Exception:
            logger.debug("aggregate counts failed; falling back to scan", exc_info=True)
            return self.fallback.counts(pot_id)
        return {
            "claims": int(claims or 0),
            "entities": int(entities or 0),
            "predicates": int(predicates or 0),
            "invalidated": int(invalidated or 0),
        }

    def freshness(self, pot_id: str) -> Mapping[str, Any]:
        try:
            raw_stamps, stamped = self._rows(_FRESHNESS_CYPHER, pot_id)[0]
        except Exception:
            logger.debug(
                "aggregate freshness failed; falling back to scan", exc_info=True
            )
            return self.fallback.freshness(pot_id)
        stamps = [dt for dt in map(_aware, raw_stamps or ()) if dt is not None]
        return {
            "oldest": min(stamps).isoformat() if stamps else None,
            "newest": max(stamps).isoformat() if stamps else None,
            "stamped_claims": int(stamped or 0),
        }

    def quality(self, pot_id: str) -> Mapping[str, Any]:
        claim_count = int(self.counts(pot_id).get("claims", 0))
        return {
            "status": "ok" if claim_count else "empty",
            "claim_count": claim_count,
        }

    def integrity(self, pot_id: str) -> tuple[str, ...]:
        """Whole-pot integrity issues; writes check only what they touch."""
        from potpie_context_engine.adapters.outbound.graph.falkordb_inventory import (
            pot_integrity_issues,
        )

        return pot_integrity_issues(self.graph_provider(), pot_id)

    def repair(self, pot_id: str, *, targets: Sequence[str] = ()) -> RepairReport:
        report = self.fallback.repair(pot_id, targets=targets)
        issues = self.integrity(pot_id)
        if not issues:
            return report
        # Snapshot export refuses a pot whose receipts or revision fail, and
        # reads only Entity-labeled nodes, so it cannot back up either case.
        raw_copy = (
            "Stop the daemon with `potpie daemon stop` and copy the FalkorDB data "
            "(for FalkorDB Lite, the context_graph directory in the Potpie home); "
            "`potpie graph export` "
        )
        if any(issue.startswith("receipts:") for issue in issues):
            backup = raw_copy + (
                "refuses this pot until its receipts and revision are fixed."
            )
        elif any("missing their Entity label" in issue for issue in issues):
            backup = raw_copy + (
                "leaves out entities without the Entity label and their claims."
            )
        else:
            backup = "Export the pot with `potpie graph export`."
        finding = RepairFinding(
            target="pot_integrity",
            count=len(issues),
            samples=issues[:5],
            detail=f"{len(issues)} pot integrity issue(s): " + "; ".join(issues),
            recommended_next_action=(
                f"{backup} Then repair these records by hand; writes no longer "
                "check them."
            ),
        )
        return replace(
            report,
            findings=(*report.findings, finding),
            detail="; ".join(part for part in (report.detail, finding.detail) if part),
        )


__all__ = ["FalkorDBAnalytics"]
