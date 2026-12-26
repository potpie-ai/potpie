"""Aggregate-Cypher analytics for the FalkorDB claim store.

:class:`ClaimQueryAnalytics` derives ``counts``/``freshness``/``quality`` by
pulling every claim row through the claim-query port — a full scan per call,
and ``graph read``/``graph status`` make several such calls per request. On
FalkorDB the same numbers come from one aggregate query over the pot's claims.
Its result is kept per pot and reused while the pot's revision and the graph's
claim count are unchanged, so a read pays one small lookup instead of a scan of
the pot. The adapter only falls back to the scan-based implementation when the
aggregate query fails (e.g. injected test graphs that stub ``query``).
``repair`` always delegates.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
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
from potpie_context_engine.adapters.outbound.graph.falkordb_claim_cypher import (
    one_pot_per_graph,
)
from potpie_context_engine.adapters.outbound.graph.falkordb_pots import read_query


logger = logging.getLogger(__name__)

_LIVE = (
    "coalesce(r.retired,false)=false AND coalesce(a.retired,false)=false "
    "AND coalesce(b.retired,false)=false"
)

# ``valid_at`` is stored as an ISO-8601 string that keeps the caller's offset
# (``Z``, ``+05:30``, or none), so ``min``/``max`` on the strings would order
# them as text, not as times. The query returns the distinct stamps and the
# summary compares them as datetimes. An empty pot unwinds no key and returns
# no row.
_SUMMARY_TAIL = """
WITH count(r) AS claims,
     count(DISTINCT r.name) AS predicates,
     count(CASE WHEN r.invalid_at IS NOT NULL THEN 1 END) AS invalidated,
     collect(DISTINCT r.valid_at) AS stamps,
     count(r.valid_at) AS stamped,
     collect(DISTINCT r.subject_key) + collect(DISTINCT r.object_key) AS keys
UNWIND keys AS key
RETURN claims, predicates, invalidated, stamps, stamped,
       count(DISTINCT key) AS entities
"""

_SUMMARY_CYPHER = (
    # Anonymous endpoints keep FalkorDB on one scan of the pot's claims.
    "MATCH ()-[r:RELATES_TO]->() WHERE r.group_id = $gid "
    "WITH r, startNode(r) AS a, endNode(r) AS b "
    "WHERE 'Entity' IN labels(a) AND 'Entity' IN labels(b) "
    f"AND a.group_id = $gid AND b.group_id = $gid AND {_LIVE}" + _SUMMARY_TAIL
)
_POT_SUMMARY_CYPHER = (
    f"MATCH (a:Entity)-[r:RELATES_TO]->(b:Entity) WHERE {_LIVE}" + _SUMMARY_TAIL
)

# What a cached summary is checked against. Every atomic write advances the
# pot's revision; the claim count also catches a writer that does not. In a
# pot's own graph FalkorDB answers the count without visiting a claim.
_STAMP_CYPHER = (
    "OPTIONAL MATCH (v:PotpieRevision {pot_id: $gid}) "
    "WITH collect(v.version) AS versions "
    "MATCH ()-[r:RELATES_TO]->() WHERE r.group_id = $gid "
    "RETURN versions, count(r)"
)
_POT_STAMP_REVISION_CYPHER = (
    "MATCH (v:PotpieRevision {pot_id: $gid}) RETURN collect(v.version)"
)
_POT_STAMP_COUNT_CYPHER = "MATCH ()-[r:RELATES_TO]->() RETURN count(r)"

#: A summary is recomputed after this long even when its stamp still matches,
#: which bounds how long a change that moves neither stamp can go unseen.
_SUMMARY_MAX_AGE_S = 60.0
_SUMMARY_CACHE_POTS = 2048


@dataclass(frozen=True, slots=True)
class _Summary:
    claims: int = 0
    predicates: int = 0
    invalidated: int = 0
    oldest: datetime | None = None
    newest: datetime | None = None
    stamped: int = 0
    entities: int = 0


class PotSummaryCache:
    """One pot summary per pot, valid while its stamp matches and it is fresh."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, tuple[Any, float, _Summary]] = OrderedDict()

    def get(self, pot_id: str, stamp: Any) -> _Summary | None:
        with self._lock:
            entry = self._entries.get(pot_id)
            if entry is None:
                return None
            if entry[0] != stamp or entry[1] <= time.monotonic():
                del self._entries[pot_id]
                return None
            self._entries.move_to_end(pot_id)
            return entry[2]

    def put(self, pot_id: str, stamp: Any, summary: _Summary) -> None:
        with self._lock:
            self._entries[pot_id] = (
                stamp,
                time.monotonic() + _SUMMARY_MAX_AGE_S,
                summary,
            )
            self._entries.move_to_end(pot_id)
            while len(self._entries) > _SUMMARY_CACHE_POTS:
                self._entries.popitem(last=False)


def _aware(value: Any) -> datetime | None:
    dt = parse_dt(value)
    if dt is None:
        return None
    # Naive stamps come from older writers and are UTC.
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


@dataclass(slots=True)
class FalkorDBAnalytics:
    """``GraphAnalyticsPort`` computed with aggregate Cypher instead of row scans."""

    graph_provider: Callable[[str], Any]
    fallback: ClaimQueryAnalytics
    cache: PotSummaryCache = field(default_factory=PotSummaryCache)

    def _rows(self, graph: Any, cypher: str, params: dict[str, Any]) -> list[Any]:
        result = read_query(graph, cypher, params)
        return list(getattr(result, "result_set", None) or [])

    def _stamp(self, graph: Any, pot_id: str, per_pot: bool) -> Any:
        params = {"gid": pot_id}
        if not per_pot:
            return repr(self._rows(graph, _STAMP_CYPHER, params))
        return repr(
            (
                self._rows(graph, _POT_STAMP_REVISION_CYPHER, params),
                self._rows(graph, _POT_STAMP_COUNT_CYPHER, {}),
            )
        )

    def _summary(self, pot_id: str) -> _Summary:
        per_pot = one_pot_per_graph(None, self.graph_provider)
        graph = self.graph_provider(pot_id)
        try:
            stamp = self._stamp(graph, pot_id, per_pot)
        except Exception:  # noqa: BLE001 - a summary without a stamp is not kept
            logger.debug("pot summary stamp failed; not caching", exc_info=True)
            stamp = None
        if stamp is not None:
            cached = self.cache.get(pot_id, stamp)
            if cached is not None:
                return cached
        rows = self._rows(
            graph, _POT_SUMMARY_CYPHER if per_pot else _SUMMARY_CYPHER, {"gid": pot_id}
        )
        summary = _Summary()
        if rows:
            claims, predicates, invalidated, raw_stamps, stamped, entities = rows[0]
            stamps = [dt for dt in map(_aware, raw_stamps or ()) if dt is not None]
            summary = _Summary(
                claims=int(claims or 0),
                predicates=int(predicates or 0),
                invalidated=int(invalidated or 0),
                oldest=min(stamps) if stamps else None,
                newest=max(stamps) if stamps else None,
                stamped=int(stamped or 0),
                entities=int(entities or 0),
            )
        if stamp is not None:
            # Stamped before the scan: a write in between leaves an older
            # stamp on a newer summary, which the next read replaces.
            self.cache.put(pot_id, stamp, summary)
        return summary

    def counts(self, pot_id: str) -> Mapping[str, int]:
        try:
            summary = self._summary(pot_id)
        except Exception:
            logger.debug("aggregate counts failed; falling back to scan", exc_info=True)
            return self.fallback.counts(pot_id)
        return {
            "claims": summary.claims,
            "entities": summary.entities,
            "predicates": summary.predicates,
            "invalidated": summary.invalidated,
        }

    def freshness(self, pot_id: str) -> Mapping[str, Any]:
        try:
            summary = self._summary(pot_id)
        except Exception:
            logger.debug(
                "aggregate freshness failed; falling back to scan", exc_info=True
            )
            return self.fallback.freshness(pot_id)
        return {
            "oldest": summary.oldest.isoformat() if summary.oldest else None,
            "newest": summary.newest.isoformat() if summary.newest else None,
            "stamped_claims": summary.stamped,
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

        return pot_integrity_issues(self.graph_provider(pot_id), pot_id)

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


__all__ = ["FalkorDBAnalytics", "PotSummaryCache"]
