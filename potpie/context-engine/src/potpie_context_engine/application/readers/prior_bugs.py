"""PriorBugsReader (UC4 / P9).

Inputs: symptom signature (free-text or structured) + scope. Logic:
direct native-vector query (via the claim-query port's ``fact_query``)
over ``BugPattern``-related claim edges filtered to live edges and the
agent's scope-or-broader. Rank by ``verification × scope-overlap ×
recency × corroboration`` (the ranker's standard formula, with the
verification signal mapped onto the corroboration factor).

Surfaces both worked fixes (``RESOLVED`` claims) and attempted-failed
fixes (``ATTEMPTED_FIX_FAILED`` claims), the latter labeled so the
agent doesn't repeat them. Hides narrower-scope bugs from broader-
scope queries.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Mapping

from potpie_context_engine.application.readers._common import (
    claim_ended_at,
    EXCLUDE_KNOWLEDGE_SUBGRAPH,
    ReadRequest,
    ReadResponse,
    claim_candidate_key,
    claim_corroboration,
    claim_payload,
    claim_semantic_similarity,
    best_similarity,
    coverage_status_for,
    dedupe_claim_rows,
    keep_relevant_rows,
    rank_candidates,
    row_in_anchor_set,
    service_anchor_keys,
)
from potpie_context_engine.application.readers._details import entity_details
from potpie_context_engine.core.ports.claim_query import (
    ClaimQueryFilter,
    ClaimQueryPort,
    ClaimRow,
)
from potpie_context_engine.domain.ranking import Candidate, RankingService


_BUG_PREDICATES: tuple[str, ...] = (
    "RESOLVED",
    "ATTEMPTED_FIX_FAILED",
    "VERIFIED",
    "REPRODUCES",
)


@dataclass(slots=True)
class PriorBugsReader:
    claim_query: ClaimQueryPort
    ranker: RankingService
    family: str = "prior_bugs"

    def read(self, req: ReadRequest) -> ReadResponse:
        anchor_keys = service_anchor_keys(req.scope)

        rows = dedupe_claim_rows(
            self.claim_query.find_claims(
                ClaimQueryFilter(
                    pot_id=req.pot_id,
                    predicate_in=_BUG_PREDICATES,
                    include_invalidated=req.include_invalidated,
                    as_of=req.as_of,
                    source_ref_in=req.source_refs,
                    subgraph_not_in=EXCLUDE_KNOWLEDGE_SUBGRAPH,
                    fact_query=req.query,
                    limit=max(req.max_items * 4, 24),
                )
            )
        )
        if anchor_keys:
            # Other services' bugs can fill the pot-wide limit, so also fetch
            # the bugs that reproduce in the requested scope.
            scoped_rows = self.claim_query.find_claims(
                ClaimQueryFilter(
                    pot_id=req.pot_id,
                    predicate_in=("REPRODUCES",),
                    object_key_in=tuple(anchor_keys),
                    include_invalidated=req.include_invalidated,
                    as_of=req.as_of,
                    source_ref_in=req.source_refs,
                    subgraph_not_in=EXCLUDE_KNOWLEDGE_SUBGRAPH,
                    fact_query=req.query,
                    limit=max(req.max_items * 4, 24),
                )
            )
            rows = dedupe_claim_rows([*rows, *scoped_rows])
        rows = self._expand_bug_neighborhood(req, rows=rows, anchor_keys=anchor_keys)
        # Scope links come from every fetched row: a fix stays in scope through
        # its symptom even when the symptom itself is cut as irrelevant.
        bug_scope = _bug_scope_overlaps(rows, anchor_keys=anchor_keys)
        fix_bug = _fix_bug_index(rows)
        in_scope = [
            row
            for row in rows
            if row.predicate != "VERIFIED"
            and not (
                anchor_keys
                and _scope_overlap(
                    row, anchor_keys=anchor_keys, bug_scope=bug_scope, fix_bug=fix_bug
                )
                == 0.0
            )
        ]
        best = best_similarity(in_scope)
        # Off-scope rows must not set the relevance floor. Verifications are
        # evidence about a fix, not answers of their own: they stay with any
        # fix that stays, whatever their own similarity.
        kept = keep_relevant_rows(in_scope, req, group=_bug_key_for_row)
        kept_fixes = {key for row in kept if (key := _fix_key_for_row(row))}
        rows = kept + [
            row
            for row in rows
            if row.predicate == "VERIFIED" and _fix_key_for_row(row) in kept_fixes
        ]

        # Verification-count lookup: a Fix with two VERIFIED claims
        # (different sources) beats a Fix with none. Rather than re-
        # querying, we count VERIFIED rows in the same result set and
        # roll the count into the corroboration_count of the related
        # RESOLVED row.
        verification_details = entity_details(
            self.claim_query,
            pot_id=req.pot_id,
            entity_keys=(
                key
                for row in rows
                if row.predicate == "VERIFIED"
                for key in (row.subject_key, row.object_key)
            ),
            fields=(
                "outcome",
                "status",
                "verification_status",
                "summary",
                "description",
            ),
        )
        verification_counts = _count_verifications(
            rows, entity_details=verification_details
        )
        verification_outcomes = _verification_outcomes(
            rows, entity_details=verification_details
        )
        fix_details = entity_details(
            self.claim_query,
            pot_id=req.pot_id,
            entity_keys=_fix_keys(rows),
            fields=(
                "summary",
                "description",
                "root_cause",
                "fix_steps",
                "verification_status",
                "resolution_status",
                "source_status",
            ),
        )

        candidates: list[Candidate] = []
        for row in rows:
            if row.predicate == "VERIFIED":
                # Verifications fold into their target Fix's score; not
                # surfaced as standalone candidates.
                continue
            overlap = _scope_overlap(
                row,
                anchor_keys=anchor_keys,
                bug_scope=bug_scope,
                fix_bug=fix_bug,
            )
            if anchor_keys and overlap == 0.0:
                continue
            fix_key = _fix_key_for_row(row)
            verification_boost = verification_counts.get(fix_key, 0) if fix_key else 0
            candidates.append(
                Candidate(
                    candidate_key=claim_candidate_key(row),
                    payload=_payload_from_row(
                        row,
                        verifications=verification_boost,
                        details=fix_details.get(fix_key or ""),
                        verification_outcomes=verification_outcomes.get(
                            fix_key or "", {}
                        ),
                    ),
                    strength=row.evidence_strength,
                    valid_at=row.valid_at,
                    invalid_at=claim_ended_at(row),
                    confidence=row.confidence,
                    corroboration_count=claim_corroboration(row) + verification_boost,
                    scope_overlap=overlap if anchor_keys else None,
                    semantic_similarity=claim_semantic_similarity(row),
                )
            )

        ranked = rank_candidates(service=self.ranker, candidates=candidates, req=req)
        return ReadResponse(
            family=self.family,
            items=tuple(ranked),
            coverage_status=coverage_status_for(
                items=ranked,
                req=req,
                match_mode=getattr(self.claim_query, "match_mode", None),
                calibrated=getattr(self.claim_query, "scores_calibrated", False),
            ),
            meta={
                "best_similarity": best,
                "ranking_omitted": max(0, len(candidates) - len(ranked)),
                "candidate_pool_unit": "claims",
                "anchor_keys": list(anchor_keys),
                "candidate_pool": len(rows),
            },
        )

    def _expand_bug_neighborhood(
        self,
        req: ReadRequest,
        *,
        rows: list[ClaimRow],
        anchor_keys: Iterable[str],
    ) -> list[ClaimRow]:
        """Add bug/fix neighbor rows for matched symptom rows.

        Symptom search often matches only the ``REPRODUCES`` row. The agent
        still needs the fix and failed attempts, so expand by BugPattern key
        before ranking and inline-relation assembly.
        """
        if not rows:
            return rows
        bug_keys = set(_bug_keys(rows))
        fix_keys = set(_fix_keys(rows))
        expanded: list[ClaimRow] = list(rows)

        if bug_keys:
            expanded.extend(
                self.claim_query.find_claims(
                    ClaimQueryFilter(
                        pot_id=req.pot_id,
                        predicate_in=("REPRODUCES",),
                        subject_key_in=tuple(sorted(bug_keys)),
                        include_invalidated=req.include_invalidated,
                        as_of=req.as_of,
                        source_ref_in=req.source_refs,
                        subgraph_not_in=EXCLUDE_KNOWLEDGE_SUBGRAPH,
                        limit=max(len(bug_keys) * 8, 32),
                    )
                )
            )

        scope_rows = [row for row in expanded if row.predicate == "REPRODUCES"]
        if anchor_keys:
            scoped_bug_keys = {
                row.subject_key
                for row in scope_rows
                if _scope_overlap(row, anchor_keys=anchor_keys) > 0.0
            }
        else:
            scoped_bug_keys = {row.subject_key for row in scope_rows}
        if not scope_rows:
            scoped_bug_keys = set(bug_keys)

        if scoped_bug_keys:
            fix_rows = self.claim_query.find_claims(
                ClaimQueryFilter(
                    pot_id=req.pot_id,
                    predicate_in=("RESOLVED", "ATTEMPTED_FIX_FAILED"),
                    object_key_in=tuple(sorted(scoped_bug_keys)),
                    include_invalidated=req.include_invalidated,
                    as_of=req.as_of,
                    source_ref_in=req.source_refs,
                    subgraph_not_in=EXCLUDE_KNOWLEDGE_SUBGRAPH,
                    limit=max(len(scoped_bug_keys) * 8, 32),
                )
            )
            expanded.extend(fix_rows)
            fix_keys.update(_fix_keys(fix_rows))

        if fix_keys:
            # VERIFIED points from the actor/activity to the Fix.
            expanded.extend(
                self.claim_query.find_claims(
                    ClaimQueryFilter(
                        pot_id=req.pot_id,
                        predicate_in=("VERIFIED",),
                        object_key_in=tuple(sorted(fix_keys)),
                        include_invalidated=req.include_invalidated,
                        as_of=req.as_of,
                        source_ref_in=req.source_refs,
                        subgraph_not_in=EXCLUDE_KNOWLEDGE_SUBGRAPH,
                        limit=max(len(fix_keys) * 8, 32),
                    )
                )
            )

        return dedupe_claim_rows(expanded)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _scope_overlap(
    row: ClaimRow,
    *,
    anchor_keys: Iterable[str],
    bug_scope: Mapping[str, float] | None = None,
    fix_bug: Mapping[str, str] | None = None,
) -> float:
    if not anchor_keys:
        return 0.5
    anchors = set(anchor_keys)
    row_scope = row.properties.get("scope_keys")
    if isinstance(row_scope, list):
        hits = sum(1 for k in row_scope if k in anchors)
        if hits:
            return min(1.0, hits / max(len(anchors), 1))
    if row_in_anchor_set(row, anchors):
        return 1.0
    if bug_scope:
        if row.object_key in bug_scope:
            return bug_scope[row.object_key]
        bug_key = fix_bug.get(row.subject_key) if fix_bug else None
        if bug_key and bug_key in bug_scope:
            return bug_scope[bug_key]
    return 0.0


def _count_verifications(
    rows: Iterable[ClaimRow], *, entity_details: Mapping[str, Mapping[str, Any]]
) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        if row.predicate == "VERIFIED" and _verification_succeeded(
            row, entity_details=entity_details
        ):
            fix_key = _fix_key_for_row(row)
            if fix_key:
                counts[fix_key] = counts.get(fix_key, 0) + 1
    return counts


def _verification_succeeded(
    row: ClaimRow, *, entity_details: Mapping[str, Mapping[str, Any]]
) -> bool:
    raw_outcome = _verification_outcome_value(row, entity_details=entity_details)
    # Only explicit positive outcomes improve rank. Missing, failed, partial,
    # unknown and malformed values remain visible without adding corroboration.
    if raw_outcome is None:
        return False
    if isinstance(raw_outcome, bool):
        return raw_outcome
    if isinstance(raw_outcome, (int, float)):
        return False
    outcome = str(raw_outcome).strip().lower()
    return outcome in {
        "passed",
        "pass",
        "worked",
        "success",
        "succeeded",
        "verified",
        "true",
    }


def _verification_outcome_value(
    row: ClaimRow, *, entity_details: Mapping[str, Mapping[str, Any]]
) -> Any:
    for field in ("outcome", "verification_status", "status"):
        if field in row.properties:
            return row.properties[field]
    for entity_key in (row.subject_key, row.object_key):
        details = entity_details.get(entity_key, {})
        for field in ("outcome", "verification_status", "status"):
            if field in details:
                return details[field]
    return None


def _verification_outcomes(
    rows: Iterable[ClaimRow], *, entity_details: Mapping[str, Mapping[str, Any]]
) -> dict[str, dict[str, Any]]:
    outcomes: dict[str, list[dict[str, Any]]] = {}
    # Newest first on every backend: the latest check is the current word on
    # the fix. Undated checks come last.
    verified = sorted(
        (row for row in rows if row.predicate == "VERIFIED"),
        key=lambda row: (row.valid_at is None, -_instant(row.valid_at)),
    )
    for row in verified:
        fix_key = _fix_key_for_row(row)
        if not fix_key:
            continue
        raw_outcome = _verification_outcome_value(row, entity_details=entity_details)
        succeeded = _verification_succeeded(row, entity_details=entity_details)
        fact = row.fact or ""
        refs = list(row.source_refs or ((row.source_ref,) if row.source_ref else ()))
        item: dict[str, Any] = {
            "succeeded": succeeded,
            "outcome": raw_outcome,
            "fact": fact[:2_000] or None,
            "source_refs": refs[:12],
        }
        omitted: dict[str, int] = {}
        if len(fact) > 2_000:
            omitted["fact_characters"] = len(fact) - 2_000
        if len(refs) > 12:
            omitted["source_refs"] = len(refs) - 12
        if omitted:
            item["omitted"] = omitted
        outcomes.setdefault(fix_key, []).append(item)
    return {
        key: {"items": tuple(values[:12]), "omitted": max(0, len(values) - 12)}
        for key, values in outcomes.items()
    }


_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def _instant(value: datetime | None) -> int:
    # Whole microseconds: a float timestamp cannot tell apart instants a
    # microsecond apart far from 1970.
    if value is None:
        return 0
    if value.tzinfo is None or value.utcoffset() is None:
        value = value.replace(tzinfo=timezone.utc)
    return (value - _EPOCH) // timedelta(microseconds=1)


def _bug_scope_overlaps(
    rows: Iterable[ClaimRow], *, anchor_keys: Iterable[str]
) -> dict[str, float]:
    out: dict[str, float] = {}
    for row in rows:
        if row.predicate != "REPRODUCES":
            continue
        out[row.subject_key] = max(
            out.get(row.subject_key, 0.0),
            _scope_overlap(row, anchor_keys=anchor_keys),
        )
    return out


def _fix_bug_index(rows: Iterable[ClaimRow]) -> dict[str, str]:
    out: dict[str, str] = {}
    for row in rows:
        if row.predicate in {"RESOLVED", "ATTEMPTED_FIX_FAILED"}:
            out[row.subject_key] = row.object_key
    return out


def _bug_keys(rows: Iterable[ClaimRow]) -> list[str]:
    keys: set[str] = set()
    for row in rows:
        if row.predicate == "REPRODUCES":
            keys.add(row.subject_key)
        elif row.predicate in {"RESOLVED", "ATTEMPTED_FIX_FAILED"}:
            keys.add(row.object_key)
    return sorted(keys)


def _fix_keys(rows: Iterable[ClaimRow]) -> list[str]:
    keys: set[str] = set()
    for row in rows:
        fix_key = _fix_key_for_row(row)
        if fix_key:
            keys.add(fix_key)
    return sorted(keys)


def _bug_key_for_row(row: ClaimRow) -> str | None:
    """The bug a symptom or fix row is about, so a fix stays with its bug."""
    if row.predicate == "REPRODUCES":
        return row.subject_key
    if row.predicate in {"RESOLVED", "ATTEMPTED_FIX_FAILED"}:
        return row.object_key
    return None


def _fix_key_for_row(row: ClaimRow) -> str | None:
    if row.predicate in {"RESOLVED", "ATTEMPTED_FIX_FAILED"}:
        return row.subject_key
    if row.predicate == "VERIFIED":
        if row.object_key.startswith("fix:"):
            return row.object_key
    return None


def _payload_from_row(
    row: ClaimRow,
    *,
    verifications: int,
    details: Mapping[str, Any] | None,
    verification_outcomes: Mapping[str, Any],
) -> dict[str, Any]:
    extra: dict[str, Any] = {
        "is_attempted_failed_fix": row.predicate == "ATTEMPTED_FIX_FAILED",
        "verification_count": verifications,
    }
    if details:
        extra["details"] = dict(details)
    outcomes = list(verification_outcomes.get("items", ()))
    if outcomes:
        extra.setdefault("details", {})["verification_outcomes"] = outcomes
        omitted = verification_outcomes.get("omitted", 0)
        if omitted:
            extra["details"].setdefault("omitted", {})["verification_outcomes"] = {
                "items": omitted
            }
    return claim_payload(
        row,
        extra=extra,
    )


__all__ = ["PriorBugsReader"]
