"""FeaturesReader.

Answers "what does this repo/service provide?" from explicit feature claims.
It intentionally reads only PROVIDES / IMPLEMENTED_IN so feature context does
not get polluted by generic topology edges.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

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
    scoped_entity_keys,
)
from potpie_context_engine.core.ports.claim_query import (
    ClaimQueryFilter,
    ClaimQueryPort,
    ClaimRow,
)
from potpie_context_engine.domain.ranking import Candidate, RankingService


_FEATURE_PREDICATES: tuple[str, ...] = ("PROVIDES", "IMPLEMENTED_IN")


@dataclass(slots=True)
class FeaturesReader:
    claim_query: ClaimQueryPort
    ranker: RankingService
    family: str = "features"

    def read(self, req: ReadRequest) -> ReadResponse:
        anchor_keys = scoped_entity_keys(
            req.scope,
            prefixes=("service", "repo"),
            include_anchor_entity_key=True,
        )
        rows, budget_reached = self._rows(req, anchor_keys=anchor_keys)
        best = best_similarity(rows)
        rows = keep_relevant_rows(rows, req, group=_feature_key)

        candidates: list[Candidate] = []
        for row in rows:
            overlap = _scope_overlap(row, anchor_keys=anchor_keys)
            if anchor_keys and overlap == 0.0:
                continue
            candidates.append(
                Candidate(
                    candidate_key=claim_candidate_key(row),
                    payload=_payload_from_row(row),
                    strength=row.evidence_strength,
                    valid_at=row.valid_at,
                    invalid_at=claim_ended_at(row),
                    confidence=row.confidence,
                    corroboration_count=claim_corroboration(row),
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
                "anchor_keys": list(anchor_keys),
                "scope": "anchors" if anchor_keys else "selected_pot",
                "bounded_overview": True,
                "result_limit": req.max_items,
                "candidate_pool": len(rows),
                "candidate_pool_unit": "claims",
                "candidate_budget_reached": budget_reached,
                "ranking_omitted": max(0, len(candidates) - len(ranked)),
                "completeness": (
                    "truncated"
                    if len(candidates) > len(ranked)
                    else "unknown"
                    if budget_reached or req.query
                    else "complete"
                ),
            },
        )

    def _rows(
        self, req: ReadRequest, *, anchor_keys: Iterable[str]
    ) -> tuple[list[ClaimRow], bool]:
        anchors = tuple(anchor_keys)
        budget_reached = False

        def find(filter_: ClaimQueryFilter) -> list[ClaimRow]:
            nonlocal budget_reached
            found = list(self.claim_query.find_claims(filter_))
            budget_reached |= len(found) >= filter_.limit
            return found

        base = {
            "pot_id": req.pot_id,
            "include_invalidated": req.include_invalidated,
            "as_of": req.as_of,
            "source_ref_in": req.source_refs,
            "subgraph_not_in": EXCLUDE_KNOWLEDGE_SUBGRAPH,
            "limit": max(req.max_items * 6, 48),
        }
        if not anchors:
            rows = dedupe_claim_rows(
                find(
                    ClaimQueryFilter(
                        **base,
                        predicate_in=_FEATURE_PREDICATES,
                        fact_query=req.query,
                    )
                )
            )

            return rows, budget_reached

        rows: list[ClaimRow] = []
        rows.extend(
            find(
                ClaimQueryFilter(
                    **base,
                    predicate_in=("PROVIDES",),
                    subject_key_in=anchors,
                    fact_query=req.query,
                )
            )
        )
        rows.extend(
            find(
                ClaimQueryFilter(
                    **base,
                    predicate_in=("IMPLEMENTED_IN",),
                    object_key_in=anchors,
                    fact_query=req.query,
                )
            )
        )

        feature_keys = _feature_keys(rows)
        if feature_keys:
            rows.extend(
                find(
                    ClaimQueryFilter(
                        **base,
                        predicate_in=("PROVIDES",),
                        object_key_in=tuple(feature_keys),
                    )
                )
            )
            rows.extend(
                find(
                    ClaimQueryFilter(
                        **base,
                        predicate_in=("IMPLEMENTED_IN",),
                        subject_key_in=tuple(feature_keys),
                    )
                )
            )
        return dedupe_claim_rows(rows), budget_reached


def _feature_key(row: ClaimRow) -> str | None:
    """The feature a row is about, so a matching feature keeps its location."""
    if row.predicate == "PROVIDES":
        return row.object_key
    if row.predicate == "IMPLEMENTED_IN":
        return row.subject_key
    return None


def _feature_keys(rows: Iterable[ClaimRow]) -> list[str]:
    return sorted({key for row in rows if (key := _feature_key(row))})


def _scope_overlap(row: ClaimRow, *, anchor_keys: Iterable[str]) -> float:
    if not anchor_keys:
        return 0.5
    anchors = set(anchor_keys)
    return 1.0 if row_in_anchor_set(row, anchors) else 0.6


def _payload_from_row(row: ClaimRow) -> dict[str, Any]:
    return claim_payload(row, extra={"properties": dict(row.properties or {})})


__all__ = ["FeaturesReader"]
