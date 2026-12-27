"""DecisionsReader.

Surfaces ADR-style decision memory from DECIDED / AFFECTS claims. Decisions are
anchored as ``Decision -> scope`` edges, so scoped reads start at the object side
and then expand to sibling decision impact claims.
"""

from __future__ import annotations

from dataclasses import dataclass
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
    scoped_entity_keys,
)
from potpie_context_engine.application.readers._details import entity_details
from potpie_context_engine.core.ports.claim_query import (
    ClaimQueryFilter,
    ClaimQueryPort,
    ClaimRow,
)
from potpie_context_engine.domain.ranking import Candidate, RankingService


_DECISION_PREDICATES: tuple[str, ...] = ("DECIDED", "AFFECTS")


@dataclass(slots=True)
class DecisionsReader:
    claim_query: ClaimQueryPort
    ranker: RankingService
    family: str = "decisions"

    def read(self, req: ReadRequest) -> ReadResponse:
        anchor_keys = scoped_entity_keys(
            req.scope,
            prefixes=("service", "repo", "environment", "datastore", "cluster"),
            include_anchor_entity_key=True,
        )
        rows = self._rows(req, anchor_keys=anchor_keys)
        best = best_similarity(rows)
        rows = keep_relevant_rows(rows, req)
        details_by_key = entity_details(
            self.claim_query,
            pot_id=req.pot_id,
            entity_keys=(row.subject_key for row in rows),
            fields=("title", "status", "rationale", "alternatives_rejected"),
        )

        candidates: list[Candidate] = []
        for row in rows:
            overlap = _scope_overlap(row, anchor_keys=anchor_keys)
            if anchor_keys and overlap == 0.0:
                continue
            candidates.append(
                Candidate(
                    candidate_key=claim_candidate_key(row),
                    payload=_payload_from_row(
                        row, details=details_by_key.get(row.subject_key)
                    ),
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
                "ranking_omitted": max(0, len(candidates) - len(ranked)),
                "candidate_pool_unit": "claims",
                "anchor_keys": list(anchor_keys),
                "candidate_pool": len(rows),
            },
        )

    def _rows(self, req: ReadRequest, *, anchor_keys: Iterable[str]) -> list[ClaimRow]:
        anchors = tuple(anchor_keys)
        base = {
            "pot_id": req.pot_id,
            "predicate_in": _DECISION_PREDICATES,
            "include_invalidated": req.include_invalidated,
            "as_of": req.as_of,
            "source_ref_in": req.source_refs,
            "subgraph_not_in": EXCLUDE_KNOWLEDGE_SUBGRAPH,
            "limit": max(req.max_items * 8, 64),
            "fact_query": req.query,
        }
        if not anchors:
            return dedupe_claim_rows(
                self.claim_query.find_claims(ClaimQueryFilter(**base))
            )

        rows = self.claim_query.find_claims(
            ClaimQueryFilter(**base, object_key_in=anchors)
        )
        decision_keys = tuple(sorted({row.subject_key for row in rows}))
        if decision_keys:
            # A decision's other records can hold the answer, so they are
            # scored against the query too. The unscored pass after it keeps
            # records a vector backend leaves out of a scored page, such as
            # ones stored without an embedding; dedupe keeps the scored copy.
            for fact_query in (req.query, None) if req.query else (None,):
                rows.extend(
                    self.claim_query.find_claims(
                        ClaimQueryFilter(
                            **{**base, "fact_query": fact_query},
                            subject_key_in=decision_keys,
                        )
                    )
                )
        return dedupe_claim_rows(rows)


def _scope_overlap(row: ClaimRow, *, anchor_keys: Iterable[str]) -> float:
    if not anchor_keys:
        return 0.5
    anchors = set(anchor_keys)
    if row_in_anchor_set(row, anchors):
        return 1.0
    if row.subject_key.startswith("decision:"):
        return 0.6
    return 0.0


def _payload_from_row(
    row: ClaimRow, *, details: Mapping[str, Any] | None
) -> dict[str, Any]:
    extra: dict[str, Any] = {"properties": dict(row.properties or {})}
    if details:
        extra["details"] = dict(details)
    return claim_payload(row, extra=extra)


__all__ = ["DecisionsReader"]
