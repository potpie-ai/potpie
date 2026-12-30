"""OwnersReader.

Returns ownership claims for scoped services / repos plus team membership edges
that explain owner context.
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


_OWNER_PREDICATES: tuple[str, ...] = ("OWNED_BY", "MEMBER_OF")


@dataclass(slots=True)
class OwnersReader:
    claim_query: ClaimQueryPort
    ranker: RankingService
    family: str = "owners"

    def read(self, req: ReadRequest) -> ReadResponse:
        anchor_keys = scoped_entity_keys(
            req.scope,
            prefixes=("service", "repo"),
            include_anchor_entity_key=True,
        )
        rows = self._rows(req, anchor_keys=anchor_keys)
        best = best_similarity(rows)
        rows = _keep_relevant_owners(rows, req)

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
            "include_invalidated": req.include_invalidated,
            "as_of": req.as_of,
            "source_ref_in": req.source_refs,
            "subgraph_not_in": EXCLUDE_KNOWLEDGE_SUBGRAPH,
            "limit": max(req.max_items * 8, 64),
            "fact_query": req.query,
        }
        if not anchors:
            return dedupe_claim_rows(
                self.claim_query.find_claims(
                    ClaimQueryFilter(**base, predicate_in=_OWNER_PREDICATES)
                )
            )

        rows = self.claim_query.find_claims(
            ClaimQueryFilter(**base, predicate_in=("OWNED_BY",), subject_key_in=anchors)
        )
        owner_keys = sorted({row.object_key for row in rows})
        # An empty key tuple means "no filter" to the claim store, so only
        # query MEMBER_OF for owner kinds that are actually present.
        person_keys = tuple(key for key in owner_keys if key.startswith("person:"))
        team_keys = tuple(key for key in owner_keys if key.startswith("team:"))
        # Expansion is structural: no fact_query, so a vector backend cannot prune it.
        member_of = {**base, "predicate_in": ("MEMBER_OF",), "fact_query": None}
        if person_keys:
            rows.extend(
                self.claim_query.find_claims(
                    ClaimQueryFilter(**member_of, subject_key_in=person_keys)
                )
            )
        if team_keys:
            rows.extend(
                self.claim_query.find_claims(
                    ClaimQueryFilter(**member_of, object_key_in=team_keys)
                )
            )
        return dedupe_claim_rows(rows)


def _keep_relevant_owners(rows: list[ClaimRow], req: ReadRequest) -> list[ClaimRow]:
    """Rows relevant to the query, plus the memberships of owners that stayed.

    An ownership row and the membership explaining it have different
    subjects (the service, then the person), so they share no group. Each
    row is judged on its own first; then a membership whose person or team
    owns something that stayed comes back with it.
    """
    kept = {id(row) for row in keep_relevant_rows(rows, req, group=lambda _: None)}
    owners = {
        row.object_key
        for row in rows
        if id(row) in kept and row.predicate == "OWNED_BY"
    }
    return [
        row
        for row in rows
        if id(row) in kept
        or (
            row.predicate == "MEMBER_OF"
            and (row.subject_key in owners or row.object_key in owners)
        )
    ]


def _scope_overlap(row: ClaimRow, *, anchor_keys: Iterable[str]) -> float:
    if not anchor_keys:
        return 0.5
    anchors = set(anchor_keys)
    if row_in_anchor_set(row, anchors):
        return 1.0
    if row.predicate == "MEMBER_OF":
        return 0.7
    return 0.0


def _payload_from_row(row: ClaimRow) -> dict[str, Any]:
    return claim_payload(row, extra={"properties": dict(row.properties or {})})


__all__ = ["OwnersReader"]
