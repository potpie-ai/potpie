"""InfraTopologyReader (topology core).

Inputs: scope (service / env / file). Logic: bounded neighbourhood
traversal over claim edges with topology predicates (``DEFINED_IN``,
``DEPLOYED_TO``, ``DEPENDS_ON``, ``USES``, ``HOSTED_ON``, ``OWNED_BY``,
``USES_ADAPTER``, ``CONFIGURES``, ``DEPLOYED_WITH``),
environment-filtered via the ``environment`` edge property. Supports
blast-radius (incoming ``DEPENDS_ON`` traversal with depth). Supports
``as_of`` via the bitemporal predicate.

When a harness records ``Service DEPLOYED_TO Environment`` with the
environment stamped on the edge, the question "what env runs auth-svc?"
returns a real edge instead of 0% coverage.

When the read carries a free-text ``query``, discovered rows are scored
against it (``semantic_similarity``) so ranking is query-sensitive; the
traversal itself stays query-free so the same topology is discovered
either way.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from potpie_context_engine.application.readers._common import (
    claim_ended_at,
    EXCLUDE_KNOWLEDGE_SUBGRAPH,
    ReadRequest,
    ReadResponse,
    claim_candidate_key,
    claim_corroboration,
    claim_environment,
    claim_payload,
    claim_semantic_similarity,
    best_similarity,
    coverage_status_for,
    dedupe_claim_rows,
    rank_candidates,
    service_anchor_keys,
)
from potpie_context_engine.application.readers._details import entity_details
from potpie_context_engine.core.graph_views import (
    DEFAULT_TRAVERSAL_DEPTH,
    MAX_TRAVERSAL_DEPTH,
)
from potpie_context_engine.core.ports.claim_query import (
    ClaimQueryFilter,
    ClaimQueryPort,
    ClaimRow,
)
from potpie_context_engine.core.search_profile import search_span
from potpie_context_engine.domain.ranking import Candidate, RankingService


_INFRA_PREDICATES: tuple[str, ...] = (
    "DEFINED_IN",
    "DEPLOYED_TO",
    "DEPENDS_ON",
    "USES",
    "USES_ADAPTER",
    "CONFIGURES",
    "DEPLOYED_WITH",
    "EXPOSES",
    "HOSTED_ON",
    "OWNED_BY",
)


# The traversal budget is the view's, not the reader's: ``graph_views``
# declares it once and advertises it through the view contract, so the CLI
# can cap a request before dispatch at the same number this walk enforces.
_MAX_TRAVERSAL_DEPTH = MAX_TRAVERSAL_DEPTH


@dataclass(slots=True)
class InfraTopologyReader:
    claim_query: ClaimQueryPort
    ranker: RankingService
    family: str = "infra_topology"
    max_blast_radius_depth: int = DEFAULT_TRAVERSAL_DEPTH

    def read(self, req: ReadRequest) -> ReadResponse:
        anchor_keys = service_anchor_keys(req.scope, include_anchor_entity_key=True)
        environment_filter = _normalise_environment(req.scope.get("environment"))
        include_unqualified_environment = _scope_bool(
            req.scope, "include_unqualified_environment"
        )
        rows = self._traverse(
            req,
            anchor_keys=anchor_keys,
            environment_filter=environment_filter,
            include_unqualified_environment=include_unqualified_environment,
        )
        # A topology read walks the graph: a query reorders what the walk
        # found but never prunes it, so no relevance cut applies here.
        best = best_similarity(rows)
        endpoint_details = entity_details(
            self.claim_query,
            pot_id=req.pot_id,
            entity_keys=(
                key for row in rows for key in (row.subject_key, row.object_key)
            ),
            fields=(
                "name",
                "summary",
                "description",
                "method",
                "path",
                "url",
                "protocol",
            ),
        )

        candidates: list[Candidate] = []
        for row in rows:
            if not _matches_environment(
                row,
                environment_filter=environment_filter,
                include_unqualified_environment=include_unqualified_environment,
            ):
                continue

            overlap = _scope_overlap(
                row, anchor_keys=anchor_keys, environment=environment_filter
            )
            candidates.append(
                Candidate(
                    candidate_key=claim_candidate_key(row),
                    payload=_payload_from_row(row, entity_details=endpoint_details),
                    strength=row.evidence_strength,
                    valid_at=row.valid_at,
                    invalid_at=claim_ended_at(row),
                    confidence=row.confidence,
                    scope_overlap=overlap,
                    corroboration_count=claim_corroboration(row),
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
                "environment": environment_filter,
                "include_unqualified_environment": include_unqualified_environment,
                "candidate_pool": len(rows),
                # The walk that actually ran. ``requested_depth`` is echoed
                # verbatim so a caller can see that 100 became 4 even when
                # the CLI in front did not say so.
                "requested_depth": req.depth,
                "effective_depth": (
                    self._effective_depth(req.depth) if anchor_keys else None
                ),
                "max_depth": _MAX_TRAVERSAL_DEPTH,
                "direction": (req.direction or "both").lower() if anchor_keys else None,
            },
        )

    def _effective_depth(self, requested: int | None) -> int:
        """The hop count a request walks: default, else the capped request."""
        if isinstance(requested, int) and requested > 0:
            return min(requested, _MAX_TRAVERSAL_DEPTH)
        return self.max_blast_radius_depth

    def _traverse(
        self,
        req: ReadRequest,
        *,
        anchor_keys: Iterable[str],
        environment_filter: str | None,
        include_unqualified_environment: bool,
    ) -> list[ClaimRow]:
        """Bounded neighbourhood traversal (depth-limited BFS).

        Each hop fans out from the current anchor frontier in both
        directions (outgoing + incoming). The depth bound is set on
        the reader; depth=2 lets queries like "what env runs service X"
        (Service → DEPLOYED_TO → Env, one hop) plus a second hop for
        blast-radius (Service ← DEPENDS_ON — caller, or Service → USES →
        DataStore) without paging through irrelevant subgraphs.
        """
        # The store filters by environment before its limit, so claims from
        # other environments cannot fill the page. Unqualified claims still
        # need the check below.
        environment_in = (
            (environment_filter,)
            if environment_filter and not include_unqualified_environment
            else ()
        )
        if not anchor_keys:
            rows = self.claim_query.find_claims(
                ClaimQueryFilter(
                    pot_id=req.pot_id,
                    predicate_in=_INFRA_PREDICATES,
                    include_invalidated=req.include_invalidated,
                    as_of=req.as_of,
                    source_ref_in=req.source_refs,
                    subgraph_not_in=EXCLUDE_KNOWLEDGE_SUBGRAPH,
                    fact_query=req.query,
                    environment_in=environment_in,
                    limit=max(req.max_items * 4, 16),
                )
            )
            return dedupe_claim_rows(
                _filter_environment(
                    rows,
                    environment_filter=environment_filter,
                    include_unqualified_environment=include_unqualified_environment,
                )
            )

        # Traverse-axis controls: bounded depth and direction-aware walk.
        depth = self._effective_depth(req.depth)
        direction = (req.direction or "both").lower()

        seen_rows: dict[str, ClaimRow] = {}
        frontier: set[str] = set(anchor_keys)
        visited_anchors: set[str] = set()
        limit_per_hop = max(req.max_items * 4, 16)

        for hop in range(1, depth + 1):
            if not frontier:
                break
            current = tuple(sorted(frontier - visited_anchors))
            if not current:
                break
            visited_anchors.update(current)

            with search_span(
                "hop", hop=hop, direction=direction, frontier=len(current)
            ) as span:
                hop_rows: list[ClaimRow] = []
                for axis in ("out", "in"):
                    if direction not in (axis, "both"):
                        continue
                    hop_rows.extend(
                        self.claim_query.find_claims(
                            ClaimQueryFilter(
                                pot_id=req.pot_id,
                                predicate_in=_INFRA_PREDICATES,
                                subject_key_in=current if axis == "out" else (),
                                object_key_in=current if axis == "in" else (),
                                include_invalidated=req.include_invalidated,
                                as_of=req.as_of,
                                source_ref_in=req.source_refs,
                                subgraph_not_in=EXCLUDE_KNOWLEDGE_SUBGRAPH,
                                environment_in=environment_in,
                                limit=limit_per_hop,
                            )
                        )
                    )
                eligible = _filter_environment(
                    hop_rows,
                    environment_filter=environment_filter,
                    include_unqualified_environment=include_unqualified_environment,
                )
                before = len(seen_rows)
                next_frontier: set[str] = set()
                for row in dedupe_claim_rows(eligible):
                    key = claim_candidate_key(row)
                    if key in seen_rows:
                        continue
                    seen_rows[key] = row
                    if row.subject_key in current:
                        next_frontier.add(row.object_key)
                    if row.object_key in current:
                        next_frontier.add(row.subject_key)
                frontier = next_frontier - visited_anchors
                if span:
                    new = len(seen_rows) - before
                    span.set_attributes(
                        dict(
                            rows_from_lookups=len(hop_rows),
                            rows_after_environment=len(eligible),
                            new_edges=new,
                            duplicates=len(eligible) - new,
                            next_frontier=len(frontier),
                        )
                    )

        return self._stamp_query_similarity(req, list(seen_rows.values()))

    def _stamp_query_similarity(
        self, req: ReadRequest, rows: list[ClaimRow]
    ) -> list[ClaimRow]:
        """Stamp ``semantic_similarity`` onto already-traversed rows.

        The traversal itself stays query-free: on vector backends a
        ``fact_query`` turns ``find_claims`` into a top-k similarity search,
        which would silently prune frontier edges and change *which* topology
        is discovered. Scoring the discovered rows afterwards keeps discovery
        query-insensitive while making ranking query-sensitive.
        """
        if not req.query or not rows:
            return rows
        claim_keys = tuple(sorted({row.claim_key for row in rows if row.claim_key}))
        if not claim_keys:
            return rows
        scored = self.claim_query.find_claims(
            ClaimQueryFilter(
                pot_id=req.pot_id,
                predicate_in=_INFRA_PREDICATES,
                claim_key_in=claim_keys,
                include_invalidated=req.include_invalidated,
                as_of=req.as_of,
                source_ref_in=req.source_refs,
                subgraph_not_in=EXCLUDE_KNOWLEDGE_SUBGRAPH,
                fact_query=req.query,
                limit=len(claim_keys),
            )
        )
        # Score and how it was made: a word-overlap score keeps its marker so
        # the coverage check still asks for a shared content word.
        similarity_by_key: dict[str, tuple[float, Any]] = {}
        for row in scored:
            sim = claim_semantic_similarity(row)
            if row.claim_key and sim is not None:
                similarity_by_key[row.claim_key] = (
                    sim,
                    row.properties.get("similarity_mode"),
                )

        out: list[ClaimRow] = []
        for row in rows:
            stamp = similarity_by_key.get(row.claim_key) if row.claim_key else None
            if stamp is None:
                # No stamp for this row (e.g. missing claim_key or the vector
                # top-k skipped it): leave it unset so the ranker uses its
                # neutral default instead of a fabricated score.
                out.append(row)
                continue
            sim, mode = stamp
            props = dict(row.properties)
            props["semantic_similarity"] = sim
            if mode is None:
                props.pop("similarity_mode", None)
            else:
                props["similarity_mode"] = mode
            out.append(dataclasses.replace(row, properties=props))
        return out


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _normalise_environment(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip().lower()
    return None


def _scope_bool(scope: Mapping[str, Any], key: str) -> bool:
    value = scope.get(key)
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return False


def _filter_environment(
    rows: Iterable[ClaimRow],
    *,
    environment_filter: str | None,
    include_unqualified_environment: bool,
) -> list[ClaimRow]:
    return [
        row
        for row in rows
        if _matches_environment(
            row,
            environment_filter=environment_filter,
            include_unqualified_environment=include_unqualified_environment,
        )
    ]


def _matches_environment(
    row: ClaimRow,
    *,
    environment_filter: str | None,
    include_unqualified_environment: bool,
) -> bool:
    if environment_filter is None:
        return True
    row_env = _row_environment(row)
    if row_env == environment_filter:
        return True
    return include_unqualified_environment and row_env is None


def _row_environment(row: ClaimRow) -> str | None:
    return claim_environment(row)


def _scope_overlap(
    row: ClaimRow,
    *,
    anchor_keys: Iterable[str],
    environment: str | None,
) -> float:
    score = 0.0
    bumps = 0
    if any(k == row.subject_key or k == row.object_key for k in anchor_keys):
        score += 1.0
        bumps += 1
    if environment and _row_environment(row) == environment:
        score += 1.0
        bumps += 1
    if bumps == 0:
        return 0.5  # neutral: unscoped result
    return min(1.0, score / max(bumps, 1))


def _payload_from_row(
    row: ClaimRow, *, entity_details: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    details = {
        key: value
        for key, value in (
            ("subject", entity_details.get(row.subject_key)),
            ("object", entity_details.get(row.object_key)),
        )
        if value
    }
    return claim_payload(
        row,
        environment=_row_environment(row),
        extra={"details": details} if details else None,
    )


__all__ = ["InfraTopologyReader"]
