"""CodeReader: the ``code`` include family, answered from local checkouts.

Like ``resources``, this family does not read the claim store. It asks a
:class:`CodeIndexPort` about the checkouts the host allowed for this request
(``ReadRequest.code_roots``) and hands the hits to the shared ranker, so a code
match carries the same 0-1 score and per-factor breakdown as every other item.

Relevance comes from the index's fused rank, decayed the way lexical passage
ranks are, with an exact definition-name match pinned at 1.0. The checkout is
the source of truth for what the code says, so strength is ``deterministic``.

Degradation is labeled: no roots or no index answers ``match_mode="disabled"``
with a ``detail`` saying which, never an unexplained empty family.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from potpie_context_engine.application.readers._common import (
    ReadRequest,
    ReadResponse,
    coverage_status_from_count,
    rank_candidates,
)
from potpie_context_engine.core.cli_commands import join_command
from potpie_context_engine.core.ports.code_index import (
    CodeHit,
    CodeIndexPort,
    NullCodeIndex,
)
from potpie_context_engine.core.ports.resource_index import (
    LEXICAL_RANK_DECAY,
    MATCH_MODE_DISABLED,
)
from potpie_context_engine.core.search_profile import annotate
from potpie_context_engine.domain.ranking import Candidate, RankingService

NO_ROOTS_DETAIL = (
    "no local checkout of this pot's repositories is available to search; "
    "run the command inside a checkout registered with 'potpie source add repo .'"
)


@dataclass(slots=True)
class CodeReader:
    index: CodeIndexPort
    ranker: RankingService
    claim_query: Any = None
    """Accepted and unused, so the orchestrator builds every reader alike."""

    family: str = "code"

    def read(self, req: ReadRequest) -> ReadResponse:
        query = (req.query or "").strip()
        detail = None
        if not query:
            detail = "code needs a query; none was given"
        elif isinstance(self.index, NullCodeIndex):
            detail = self.index.detail
        elif not req.code_roots:
            detail = NO_ROOTS_DETAIL
        if detail is not None:
            return ReadResponse(
                family=self.family,
                items=(),
                coverage_status="empty",
                meta={
                    "match_mode": MATCH_MODE_DISABLED,
                    "candidate_pool": 0,
                    "detail": detail,
                },
            )
        result = self.index.search(
            query=query, roots=req.code_roots, limit=max(req.max_items * 2, 8)
        )
        annotate(match_mode=result.match_mode, roots=result.roots_searched)
        repo_scope = str(req.scope.get("repo") or "").strip().lower()
        ranked = rank_candidates(
            service=self.ranker,
            candidates=[_candidate(hit, repo_scope) for hit in result.hits],
            req=req,
        )
        return ReadResponse(
            family=self.family,
            items=tuple(ranked),
            coverage_status=coverage_status_from_count(
                found=len(ranked), requested=req.max_items
            ),
            meta={
                "match_mode": result.match_mode,
                "profile": result.profile,
                "candidate_pool": result.candidates,
                "candidate_pool_unit": "code_locations",
                "roots_searched": result.roots_searched,
                "ranking_omitted": max(0, len(result.hits) - len(ranked)),
                "detail": result.detail,
            },
        )


def code_asset_key(hit: CodeHit) -> str:
    """The ``CodeAsset`` key shape: ``code:<repo>:<path-or-symbol>``."""
    anchor = f"{hit.path}#{hit.symbol}" if hit.symbol else hit.path
    return f"code:{hit.repo}:{anchor}"


def _relevance(hit: CodeHit) -> float:
    if hit.exact_symbol:
        return 1.0
    return LEXICAL_RANK_DECAY / (LEXICAL_RANK_DECAY - 1.0 + hit.rank)


def _candidate(hit: CodeHit, repo_scope: str) -> Candidate:
    scope_overlap = None
    if repo_scope:
        scope_overlap = 1.0 if repo_scope in hit.repo.lower() else 0.0
    return Candidate(
        candidate_key=code_asset_key(hit),
        payload=_payload(hit),
        strength="deterministic",
        semantic_similarity=_relevance(hit),
        scope_overlap=scope_overlap,
    )


def _payload(hit: CodeHit) -> dict[str, Any]:
    file = str(Path(hit.root) / hit.path)
    return {
        "kind": "code_match",
        "repo": hit.repo,
        "path": hit.path,
        "line": hit.line,
        "end_line": hit.end_line,
        "symbol": hit.symbol,
        "symbol_kind": hit.symbol_kind,
        "language": hit.language,
        "snippet": hit.snippet,
        "matched_by": list(hit.matched_by),
        "line_matches": hit.line_matches,
        "retrieval": {"rank": hit.rank, "exact_symbol": hit.exact_symbol},
        "follow_up_commands": {
            "outline": join_command(["potpie", "code", "outline", file]),
        },
    }


__all__ = ["CodeReader", "code_asset_key"]
