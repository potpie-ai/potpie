"""Build the canonical :class:`AgentEnvelope` from reader responses (P8).

This service is the single envelope-shaper for the read path. The
:class:`ReadOrchestrator` hands in a list of ``(include, ReadResponse)``
pairs and the resolved intent; the builder sorts cross-include by ranker
score, computes per-include coverage, and rolls up the overall confidence
per F5. It is the only envelope shape.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Iterable, Mapping, Sequence

from potpie_context_engine.application.readers._common import ReadResponse
from potpie_context_engine.core.agent_context_port import (
    includes_for_request,
    normalize_context_intent,
    unsupported_include_values,
)
from potpie_context_engine.core.agent_envelope import (
    AgentEnvelope,
    CoverageReport,
    EvidenceItem,
    UnsupportedInclude,
    derive_overall_confidence,
)
from potpie_context_engine.core.graph_views import INCLUDE_TO_VIEW


# Cross-include demotion so a doc corpus cannot crowd project memory out of a
# mixed envelope (resources P9). Applied only here — DocsReader itself is
# unchanged, so a pure ``--include docs`` read keeps its internal ranking.
INCLUDE_RANK_WEIGHT: Mapping[str, float] = {
    "prior_bugs": 1.0,
    "decisions": 1.0,
    "coding_preferences": 1.0,
    "features": 1.0,
    "owners": 1.0,
    "infra_topology": 1.0,
    "timeline": 1.0,
    "docs": 0.65,
    # Below ``docs`` on purpose. A document corpus produces far more matchable
    # text than project memory does, so at equal weight a mixed envelope fills
    # with chunk hits and the decisions and prior bugs the agent asked for fall
    # off the end — the same crowding that demoting ``docs`` to 0.65 fixed, one
    # order of magnitude worse because the unit here is a chunk rather than a
    # section. A pure ``--include resources`` read is unaffected: the weight is
    # applied across includes, never inside the reader.
    "resources": 0.6,
    "raw_graph": 0.5,
}


def include_rank_weight(include: str, intent: str | None = None) -> float:
    if intent == "definition":
        return {"docs": 1.0, "resources": 0.95}.get(include, 0.5)
    if intent == "docs":
        return {"docs": 1.0, "resources": 1.0}.get(include, 0.8)
    return float(INCLUDE_RANK_WEIGHT.get(include, 1.0))


def _lexical_coverage_floor(include: str, payload: Mapping[str, object]) -> float:
    """Protect strong query-term matches, not partial overlaps or unknown scores.

    Only a query of two or more distinct words counts: every chunk containing
    the one word of a one-word query has full coverage, which proves little.
    """
    retrieval = payload.get("retrieval")
    if include != "resources" or not isinstance(retrieval, Mapping):
        return 0.0
    coverage = retrieval.get("term_coverage")
    terms = retrieval.get("query_terms")
    # An index that did not count its terms cannot show the query had two.
    if not isinstance(terms, int) or isinstance(terms, bool) or terms < 2:
        return 0.0
    if (
        retrieval.get("lexical_rank") is not None
        and isinstance(coverage, (int, float))
        and not isinstance(coverage, bool)
        and 0.8 <= coverage <= 1.0
    ):
        return float(coverage)
    return 0.0


def _cap_lexical_floor(item: EvidenceItem, cap: float) -> EvidenceItem:
    floor = item.breakdown.get("lexical_coverage_floor", 0.0)
    base = item.breakdown["reader_score"] * item.breakdown["include_weight"]
    if floor <= base or floor <= cap:
        return item
    capped = max(base, cap)
    return replace(
        item,
        score=capped,
        breakdown={**dict(item.breakdown), "lexical_coverage_floor": capped},
    )


def _floor_lifted(item: EvidenceItem) -> bool:
    base = item.breakdown["reader_score"] * item.breakdown["include_weight"]
    return item.breakdown.get("lexical_coverage_floor", 0.0) > base


@dataclass(slots=True)
class IncludeResult:
    """One reader's contribution to the envelope."""

    include: str
    response: ReadResponse


@dataclass(slots=True)
class EnvelopeBuilder:
    """Stateless service. Inject custom intent/include mappings via constructor."""

    additional_includes: frozenset[str] = frozenset()
    view_by_include: Mapping[str, str] = field(default_factory=lambda: INCLUDE_TO_VIEW)

    def build(
        self,
        *,
        pot_id: str,
        intent: str,
        results: Iterable[IncludeResult],
        requested_includes: Sequence[str] | None = None,
        extra_unsupported: Sequence[UnsupportedInclude] = (),
        as_of: datetime | None = None,
        metadata: Mapping[str, object] | None = None,
    ) -> AgentEnvelope:
        intent = normalize_context_intent(intent)
        requested_list = list(requested_includes or [])
        # Resolve against the canonical vocabulary: empty request → the
        # intent's default includes; unknown names → ``unsupported`` (never
        # silently dropped to zero).
        resolved = includes_for_request(intent, requested_list, [])
        unsupported_names = [
            name
            for name in unsupported_include_values(requested_list)
            if name not in self.additional_includes
        ]
        unsupported_set = set(unsupported_names)
        matched = [inc for inc in resolved if inc not in unsupported_set]
        matched_set = set(matched)
        # Unknown names (not in the vocab) + caller-supplied not-implemented
        # entries (in-vocab includes the orchestrator had no reader for).
        unsupported_raw = tuple(
            UnsupportedInclude(name=name, reason="unknown_include")
            for name in unsupported_names
        ) + tuple(extra_unsupported)

        items: list[EvidenceItem] = []
        coverage: list[CoverageReport] = []
        reader_metadata: dict[str, dict[str, object]] = {}
        for include_result in results:
            inc = include_result.include
            if matched and inc not in matched_set:
                # Reader produced output but caller didn't ask for it
                # under this intent. Skip silently.
                continue
            resp = include_result.response
            reader_metadata[inc] = dict(resp.meta)
            weight = include_rank_weight(inc, intent)
            for ranked in resp.items:
                payload = dict(ranked.candidate.payload)
                # Definition readers already distinguish affirmative evidence,
                # negation and authority; lexical overlap must not override that.
                lexical_floor = (
                    _lexical_coverage_floor(inc, payload)
                    if intent != "definition"
                    else 0.0
                )
                score = ranked.score * weight
                items.append(
                    EvidenceItem(
                        include=inc,
                        candidate_key=ranked.candidate.candidate_key,
                        score=max(score, lexical_floor),
                        payload=payload,
                        coverage_status=resp.coverage_status,
                        breakdown={
                            **dict(ranked.breakdown),
                            "reader_score": ranked.score,
                            "include_weight": weight,
                            "lexical_coverage_floor": lexical_floor,
                        },
                    )
                )
            best_relevance = resp.meta.get("best_relevance")
            coverage.append(
                CoverageReport(
                    include=inc,
                    status=resp.coverage_status,
                    candidate_pool=int(resp.meta.get("candidate_pool", 0))
                    if isinstance(resp.meta.get("candidate_pool"), int)
                    else 0,
                    graph_view=self.view_by_include.get(inc),
                    page_status=page_status
                    if isinstance(page_status := resp.meta.get("page_status"), str)
                    else None,
                    # Only a family that measured it reports it; anything else
                    # stays None and is judged on coverage alone.
                    best_relevance=float(best_relevance)
                    if isinstance(best_relevance, (int, float))
                    and not isinstance(best_relevance, bool)
                    else None,
                )
            )

        # A lexical floor can tie the best result from project memory but not
        # pass it, so a document match never evicts the top decision or bug.
        memory_best = max(
            (
                item.breakdown["reader_score"] * item.breakdown["include_weight"]
                for item in items
                if item.include != "resources"
            ),
            default=None,
        )
        if memory_best is not None:
            items = [_cap_lexical_floor(item, memory_best) for item in items]
        # On a tie, project memory goes ahead of a passage the floor lifted;
        # remaining ties break on family and key, not reader completion order.
        items.sort(
            key=lambda i: (-i.score, _floor_lifted(i), i.include, i.candidate_key)
        )

        return AgentEnvelope(
            pot_id=pot_id,
            intent=intent,
            items=tuple(items),
            coverage=tuple(coverage),
            unsupported_includes=tuple(unsupported_raw),
            overall_confidence=derive_overall_confidence(coverage=coverage),
            as_of=as_of,
            metadata={
                **dict(metadata or {}),
                **({"readers": reader_metadata} if reader_metadata else {}),
            },
        )


def envelope_to_dict(envelope: AgentEnvelope) -> dict[str, object]:
    """Serialise the canonical envelope to a JSON-shaped dict.

    Used by the HTTP boundary to send the envelope on the wire; ``intent``
    and ``include`` are already canonical strings.
    """
    return envelope.to_dict()


__all__ = [
    "INCLUDE_RANK_WEIGHT",
    "EnvelopeBuilder",
    "IncludeResult",
    "envelope_to_dict",
    "include_rank_weight",
    "UnsupportedInclude",
]
