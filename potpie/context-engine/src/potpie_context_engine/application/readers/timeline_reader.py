"""TimelineReader (UC3 / P9).

Inputs: scope + window. Logic: surface :Activity entities that touched
the scope inside the window, ranked by recency + scope-overlap. Uses
``MENTIONS`` provenance (F4) so PR / ticket / deploy / alert activities
all converge: any activity whose body mentioned the scope service has
an outgoing MENTIONS edge linking it back.

This reader is the F4 reader: prior to MENTIONS, an Activity bound to
``person:alice`` (via ``PERFORMED``) was invisible to a "what
activities touched service:auth-svc this week?" query. With MENTIONS,
the activity → service link is queryable.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping

from potpie_context_engine.core.repository_identity import (
    github_repository_entity,
    github_scope_name,
)
from potpie_context_engine.application.readers._common import (
    claim_ended_at,
    EXCLUDE_KNOWLEDGE_SUBGRAPH,
    ReadRequest,
    ReadResponse,
    claim_corroboration,
    claim_payload,
    claim_semantic_similarity,
    coverage_status_from_count,
    dedupe_claim_rows,
    graph_read_scope,
    rank_candidates,
    relative_relevance_floor,
    row_in_anchor_set,
    row_matches_query,
    scope_ref_matches,
)
from potpie_context_engine.core.ports.claim_query import (
    ClaimQueryFilter,
    ClaimQueryPort,
    ClaimRow,
    entity_properties_many,
)
from potpie_context_engine.domain.ranking import Candidate, RankingService, truncate
from potpie_context_engine.application.search_identity import (
    canonical_identity_conflicts,
    exact_identity,
    exact_text_needles,
    record_identity_matches,
)


_TIMELINE_PREDICATES: tuple[str, ...] = (
    "MENTIONS",
    "TOUCHED",
    "PERFORMED",
    "AUTHORED",
)


@dataclass(slots=True)
class TimelineReader:
    claim_query: ClaimQueryPort
    ranker: RankingService
    family: str = "timeline"

    def read(self, req: ReadRequest) -> ReadResponse:
        scope_filters = _timeline_scope_filters(req.scope)
        anchor_keys = _timeline_anchor_keys(scope_filters)
        window_after, window_before = _resolve_window(req)

        rows = self._activities_for_scope(
            req=req,
            scope_filters=scope_filters,
            window_after=window_after,
            window_before=window_before,
        )

        grouped_rows = _dedupe_activity_rows(
            rows,
            anchor_keys=anchor_keys,
            now=req.as_of or datetime.now(timezone.utc),
        )

        candidates: list[Candidate] = []
        for row, corroboration in grouped_rows:
            if req.timeline_verb_classes:
                kind = row.properties.get("verb_class")
                if (
                    not isinstance(kind, str)
                    or kind.lower() not in req.timeline_verb_classes
                ):
                    continue
            event_time = _event_datetime(row)
            overlap = (
                1.0
                if (not scope_filters) or row_in_anchor_set(row, anchor_keys)
                else 0.8
            )
            candidates.append(
                Candidate(
                    candidate_key=_activity_key(row),
                    payload=_payload_from_row(row),
                    strength=row.evidence_strength,
                    valid_at=event_time,
                    scope_overlap=overlap,
                    corroboration_count=corroboration,
                    semantic_similarity=claim_semantic_similarity(row),
                    invalid_at=claim_ended_at(row),
                    confidence=row.confidence,
                )
            )

        # Time-skewed: timeline reads prefer 'fresh' by default if no
        # override is set, so the ranker's recency factor dominates.
        if req.freshness_preference == "balanced" and not req.query:
            req = dataclasses.replace(req, freshness_preference="fresh")

        newest_first = req.timeline_verb_classes is not None and not req.query
        ranking_request = dataclasses.replace(req, max_items=0) if newest_first else req
        ranked = rank_candidates(
            service=self.ranker, candidates=candidates, req=ranking_request
        )
        if newest_first:
            undated = datetime.min.replace(tzinfo=timezone.utc)
            ranked.sort(
                key=lambda item: item.candidate.valid_at or undated, reverse=True
            )
            ranked = truncate(ranked, max_items=req.max_items)
        return ReadResponse(
            family=self.family,
            items=tuple(ranked),
            coverage_status=coverage_status_from_count(
                found=len(ranked), requested=req.max_items
            ),
            meta={
                "ranking_omitted": max(0, len(candidates) - len(ranked)),
                "candidate_pool_unit": "claims",
                "anchor_keys": list(anchor_keys),
                "scope_filters": dict(scope_filters),
                "window_after": window_after.isoformat() if window_after else None,
                "window_before": window_before.isoformat() if window_before else None,
                "candidate_pool": len(rows),
                "activity_pool": len(grouped_rows),
            },
        )

    def _activities_for_scope(
        self,
        *,
        req: ReadRequest,
        scope_filters: Mapping[str, str],
        window_after: datetime | None,
        window_before: datetime | None,
    ) -> list[ClaimRow]:
        if (
            req.timeline_verb_classes is not None
            and window_after is not None
            and window_before is not None
            and window_after > window_before
        ):
            return []
        anchor_keys = tuple(_timeline_anchor_keys(scope_filters))
        identity = exact_identity(req.query)
        # HTTP timelines apply the limit after hydrating and filtering events.
        # Claim order and claim timestamps can differ from source event order.
        query_limit = (
            None
            if identity or req.timeline_verb_classes is not None
            else max(req.max_items * 20, 200)
        )
        # An identifier is a lookup key, not prose for the ANN.
        fetch_req = dataclasses.replace(req, query=None) if identity else req

        if anchor_keys:
            # Push repo/service scope into the claim query so scoped reads are
            # not truncated by unrelated timeline edges in large pots.
            rows = _fetch_anchor_scoped_rows(
                self.claim_query,
                req=fetch_req,
                anchor_keys=anchor_keys,
                limit=query_limit,
                exact_text_in=exact_text_needles(identity) if identity else (),
            )
        elif scope_filters:
            # Path-only scope cannot be indexed as a simple anchor key; fetch
            # provenance edges and post-filter activity groups by path overlap.
            rows = dedupe_claim_rows(
                self.claim_query.find_claims(
                    ClaimQueryFilter(
                        pot_id=fetch_req.pot_id,
                        predicate_in=("MENTIONS", "TOUCHED"),
                        include_invalidated=fetch_req.include_invalidated,
                        as_of=fetch_req.as_of,
                        source_ref_in=fetch_req.source_refs,
                        subgraph_not_in=EXCLUDE_KNOWLEDGE_SUBGRAPH,
                        limit=query_limit,
                        fact_query=fetch_req.query,
                        exact_text_in=exact_text_needles(identity) if identity else (),
                    )
                )
            )
        else:
            rows = dedupe_claim_rows(
                self.claim_query.find_claims(
                    ClaimQueryFilter(
                        pot_id=fetch_req.pot_id,
                        predicate_in=_TIMELINE_PREDICATES,
                        include_invalidated=fetch_req.include_invalidated,
                        as_of=fetch_req.as_of,
                        source_ref_in=fetch_req.source_refs,
                        subgraph_not_in=EXCLUDE_KNOWLEDGE_SUBGRAPH,
                        # Timeline windows are source-event windows. Older rows may
                        # have occurred_at only in properties with valid_at set to
                        # ingestion time, so filter after hydration with
                        # _event_datetime().
                        limit=query_limit,
                        fact_query=fetch_req.query,
                        exact_text_in=exact_text_needles(identity) if identity else (),
                    )
                )
            )

        if (scope_filters or req.source_refs) and rows:
            rows = _expand_activity_group_edges(
                self.claim_query,
                req=req,
                seed_rows=rows,
            )

        if identity:
            # An Activity whose own key names another record of this kind is
            # rejected below whatever its edges say. Dropping all of its edges
            # here saves reading its properties. An Activity with an opaque
            # key keeps every edge: any of them may carry its event time.
            conflicts: dict[str, bool] = {}
            kept = []
            for row in rows:
                key = _activity_key(row)
                if key not in conflicts:
                    conflicts[key] = canonical_identity_conflicts(identity, key)
                if not conflicts[key]:
                    kept.append(row)
            rows = kept

        rows = _stamp_activity_event_times(
            rows, claim_query=self.claim_query, pot_id=req.pot_id
        )
        rows = _filter_window(
            rows,
            window_after=window_after,
            window_before=window_before,
        )
        if identity:
            rows = [
                row
                for row in rows
                if record_identity_matches(
                    identity,
                    canonical_key=_activity_key(row),
                    explicit_identity=(row.source_ref, row.source_refs, row.properties),
                )
            ]
        elif req.query:
            # Pool-relative, not ``req.query_threshold``. Its former shared
            # default was an absolute 0.70 that no measured similarity in a real pot
            # reaches (see ``relative_relevance_floor``), and a task sentence
            # never clears the lexical path either — every token has to be in
            # the row. So through ``resolve`` / ``search``, where the query is
            # the task text, this family answered ``candidate_pool 0`` for
            # every pot that had activities. ``docs`` made the same call.
            rows = _filter_query_activity_groups(
                rows, query=req.query, threshold=relative_relevance_floor(rows)
            )
        if scope_filters:
            rows = _filter_activity_groups(rows, scope_filters=scope_filters)
        return rows


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _resolve_window(req: ReadRequest) -> tuple[datetime | None, datetime | None]:
    until = req.until
    since = req.since
    if since and until:
        return since, until
    if since:
        return since, until
    if until and not since:
        # Caller asked only for "before this"; pass through.
        return None, until
    return None, None


def _timeline_scope_filters(scope: Mapping[str, Any]) -> dict[str, str]:
    normalized = graph_read_scope(scope)
    return {
        key: value
        for key, value in normalized.items()
        if key in {"repo", "service", "path", "file_path"}
    }


def _fetch_anchor_scoped_rows(
    claim_query: ClaimQueryPort,
    *,
    req: ReadRequest,
    anchor_keys: tuple[str, ...],
    limit: int | None,
    exact_text_in: tuple[str, ...] = (),
) -> list[ClaimRow]:
    """Fetch timeline edges tied to repo/service anchors via the graph index."""
    common = {
        "pot_id": req.pot_id,
        "include_invalidated": req.include_invalidated,
        "as_of": req.as_of,
        "source_ref_in": req.source_refs,
        "subgraph_not_in": EXCLUDE_KNOWLEDGE_SUBGRAPH,
        "limit": limit,
        "fact_query": req.query,
        "exact_text_in": exact_text_in,
    }
    mentioning = claim_query.find_claims(
        ClaimQueryFilter(
            predicate_in=("MENTIONS", "TOUCHED"),
            object_key_in=anchor_keys,
            **common,
        )
    )
    authored = claim_query.find_claims(
        ClaimQueryFilter(
            predicate_in=("PERFORMED", "AUTHORED"),
            subject_key_in=anchor_keys,
            **common,
        )
    )
    return dedupe_claim_rows((*mentioning, *authored))


def _expand_activity_group_edges(
    claim_query: ClaimQueryPort,
    *,
    req: ReadRequest,
    seed_rows: Iterable[ClaimRow],
) -> list[ClaimRow]:
    """Hydrate all timeline edges for activities matched by anchor-scoped seeds."""
    activity_keys = tuple({_activity_key(row) for row in seed_rows})
    if not activity_keys:
        return []
    common = {
        "pot_id": req.pot_id,
        "include_invalidated": req.include_invalidated,
        "as_of": req.as_of,
        # Source refs select the seed edge. Hydration then needs every edge for
        # that Activity so its event time is independent of the selected route.
        "source_ref_in": (),
        "subgraph_not_in": EXCLUDE_KNOWLEDGE_SUBGRAPH,
        # The scoped/source/query filters selected the seed Activities. Full
        # group hydration must not reapply text ranking or truncate their
        # linkage edges, because those edges carry scope and legacy event data.
        "limit": None,
        "fact_query": None,
    }
    as_subject = claim_query.find_claims(
        ClaimQueryFilter(
            predicate_in=_TIMELINE_PREDICATES,
            subject_key_in=activity_keys,
            **common,
        )
    )
    as_object = claim_query.find_claims(
        ClaimQueryFilter(
            predicate_in=("PERFORMED", "AUTHORED"),
            object_key_in=activity_keys,
            **common,
        )
    )
    return dedupe_claim_rows((*as_subject, *as_object))


def _timeline_anchor_keys(scope: Mapping[str, str]) -> list[str]:
    keys: list[str] = []
    repo = scope.get("repo")
    if repo:
        keys.append(repo if repo.startswith("repo:") else f"repo:{repo}")
        if full_name := github_scope_name(repo):
            keys.append(github_repository_entity(full_name))
    service = scope.get("service")
    if service:
        keys.append(service if service.startswith("service:") else f"service:{service}")
    return keys


def _filter_activity_groups(
    rows: Iterable[ClaimRow], *, scope_filters: Mapping[str, str]
) -> list[ClaimRow]:
    grouped: dict[str, list[ClaimRow]] = {}
    order: list[str] = []
    for row in rows:
        activity_key = _activity_key(row)
        if activity_key not in grouped:
            order.append(activity_key)
        grouped.setdefault(activity_key, []).append(row)

    out: list[ClaimRow] = []
    for activity_key in order:
        group = grouped[activity_key]
        if _activity_group_matches_scope(group, scope_filters=scope_filters):
            out.extend(group)
    return out


def _filter_query_activity_groups(
    rows: Iterable[ClaimRow], *, query: str, threshold: float
) -> list[ClaimRow]:
    grouped, order = _group_activity_rows(rows)
    out: list[ClaimRow] = []
    for activity_key in order:
        group = grouped[activity_key]
        if any(row_matches_query(row, query, threshold=threshold) for row in group):
            out.extend(group)
    return out


def _group_activity_rows(
    rows: Iterable[ClaimRow],
) -> tuple[dict[str, list[ClaimRow]], list[str]]:
    grouped: dict[str, list[ClaimRow]] = {}
    order: list[str] = []
    for row in rows:
        activity_key = _activity_key(row)
        if activity_key not in grouped:
            order.append(activity_key)
        grouped.setdefault(activity_key, []).append(row)
    return grouped, order


def _activity_group_matches_scope(
    rows: Iterable[ClaimRow], *, scope_filters: Mapping[str, str]
) -> bool:
    scoped_edges = [
        row for row in rows if row.predicate.upper() in _TIMELINE_PREDICATES
    ]
    for key in _scope_filter_keys(scope_filters):
        if not any(scope_ref_matches(row, scope_filters, key) for row in scoped_edges):
            return False
    return True


def _scope_filter_keys(scope_filters: Mapping[str, str]) -> tuple[str, ...]:
    keys: list[str] = []
    for key in ("repo", "service"):
        if key in scope_filters:
            keys.append(key)
    if "file_path" in scope_filters or "path" in scope_filters:
        keys.append("file_path" if "file_path" in scope_filters else "path")
    return tuple(keys)


def _payload_from_row(row: ClaimRow) -> dict[str, Any]:
    extras = dict(row.properties or {})
    occurred_at = _event_time_iso(row)
    return claim_payload(
        row,
        extra={
            # For every timeline predicate (TOUCHED / PERFORMED / MENTIONS) the
            # Activity is an endpoint. The event kind rides in the claim's extras
            # as ``verb_class``.
            "activity_key": _activity_key(row),
            "occurred_at": occurred_at,
            "properties": extras,
            "verb_class": extras.get("verb_class"),
        },
    )


def _filter_window(
    rows: Iterable[ClaimRow],
    *,
    window_after: datetime | None,
    window_before: datetime | None,
) -> list[ClaimRow]:
    out: list[ClaimRow] = []
    for row in rows:
        event_time = _event_datetime(row)
        if window_after is not None and (
            event_time is None or event_time < window_after
        ):
            continue
        if (
            window_before is not None
            and event_time is not None
            and event_time > window_before
        ):
            continue
        if event_time is not None and event_time != row.valid_at:
            row = dataclasses.replace(row, valid_at=event_time)
        out.append(row)
    return out


def _stamp_activity_event_times(
    rows: Iterable[ClaimRow], *, claim_query: ClaimQueryPort, pot_id: str
) -> list[ClaimRow]:
    """Give every linkage edge the Activity's explicit source event time.

    Legacy graphs may have ``occurred_at`` on only one edge while later repo or
    service links carry ingestion time in ``valid_at``.  Normalizing the group
    before window filtering keeps route selection from changing the event date.
    """
    grouped, order = _group_activity_rows(rows)
    activity_props = entity_properties_many(
        claim_query, pot_id=pot_id, entity_keys=order
    )
    out: list[ClaimRow] = []
    for activity_key in order:
        group = grouped[activity_key]
        node_event = _parse_event_datetime(
            (activity_props.get(activity_key) or {}).get("occurred_at")
        )
        explicit = [
            parsed
            for row in group
            if (parsed := _explicit_event_datetime(row)) is not None
        ]
        event_time = node_event or (min(explicit) if explicit else None)
        for row in group:
            if event_time is None:
                out.append(row)
                continue
            props = dict(row.properties or {})
            props["occurred_at"] = event_time.isoformat()
            out.append(dataclasses.replace(row, properties=props))
    return out


def _dedupe_activity_rows(
    rows: Iterable[ClaimRow], *, anchor_keys: Iterable[str], now: datetime
) -> list[tuple[ClaimRow, int]]:
    """Collapse multiple timeline edges for the same Activity to one event row.

    Each event row comes with the corroboration of its representative edge:
    the payload lists every edge's sources, but sources of sibling edges do
    not independently back the representative's claim.
    """
    anchors = set(anchor_keys)
    grouped: dict[str, list[ClaimRow]] = {}
    order: list[str] = []
    for row in rows:
        activity_key = _activity_key(row)
        if activity_key not in grouped:
            order.append(activity_key)
        grouped.setdefault(activity_key, []).append(row)

    return [
        _representative_activity_row(grouped[key], anchors=anchors, now=now)
        for key in order
    ]


def _representative_activity_row(
    rows: list[ClaimRow], *, anchors: set[str], now: datetime
) -> tuple[ClaimRow, int]:
    reference = _aware(now)

    def sort_key(row: ClaimRow) -> tuple[int, int, int, float, float]:
        # A row still current at the read's reference time represents the
        # activity before one that had already ended by then.
        ended_at = claim_ended_at(row)
        live = 1 if ended_at is None or _aware(ended_at) > reference else 0
        predicate = row.predicate.upper()
        direct_anchor = 1 if (not anchors or row_in_anchor_set(row, anchors)) else 0
        predicate_priority = {
            "TOUCHED": 3,
            "MENTIONS": 2,
            "PERFORMED": 1,
            "AUTHORED": 1,
        }.get(predicate, 0)
        similarity = claim_semantic_similarity(row) or 0.0
        event_time = _event_datetime(row)
        event_ts = event_time.timestamp() if event_time else 0.0
        return (live, direct_anchor, predicate_priority, similarity, event_ts)

    representative = max(rows, key=sort_key)
    corroboration = claim_corroboration(representative)
    if len(rows) <= 1:
        return representative, corroboration

    related_edges: list[dict[str, Any]] = []
    source_refs: list[str] = []
    seen_source_refs: set[str] = set()
    for row in rows:
        for ref in row.source_refs:
            if ref not in seen_source_refs:
                seen_source_refs.add(ref)
                source_refs.append(ref)
        related_edges.append(
            {
                "predicate": row.predicate,
                "subject_key": row.subject_key,
                "object_key": row.object_key,
                "claim_key": row.claim_key,
            }
        )

    props = dict(representative.properties or {})
    props["activity_edge_count"] = len(rows)
    props["related_event_edges"] = related_edges
    if source_refs:
        return dataclasses.replace(
            representative, properties=props, source_refs=tuple(source_refs)
        ), corroboration
    return dataclasses.replace(representative, properties=props), corroboration


def _aware(value: datetime) -> datetime:
    return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)


def _event_datetime(row: ClaimRow) -> datetime | None:
    return _explicit_event_datetime(row) or _parse_event_datetime(row.valid_at)


def _explicit_event_datetime(row: ClaimRow) -> datetime | None:
    return _parse_event_datetime(row.properties.get("occurred_at"))


def _parse_event_datetime(raw: Any) -> datetime | None:
    if isinstance(raw, datetime):
        parsed = raw
    elif isinstance(raw, str) and raw.strip():
        try:
            parsed = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
        except ValueError:
            return None
    else:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _event_time_iso(row: ClaimRow) -> str | None:
    event_time = _event_datetime(row)
    return event_time.isoformat() if event_time else None


def _activity_key(row: ClaimRow) -> str:
    predicate = row.predicate.upper()
    if predicate in {"PERFORMED", "AUTHORED"}:
        return row.object_key
    return row.subject_key


__all__ = ["TimelineReader"]
