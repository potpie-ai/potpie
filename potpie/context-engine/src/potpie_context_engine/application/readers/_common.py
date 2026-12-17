"""Shared scaffolding for the P9 use-case readers."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
import re
from typing import Any

from potpie_context_engine.application.search_identity import (
    mentioned_identities,
    payload_identity_matches,
)
from potpie_context_engine.core.repository_identity import github_scope_name
from potpie_context_engine.core.ports.claim_query import ClaimRow
from potpie_context_engine.core.ports.resource_store import RESOURCE_URI_PREFIX
from potpie_context_engine.core.search_profile import search_span
from potpie_context_engine.core.source_references import evidence_review_fields
from potpie_context_engine.domain.ranking import (
    Candidate,
    RankedItem,
    RankingService,
    TaskContext,
)


# Resource-store section claims live under the knowledge subgraph. Non-docs
# readers exclude it so a document corpus cannot crowd ANN recall for project
# memory (resources P9). DocsReader does not use this — that is its home.
KNOWLEDGE_SUBGRAPH = "knowledge"
EXCLUDE_KNOWLEDGE_SUBGRAPH: tuple[str, ...] = (KNOWLEDGE_SUBGRAPH,)


@dataclass(frozen=True, slots=True)
class ReadRequest:
    """Reader input — keeps callers from depending on the global query model."""

    pot_id: str
    scope: Mapping[str, Any] = field(default_factory=dict)
    query: str | None = None
    intent: str | None = None
    as_of: datetime | None = None
    since: datetime | None = None
    until: datetime | None = None
    max_items: int = 12
    detail: str = "compact"
    freshness_preference: str = "balanced"
    include_invalidated: bool = False
    source_refs: tuple[str, ...] = ()
    query_threshold: float | None = None
    # Traverse-axis controls (Query Surface). Only the neighborhood reader uses
    # these; other readers ignore them.
    depth: int | None = None
    direction: str | None = None  # "out" | "in" | "both"
    # Local checkouts the ``code`` family may read, chosen by the host.
    code_roots: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ReadResponse:
    """Reader output — a ranked list plus per-reader meta."""

    family: str
    items: tuple[RankedItem, ...]
    coverage_status: str
    meta: Mapping[str, Any] = field(default_factory=dict)


def make_task_context(req: ReadRequest) -> TaskContext:
    return TaskContext(
        pot_id=req.pot_id,
        scope=req.scope,
        intent=req.intent,
        freshness_preference=req.freshness_preference,
        now=req.as_of,
        # Carrying the query selects the ranker's relevance-led weight profile.
        query=req.query,
    )


def coverage_status_from_count(*, found: int, requested: int) -> str:
    """Translate hit-counts into the F5 coverage label.

    - ``empty``: nothing returned at all.
    - ``sparse``: > 0 but < 50% of the request.
    - ``partial``: ≥ 50% and < 100% of the request.
    - ``complete``: ≥ requested.
    """
    if found <= 0:
        return "empty"
    if requested <= 0:
        return "complete"
    ratio = found / requested
    if ratio >= 1.0:
        return "complete"
    if ratio >= 0.5:
        return "partial"
    return "sparse"


def rank_candidates(
    *, service: RankingService, candidates: Iterable[Candidate], req: ReadRequest
) -> list[RankedItem]:
    ctx = make_task_context(req)
    with search_span("rank"):
        ranked = service.rank(candidates, ctx)
    named = mentioned_identities(req.query)
    if named:
        # Keep records the query names (ENG-123 in a sentence) ahead of the
        # cut below; sorting is stable, so everything else keeps its order.
        ranked.sort(
            key=lambda item: (
                not any(
                    payload_identity_matches(
                        identity, item.candidate.payload, item.candidate.candidate_key
                    )
                    for identity in named
                )
            )
        )
    if req.max_items > 0:
        ranked = ranked[: req.max_items]
    return ranked


def claim_candidate_key(row: ClaimRow) -> str:
    return row.claim_key or f"{row.predicate}:{row.subject_key}:{row.object_key}"


def dedupe_claim_rows(rows: Iterable[ClaimRow]) -> list[ClaimRow]:
    """Preserve first occurrence of duplicate backend claim rows."""
    seen: set[tuple[Any, ...]] = set()
    out: list[ClaimRow] = []
    for row in rows:
        key = _claim_row_dedupe_key(row)
        if key in seen:
            continue
        seen.add(key)
        out.append(row)
    return out


def _source_identity(ref: str) -> str:
    ref = ref.strip()
    if ref.startswith(RESOURCE_URI_PREFIX):
        return RESOURCE_URI_PREFIX + ref[len(RESOURCE_URI_PREFIX) :].split("/", 1)[0]
    return ref


def claim_ended_at(row: ClaimRow) -> datetime | None:
    """When the claim stopped being current: invalidated or expired, earliest."""
    ends = [end for end in (row.invalid_at, row.valid_until) if end is not None]
    if not ends:
        return None
    return min(
        ends, key=lambda end: end if end.tzinfo else end.replace(tzinfo=timezone.utc)
    )


def _claim_row_dedupe_key(row: ClaimRow) -> tuple[Any, ...]:
    if row.claim_key:
        return ("claim", row.claim_key)
    source_refs = row.source_refs
    if not source_refs and row.source_ref:
        source_refs = (row.source_ref,)
    return (
        "triple",
        row.predicate.upper(),
        row.subject_key,
        row.object_key,
        tuple(sorted(source_refs)),
    )


def claim_corroboration(row: ClaimRow) -> int:
    """How many distinct sources back this claim (at least one).

    Chunks of one imported document (``potpie://res/<doc>/...``) count as one
    source: they are parts of the same document, not independent witnesses.
    """
    refs = {
        _source_identity(ref)
        for ref in (*row.source_refs, row.source_ref)
        if isinstance(ref, str) and ref.strip()
    }
    count = row.properties.get("corroboration_count")
    stored = count if isinstance(count, int) and not isinstance(count, bool) else 0
    return max(len(refs), stored, 1)


def claim_semantic_similarity(row: ClaimRow) -> float | None:
    """Backend-stamped query similarity, when the read carried a ``fact_query``.

    Returns ``None`` when the backend did not stamp a score so the ranker
    falls back to its neutral default instead of a fabricated value.
    """
    sim = row.properties.get("semantic_similarity")
    if isinstance(sim, bool):
        return None
    if isinstance(sim, (int, float)):
        return float(sim)
    return None


def claim_environment(row: ClaimRow) -> str | None:
    env = row.environment
    if isinstance(env, str) and env.strip():
        return env.strip().lower()
    return None


def claim_payload(
    row: ClaimRow,
    *,
    environment: str | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "predicate": row.predicate,
        "subject_key": row.subject_key,
        "object_key": row.object_key,
        "claim_key": row.claim_key,
        "subgraph": row.subgraph,
        "truth": row.truth,
        "description": row.description,
        "fact": row.fact,
        "environment": (
            environment if environment is not None else claim_environment(row)
        ),
        "source_refs": list(
            row.source_refs or ((row.source_ref,) if row.source_ref else ())
        ),
        "source_system": row.source_system,
        "valid_at": row.valid_at.isoformat() if row.valid_at else None,
        "valid_until": row.valid_until.isoformat() if row.valid_until else None,
        "observed_at": row.observed_at.isoformat() if row.observed_at else None,
        "evidence_strength": row.evidence_strength,
    }
    if extra:
        payload.update(extra)
    payload.update(evidence_review_fields(row.properties))
    if row.properties.get("similarity_mode") == "lexical":
        payload["similarity_mode"] = "lexical"
    return payload


def service_anchor_keys(
    scope: Mapping[str, Any],
    *,
    include_anchor_entity_key: bool = False,
) -> list[str]:
    return scoped_entity_keys(
        scope,
        prefixes=("service",),
        include_anchor_entity_key=include_anchor_entity_key,
    )


def scoped_entity_keys(
    scope: Mapping[str, Any],
    *,
    prefixes: Iterable[str],
    include_anchor_entity_key: bool = False,
) -> list[str]:
    keys: list[str] = []
    for prefix in prefixes:
        values = scope.get(f"{prefix}s") or scope.get(prefix)
        if isinstance(values, str):
            values = (values,)
        elif not isinstance(values, Iterable) or isinstance(values, Mapping):
            values = ()
        for value in values:
            if not (isinstance(value, str) and value.strip()):
                continue
            key = value.strip()
            keys.append(key if ":" in key else f"{prefix}:{key.lower()}")
    if include_anchor_entity_key and not keys:
        anchor = scope.get("anchor_entity_key")
        if isinstance(anchor, str) and anchor.strip():
            keys.append(anchor.strip())
    return list(dict.fromkeys(keys))


def row_in_anchor_set(row: ClaimRow, anchor_keys: Iterable[str]) -> bool:
    anchors = set(anchor_keys)
    return row.subject_key in anchors or row.object_key in anchors


_PATH_SCOPE_KEYS = ("file_path", "path")
# The graph-read default for an explicit ``--query`` when the caller names no
# threshold. It is a filter knob, not a calibrated relevance: claim similarity
# comes from the backend's embedder, whose scale is that model's own, so a
# caller who knows their embedder passes ``--query-threshold``. Calibrated
# relevance (bands, blending) is gated on
# ``core.ports.resource_index.CALIBRATED_EMBEDDING_MODELS`` instead.
QUERY_SIMILARITY_THRESHOLD = 0.70

# Keep a row only while it scores at least this fraction of the pool's best
# match. 0.5 was chosen against the measured corpus: it keeps every hit an
# adversarial verifier judged correct, and drops the flat tail that made a
# 12-hit result set span 0.02 of final score. Being relative to the pool's own
# best, it holds whatever scale the embedder produces.
RELEVANCE_FLOOR_FRACTION = 0.5
# Absolute floor for a pool where nothing matched at all.
RELEVANCE_FLOOR_MINIMUM = 0.05


def graph_read_scope(scope: Mapping[str, Any]) -> dict[str, str]:
    """Normalize scope keys used as hard filters by graph-read readers."""
    out: dict[str, str] = {}
    for key in (
        "repo",
        "service",
        "file_path",
        "path",
        "language",
        "framework",
        "audience",
        "environment",
    ):
        value = scope.get(key) or scope.get(f"{key}s")
        if isinstance(value, Iterable) and not isinstance(value, (str, Mapping)):
            value = next(
                (item for item in value if isinstance(item, str) and item.strip()),
                None,
            )
        if isinstance(value, str) and value.strip():
            out[key] = value.strip().lower()
    return out


def scope_ref_matches(row: ClaimRow, scope: Mapping[str, str], key: str) -> bool:
    """Whether either endpoint of a claim row matches one requested scope key."""
    if key == "repo":
        # URL-style scopes from older clients still identify a canonical GitHub PR exactly.
        github = github_scope_name(scope["repo"])
        if github and any(
            re.fullmatch(
                r"activity:github:pr:" + re.escape(github) + r":[0-9]+",
                endpoint.lower(),
            )
            for endpoint in _endpoints(row)
        ):
            return True
        return any(
            _repo_key_matches(endpoint, scope["repo"]) for endpoint in _endpoints(row)
        )
    if key == "service":
        return any(
            _scope_entity_key_matches(endpoint, scope["service"], prefix="service")
            for endpoint in _endpoints(row)
        )
    if key in _PATH_SCOPE_KEYS:
        requested = _scope_path(scope)
        return bool(requested) and any(
            _code_asset_key_matches_path(endpoint, requested)
            for endpoint in _endpoints(row)
        )
    return False


def code_scope_conflicts(
    requested_scope: Mapping[str, str], rule_scope: Mapping[str, Any]
) -> bool:
    """True when a stored rule scope cannot apply to the requested task scope."""
    requested = dict(requested_scope)
    rule = {
        str(k): v.strip().lower()
        for k, v in rule_scope.items()
        if isinstance(v, str) and v.strip()
    }
    for key in ("language", "framework", "audience", "environment"):
        if key in requested and key in rule and requested[key] != rule[key]:
            return True
    if (
        "repo" in requested
        and "repo" in rule
        and not _repo_values_match(requested["repo"], rule["repo"])
    ):
        return True
    if (
        "service" in requested
        and "service" in rule
        and not _service_values_match(requested["service"], rule["service"])
    ):
        return True
    requested_path = _scope_path(requested)
    rule_path = _scope_path(rule)
    if requested_path and rule_path and not _paths_overlap(rule_path, requested_path):
        return True
    return False


def relative_relevance_floor(
    rows: Iterable[ClaimRow],
    *,
    fraction: float = RELEVANCE_FLOOR_FRACTION,
    minimum: float = RELEVANCE_FLOOR_MINIMUM,
) -> float:
    """A relevance floor derived from the best match in this pool.

    Deliberately relative. Similarity here is
    ``1 - distance`` over the backend's ANN result, which is not a calibrated
    probability: measured against the resource corpus (MiniLM-L6-v2, three
    ingested documents) the *best* hit for a well-formed query lands at
    0.50-0.60, and anything at or past orthogonal clamps to exactly 0.0. So an
    absolute floor is unusable across corpora and embedders — in particular
    :data:`QUERY_SIMILARITY_THRESHOLD` (0.70), the historical shared default,
    is above every score that corpus can produce and would empty
    every read. What *is* stable is the shape: a real answer sits well clear of
    the tail behind it, so cutting at a fraction of the pool's best keeps the
    answer and drops the filler regardless of where the scale happens to sit.

    ``minimum`` exists for the pathological pool where nothing scored at all —
    a tail of exact 0.0 rows carries no evidence of relevance and must not be
    admitted just because the top of its own pool was also 0.0.
    """
    best = 0.0
    for row in rows:
        similarity = claim_semantic_similarity(row)
        if similarity is not None and similarity > best:
            best = similarity
    return max(best * fraction, minimum)


def keep_relevant_rows(rows: list[ClaimRow], req: ReadRequest) -> list[ClaimRow]:
    """Drop rows a query read only fetched because they were nearest.

    A vector query returns its k nearest rows however far away they are.
    With a query, a scored row stays only at or above the caller's
    ``query_threshold`` or, without one, :func:`relative_relevance_floor`. An
    unscored row (a neighbour fetched to explain a match, such as a bug's fix)
    stays only while it connects, directly or through other kept rows, to a
    scored row that stayed. Order is preserved.
    """
    if not (req.query and req.query.strip()):
        return rows
    floor = (
        req.query_threshold
        if req.query_threshold is not None
        else relative_relevance_floor(rows)
    )
    if not any(claim_semantic_similarity(row) is not None for row in rows):
        return rows
    keep = [
        (similarity := claim_semantic_similarity(row)) is not None
        and similarity >= floor
        for row in rows
    ]
    reached = {
        key
        for row, kept in zip(rows, keep)
        if kept
        for key in (row.subject_key, row.object_key)
    }
    changed = True
    while changed:
        changed = False
        for index, row in enumerate(rows):
            if keep[index] or claim_semantic_similarity(row) is not None:
                continue
            if row.subject_key in reached or row.object_key in reached:
                keep[index] = True
                reached.update((row.subject_key, row.object_key))
                changed = True
    return [row for row, kept in zip(rows, keep) if kept]


def best_similarity(rows: Iterable[ClaimRow]) -> float | None:
    """The highest query similarity in a pool, or ``None`` when none was scored."""
    scores = [
        similarity
        for row in rows
        if (similarity := claim_semantic_similarity(row)) is not None
    ]
    return max(scores) if scores else None


def coverage_status_for(
    *,
    items: Iterable[RankedItem],
    req: ReadRequest,
    match_mode: str | None = None,
) -> str:
    """Coverage label for a reader's final items.

    Without a query this is :func:`coverage_status_from_count`. With one,
    rows have already been cut to the relevant ones, so page fill says
    nothing: one exact match is the answer, and twelve rows near nothing are
    not. It is ``complete`` when a kept row matched the query by similarity
    (at the caller's ``query_threshold``, if set), ``sparse`` when rows came
    back but none was measured as a match.

    When the store scored by word overlap (``match_mode == "lexical"``), a
    match must also share a content word with the query: sharing only "the"
    earns a score but answers nothing, and a query of filler words alone
    never matches.
    """
    found = list(items)
    if not (req.query and req.query.strip()):
        return coverage_status_from_count(found=len(found), requested=req.max_items)
    if not found:
        return "empty"
    floor = (
        req.query_threshold
        if req.query_threshold is not None
        else RELEVANCE_FLOOR_MINIMUM
    )
    query_words = _content_words(req.query)

    def lexical(item: RankedItem) -> bool:
        # The store's configured mode, or the row's own scoring: a row scored
        # by word overlap after an embedder failure, or a text match added to
        # a vector page, is lexical whatever the store is set up for.
        return (
            match_mode == "lexical"
            or item.candidate.payload.get("similarity_mode") == "lexical"
        )

    matched = any(
        item.candidate.semantic_similarity is not None
        and item.candidate.semantic_similarity >= floor
        and (
            not lexical(item)
            or bool(
                query_words & _content_words(str(item.candidate.payload.get("fact")))
            )
        )
        for item in found
    )
    return "complete" if matched else "sparse"


# Closed-class words that carry no topic, the same set the resource index
# leaves out of its search terms.
_FILLER_WORDS = frozenset(
    """
    a an the this that these those
    i we you he she it they them us me my our your its their
    is am are was were be been being do does did doing done
    have has had having will would shall should can could may might must
    of in on at to from by for with without into onto over under about as
    and or but if then than so because while during before after
    what when where which who whom whose why how
    there here any some each every
    """.split()
)


def _content_words(text: str) -> set[str]:
    return {
        word
        for word in re.findall(r"\w+", text.casefold())
        if word not in _FILLER_WORDS
    }


def row_matches_query(
    row: ClaimRow,
    query: str | None,
    *,
    threshold: float | None = None,
    semantic_only: bool = False,
) -> bool:
    """Return whether a row is relevant enough for an explicit graph-read query."""
    clean_query = _clean_query(query)
    if clean_query is None:
        return True
    similarity = claim_semantic_similarity(row)
    if semantic_only:
        return similarity is not None and similarity >= (
            threshold if threshold is not None else QUERY_SIMILARITY_THRESHOLD
        )
    if _query_text_matches(row, clean_query):
        return True
    floor = QUERY_SIMILARITY_THRESHOLD if threshold is None else threshold
    return similarity is not None and similarity >= floor


def _endpoints(row: ClaimRow) -> tuple[str, str]:
    return row.subject_key, row.object_key


def _clean_query(query: str | None) -> str | None:
    if not isinstance(query, str):
        return None
    clean = query.strip().lower()
    return clean or None


def _query_text_matches(row: ClaimRow, query: str) -> bool:
    haystack = _query_haystack(row)
    if query in haystack:
        return True
    query_tokens = _query_tokens(query)
    if not query_tokens:
        return False
    haystack_tokens = set(_query_tokens(haystack))
    return all(token in haystack_tokens for token in query_tokens)


def _query_haystack(row: ClaimRow) -> str:
    parts: list[str] = [
        row.fact or "",
        row.description or "",
        row.subject_key,
        row.object_key,
        row.claim_key or "",
        row.source_ref or "",
        " ".join(row.source_refs),
    ]
    for key, value in row.properties.items():
        # Scoring metadata the store stamped, not authored text.
        if isinstance(value, str) and key != "similarity_mode":
            parts.append(value)
    return " ".join(part for part in parts if part).lower()


def _query_tokens(value: str) -> tuple[str, ...]:
    return tuple(
        token
        for token in re.findall(r"[a-z0-9_./:-]+", value.lower())
        if len(token) >= 3
    )


def _scope_entity_key_matches(endpoint: str, value: str, *, prefix: str) -> bool:
    expected = value if value.startswith(f"{prefix}:") else f"{prefix}:{value}"
    return endpoint.lower() == expected


def _repo_key_matches(endpoint: str, value: str) -> bool:
    expected = _repo_key_value(value)
    return endpoint.lower() == expected


def _repo_values_match(left: str, right: str) -> bool:
    return _repo_key_value(left) == _repo_key_value(right)


def _service_values_match(left: str, right: str) -> bool:
    return _service_key_value(left) == _service_key_value(right)


def _repo_key_value(value: str) -> str:
    clean = value.strip().lower()
    return clean if clean.startswith("repo:") else f"repo:{clean}"


def _service_key_value(value: str) -> str:
    clean = value.strip().lower()
    return clean if clean.startswith("service:") else f"service:{clean}"


def _code_asset_key_matches_path(endpoint: str, requested_path: str) -> bool:
    path = _path_from_code_asset_key(endpoint)
    return path is not None and _paths_overlap(path, requested_path)


def _path_from_code_asset_key(endpoint: str) -> str | None:
    if not endpoint.lower().startswith("code:"):
        return None
    # CodeAsset identity is code:<repo-or-service>:<path-or-symbol>. The
    # repo/service anchor may itself carry a key prefix.
    body = endpoint[5:]
    if body.lower().startswith("service:"):
        parts = body.split(":", 2)
        if len(parts) != 3:
            return None
        path = parts[2].strip().lower()
        return path or None
    if body.lower().startswith("repo:"):
        body = body[5:]
    if ":" not in body:
        return None
    _, path = body.split(":", 1)
    path = path.strip().lower()
    return path or None


def _scope_path(scope: Mapping[str, str]) -> str | None:
    value = scope.get("file_path") or scope.get("path")
    return _clean_path(value) if isinstance(value, str) else None


def _clean_path(value: str) -> str:
    return value.strip().lower().strip("/")


def _paths_overlap(left: str, right: str) -> bool:
    left_clean = _strip_glob(_clean_path(left))
    right_clean = _strip_glob(_clean_path(right))
    if not left_clean or not right_clean:
        return True
    return (
        left_clean == right_clean
        or left_clean.startswith(right_clean + "/")
        or right_clean.startswith(left_clean + "/")
    )


def _strip_glob(path: str) -> str:
    out = path.rstrip("/")
    for suffix in ("/**", "/*", "**", "*"):
        if out.endswith(suffix):
            out = out[: -len(suffix)].rstrip("/")
    return out


__all__ = [
    "EXCLUDE_KNOWLEDGE_SUBGRAPH",
    "KNOWLEDGE_SUBGRAPH",
    "ReadRequest",
    "ReadResponse",
    "claim_candidate_key",
    "claim_corroboration",
    "claim_ended_at",
    "claim_environment",
    "claim_payload",
    "claim_semantic_similarity",
    "code_scope_conflicts",
    "best_similarity",
    "coverage_status_for",
    "coverage_status_from_count",
    "dedupe_claim_rows",
    "graph_read_scope",
    "keep_relevant_rows",
    "make_task_context",
    "rank_candidates",
    "relative_relevance_floor",
    "row_in_anchor_set",
    "row_matches_query",
    "scope_ref_matches",
    "scoped_entity_keys",
    "service_anchor_keys",
]
