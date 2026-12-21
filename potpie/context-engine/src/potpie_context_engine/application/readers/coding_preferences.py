"""CodingPreferencesReader (UC1 / P9).

Inputs: task scope (language, framework, repo, service, file_path).
Logic: query claim edges with ``predicate='POLICY_APPLIES_TO'`` whose
``code_scope`` overlaps the task scope. Optional semantic similarity
hop via the claim-query port's ``fact_query`` for fuzzy task phrasing.
Output: ranked preferences via :class:`RankingService` with the
strength tier surfaced in each item's payload.

The reader is intentionally thin — scope intersection lives here
(use-case specific), but ranking is delegated to P7. Per the plan:
"each reader contains no logic specific to other readers."
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from potpie_context_engine.application.readers._common import (
    claim_ended_at,
    EXCLUDE_KNOWLEDGE_SUBGRAPH,
    ReadRequest,
    ReadResponse,
    claim_candidate_key,
    claim_corroboration,
    claim_payload,
    claim_semantic_similarity,
    code_scope_conflicts,
    coverage_status_from_count,
    dedupe_claim_rows,
    graph_read_scope,
    rank_candidates,
    relative_relevance_floor,
    row_matches_query,
    scope_values,
)
from potpie_context_engine.core.ports.claim_query import (
    ClaimQueryFilter,
    ClaimQueryPort,
    ClaimRow,
)
from potpie_context_engine.core.repository_identity import normalize_repo_ref
from potpie_context_engine.core.identity import IdentityError, _slugify
from potpie_context_engine.domain.ranking import Candidate, RankingService
from potpie_context_engine.domain.scope_match import (
    hierarchical_scope_overlap,
    path_contains,
)


@dataclass(slots=True)
class CodingPreferencesReader:
    """Reader for the coding-preferences use case."""

    claim_query: ClaimQueryPort
    ranker: RankingService
    family: str = "coding_preferences"
    predicate: str = "POLICY_APPLIES_TO"

    def read(self, req: ReadRequest) -> ReadResponse:
        all_rows = dedupe_claim_rows(
            self.claim_query.find_claims(
                ClaimQueryFilter(
                    pot_id=req.pot_id,
                    predicate_in=(self.predicate,),
                    include_invalidated=req.include_invalidated,
                    as_of=req.as_of,
                    source_ref_in=req.source_refs,
                    subgraph_not_in=EXCLUDE_KNOWLEDGE_SUBGRAPH,
                    # Applicability is a hard filter, so fetch the family before
                    # asking a vector backend for top-k semantic matches.
                    limit=None,
                )
            )
        )

        scope_keys = _normalise_scope_for_overlap(req.scope)
        hard_scope = graph_read_scope(req.scope)
        if "project" in scope_keys:
            hard_scope["project"] = scope_keys["project"]
        if "repo" in hard_scope:
            repos = tuple(
                normalize_repo_ref(repo) or ""
                for repo in scope_values(hard_scope["repo"])
            )
            hard_scope["repo"] = repos[0] if len(repos) == 1 else repos
        scoped_rows = [
            row
            for row in all_rows
            if _row_applies(row, hard_scope=hard_scope, scope_keys=scope_keys)
        ]
        rows = self._query_within_scope(req, scoped_rows)
        # Through resolve the query is the task sentence, which neither clears
        # the absolute 0.70 default nor contains every token of a rule. Floor
        # on the pool's own best match, as docs and timeline do, unless the
        # caller named a threshold.
        explicit_threshold = req.query_threshold is not None
        threshold = (
            req.query_threshold
            if explicit_threshold
            else relative_relevance_floor(rows)
        )
        candidates: list[Candidate] = []
        for row in rows:
            if not row_matches_query(
                row,
                req.query,
                threshold=threshold,
                semantic_only=explicit_threshold,
            ):
                continue
            rule_scope = _rule_scope(row)
            overlap = _scope_overlap(rule_scope, scope_keys)
            candidates.append(
                Candidate(
                    candidate_key=claim_candidate_key(row),
                    payload=_payload_from_row(row),
                    strength=row.evidence_strength,
                    valid_at=row.valid_at,
                    invalid_at=claim_ended_at(row),
                    confidence=row.confidence,
                    corroboration_count=claim_corroboration(row),
                    scope_overlap=overlap if scope_keys else None,
                    semantic_similarity=claim_semantic_similarity(row),
                )
            )

        ranked = rank_candidates(service=self.ranker, candidates=candidates, req=req)
        return ReadResponse(
            family=self.family,
            items=tuple(ranked),
            coverage_status=coverage_status_from_count(
                found=len(ranked), requested=req.max_items
            ),
            meta={
                "ranking_omitted": max(0, len(candidates) - len(ranked)),
                "candidate_pool_unit": "claims",
                "candidate_pool": len(all_rows),
                "scoped_candidate_pool": len(scoped_rows),
            },
        )

    def _query_within_scope(
        self, req: ReadRequest, scoped_rows: list[ClaimRow]
    ) -> list[ClaimRow]:
        if not req.query or not scoped_rows:
            return scoped_rows

        keyed = {row.claim_key: row for row in scoped_rows if row.claim_key}
        semantic_rows: list[ClaimRow] = []
        if keyed:
            semantic_rows = self.claim_query.find_claims(
                ClaimQueryFilter(
                    pot_id=req.pot_id,
                    predicate_in=(self.predicate,),
                    claim_key_in=tuple(keyed),
                    include_invalidated=req.include_invalidated,
                    as_of=req.as_of,
                    source_ref_in=req.source_refs,
                    subgraph_not_in=EXCLUDE_KNOWLEDGE_SUBGRAPH,
                    fact_query=req.query,
                    limit=max(req.max_items * 4, 16),
                )
            )

        return dedupe_claim_rows(semantic_rows)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _normalise_scope_for_overlap(scope: Mapping[str, Any]) -> dict[str, Any]:
    """Pick the scope keys preferences care about; lowercase + strip."""
    interesting = (
        "language",
        "framework",
        "project",
        "repo",
        "service",
        "file_path",
        "path",
        "symbol",
        "function_name",
        "audience",
        "environment",
    )
    out: dict[str, Any] = {}
    for key in interesting:
        val = scope.get(key) or scope.get(f"{key}s")
        raw = (val,) if isinstance(val, str) else val
        if not isinstance(raw, (list, tuple)):
            continue
        values = tuple(
            dict.fromkeys(
                _normalise_scope_value(key, item)
                for item in raw
                if isinstance(item, str) and item.strip()
            )
        )
        if values:
            out[key] = values[0] if len(values) == 1 else values
    return out


def _normalise_scope_value(key: str, value: str) -> str:
    normalized = value.strip().lower()
    if key == "repo":
        return normalize_repo_ref(normalized) or normalized
    if key == "project":
        return _slugify(normalized.removeprefix("project:"))
    if key == "service":
        return _slugify(normalized.removeprefix("service:"))
    if key in _PATH_KEYS:
        # A path saved with Windows separators names the same file.
        return normalized.replace("\\", "/")
    return normalized


def _scope_overlap(
    rule_scope: Mapping[str, Any] | None, task_scope: Mapping[str, Any]
) -> float:
    """Hierarchical task-scope ↔ rule-scope overlap in [0, 1] (R4).

    The rule's scope combines its canonical relation target with explicit
    refinements. Matching is by containment, not flat equality: a repo-wide
    rule applies to a file in that repo, and a ``src/payments/**`` rule applies
    to ``src/payments/client.py``. A rule with no scope is global (0.5).
    """
    if rule_scope is None:
        return 0.5 if not task_scope else 0.3
    if not rule_scope:
        return 0.5
    return hierarchical_scope_overlap(task_scope, rule_scope)


def _row_applies(
    row: ClaimRow,
    *,
    hard_scope: Mapping[str, Any],
    scope_keys: Mapping[str, Any],
) -> bool:
    if _scope_unreadable(row):
        # A saved scope we cannot read must not pass as global.
        return False
    try:
        rule_scope = _rule_scope(row)
    except IdentityError:
        # A service or project name with no key form, such as ``"!!!"``.
        return False
    if rule_scope and any(
        "\0" in value for value in rule_scope.values() if isinstance(value, str)
    ):
        # The saved scope contradicts the rule's own target, so no request
        # can satisfy both. Reject it outright: a containment check on the
        # joined value would still let a parent directory match.
        return False
    if _scope_conflicts(row, hard_scope, rule_scope=rule_scope):
        return False
    if hard_scope and rule_scope is None:
        # The relation is scoped, but neither its canonical target nor explicit
        # metadata says where. Treating it as global would guess applicability.
        return False
    # Checked even for an unscoped read: a rule whose saved scope cannot be
    # read scores 0 here instead of passing as global.
    return _scope_overlap(rule_scope, scope_keys) > 0.0


def _scope_conflicts(
    row: ClaimRow,
    task_scope: Mapping[str, Any],
    *,
    rule_scope: Mapping[str, Any] | None,
) -> bool:
    if not task_scope:
        return False
    if (
        rule_scope is not None
        and "project" in task_scope
        and "project" in rule_scope
        and not set(scope_values(task_scope["project"]))
        & set(scope_values(rule_scope["project"]))
    ):
        return True
    return rule_scope is not None and code_scope_conflicts(task_scope, rule_scope)


# ``[`` is not here: the matcher reads it literally, and real paths such as
# Next.js ``app/[id]/page.tsx`` contain it.
_GLOB_CHARS = frozenset("*?")
_PATH_KEYS = ("file_path", "path")

# Plural spellings a saved rule scope may use, read as their singular.
_PLURAL_SCOPE_KEYS = frozenset(
    {
        "repo",
        "service",
        "project",
        "path",
        "file_path",
        "language",
        "framework",
        "environment",
        "audience",
        "symbol",
    }
)


def _scope_unreadable(row: ClaimRow) -> bool:
    """Whether the rule's saved scope holds a value that is not text or a
    list of text. A name with no key form is caught by :func:`_row_applies`.
    """
    raw = row.properties.get("code_scope")
    if raw is None:
        return False
    if not isinstance(raw, Mapping):
        return True
    return any(
        not (
            value is None
            or isinstance(value, str)
            or (
                isinstance(value, (list, tuple))
                and all(isinstance(item, str) for item in value)
            )
        )
        for value in raw.values()
    )


def _rule_scope(row: ClaimRow) -> dict[str, Any] | None:
    """Return the rule's authoritative target plus explicit refinements.

    ``POLICY_APPLIES_TO`` already names the repository, service, or code asset
    governed by a rule.  ``code_scope`` adds dimensions such as language and
    environment; it is not a second, competing source of target identity.
    Contradictory duplicate metadata is left in the merged scope so normal
    conflict checking rejects it for either target rather than guessing.

    A list value (or plural key such as ``services``) applies to any of its
    values. Callers reject rows with unreadable values first
    (:func:`_scope_unreadable`), so every value here is text or a list of text.
    """
    target_scope = _scope_from_target(row.object_key)
    raw = row.properties.get("code_scope")
    raw_items = raw.items() if isinstance(raw, Mapping) else ()
    explicit: dict[str, Any] = {}
    for raw_key, value in raw_items:
        key = str(raw_key)
        if key.endswith("s") and key[:-1] in _PLURAL_SCOPE_KEYS:
            key = key[:-1]
        items = [value] if isinstance(value, str) else value
        if not isinstance(items, (list, tuple)):
            continue
        # ``service`` and ``services`` name one dimension: merge them.
        values = tuple(
            dict.fromkeys(
                (
                    *scope_values(explicit.get(key, ())),
                    *(
                        _normalise_scope_value(key, item)
                        for item in items
                        if isinstance(item, str) and item.strip()
                    ),
                )
            )
        )
        if values:
            explicit[key] = values[0] if len(values) == 1 else values
    if row.environment:
        explicit.setdefault("environment", row.environment.strip().lower())

    if target_scope is None:
        return explicit or None
    if not target_scope:  # scope:any is an explicitly shared rule.
        return explicit

    merged: dict[str, Any] = dict(target_scope)
    for key, value in explicit.items():
        # ``path`` and ``file_path`` name one dimension: a saved ``paths``
        # refinement is checked against the target's file, not added beside it.
        if key in _PATH_KEYS and key not in merged:
            key = next((k for k in _PATH_KEYS if k in merged), key)
        if key not in merged:
            merged[key] = value
        elif isinstance(value, tuple) and merged[key] in value:
            # The relation target already names one of the listed values.
            continue
        elif key in {"file_path", "path"} and (
            same := [
                path
                for path in scope_values(value)
                # A glob is a pattern, not another spelling of the target;
                # the containment check below handles one that covers it.
                if not _GLOB_CHARS & set(path) and _equivalent_paths(merged[key], path)
            ]
        ):
            # CodeAsset keys can be relative to a package while explicit scope
            # is relative to the repository root.  Keep the more specific
            # spelling when one is a complete trailing path of the other.
            merged[key] = max((merged[key], *same), key=len)
        elif key in {"file_path", "path"} and any(
            path_contains(path, merged[key]) for path in scope_values(value)
        ):
            # A refinement such as ``src/payments/**`` that covers the target
            # path agrees with it; the target is the narrower of the two.
            continue
        elif merged[key] != value:
            # Preserve both facts as an impossible value; ``_row_applies``
            # rejects any rule that carries one.
            merged[key] = f"{merged[key]}\0{value!s}"
    return merged


def _equivalent_paths(left: str, right: str) -> bool:
    left = left.strip("/")
    right = right.strip("/")
    return left == right or left.endswith(f"/{right}") or right.endswith(f"/{left}")


def _scope_from_target(target: str) -> dict[str, str] | None:
    value = target.strip().lower()
    if value == "scope:any":
        return {}
    for key in ("project", "repo", "service"):
        prefix = f"{key}:"
        if value.startswith(prefix) and len(value) > len(prefix):
            scoped_value = value[len(prefix) :]
            if key == "repo":
                scoped_value = normalize_repo_ref(scoped_value)
            elif key in {"project", "service"}:
                scoped_value = _slugify(scoped_value)
            return {key: scoped_value}
    if not value.startswith("code:"):
        return None

    body = value[5:]
    if body.startswith("project:") and len(body) > len("project:"):
        return {"project": _slugify(body[len("project:") :])}
    if body.startswith("service:"):
        parts = body.split(":", 2)
        if len(parts) == 3 and all(parts[1:]):
            return {"service": parts[1], "file_path": parts[2]}
        return None
    if body.startswith("repo:"):
        body = body[5:]
    if ":" not in body:
        return None
    repo, path = body.split(":", 1)
    if not repo or not path:
        return None
    return {"repo": normalize_repo_ref(repo), "file_path": path}


def _payload_from_row(row: ClaimRow) -> dict[str, Any]:
    payload = claim_payload(row, extra={"properties": dict(row.properties or {})})
    # Surface common preference fields the agent will want to see
    for key in ("policy_kind", "code_scope", "strength", "audience", "prescription"):
        if key in row.properties:
            payload[key] = row.properties[key]
    return payload


__all__ = ["CodingPreferencesReader"]
