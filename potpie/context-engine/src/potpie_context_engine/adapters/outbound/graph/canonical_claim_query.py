"""Shared canonical claim-query helpers for Cypher graph adapters."""

from __future__ import annotations

import dataclasses
import math
import re
from collections.abc import Iterable, Sequence
from datetime import datetime, timedelta, timezone

from potpie_context_engine.core.repository_visibility import NO_REPOSITORY
from potpie_context_engine.domain.words import words as split_words
from potpie_context_engine.core.ports.claim_query import (
    ClaimQueryFilter,
    ClaimRow,
    AllowedSources,
)

from potpie_context_engine.core.claim_codec import (
    CONTRACT_EDGE_KEYS,
    RESERVED_EDGE_KEYS,
    _as_utc,
    claim_is_applicable,
    iso,
    parse_dt,
    row_from_record,
    vector_property,
)


def claim_query_params(
    filter_: ClaimQueryFilter, *, query_time: datetime
) -> dict[str, object]:
    """Translate claim filters to the shared Cypher query parameters."""
    return {
        "gid": filter_.pot_id,
        "preds": list(filter_.predicate_in) or None,
        "subjects": list(filter_.subject_key_in) or None,
        "objects": list(filter_.object_key_in) or None,
        "claim_keys": list(filter_.claim_key_in) or None,
        "record_ids": list(filter_.record_id_in) or None,
        "subgraphs": list(filter_.subgraph_in) or None,
        "excluded_subgraphs": list(filter_.subgraph_not_in) or None,
        "mutation_ids": list(filter_.mutation_id_in) or None,
        "source_refs": [
            ref.strip().lower() for ref in filter_.source_ref_in if ref.strip()
        ]
        or None,
        "sources": list(filter_.source_system_in) or None,
        "exact_text": [value.lower() for value in filter_.exact_text_in] or None,
        "exact_pattern": filter_.exact_text_pattern,
        "environments": [value.lower() for value in filter_.environment_in] or None,
        "truths": [value.lower() for value in filter_.truth_in] or None,
        "endpoint_label": filter_.endpoint_label,
        "include_invalid": bool(filter_.include_invalidated),
        "include_retired": bool(filter_.include_retired),
        "as_of": iso(filter_.as_of),
        "query_time": iso(query_time),
        "va_after": iso(filter_.valid_at_after),
        "va_before": iso(filter_.valid_at_before),
        "subject_label": filter_.subject_label,
        "object_label": filter_.object_label,
    }


def claim_matches_time_filter(
    row: ClaimRow, filter_: ClaimQueryFilter, *, query_time: datetime
) -> bool:
    """Compare instants rather than the lexical order of stored ISO offsets."""
    if not filter_.include_invalidated and not claim_is_applicable(
        row, as_of=query_time
    ):
        return False
    if filter_.valid_at_after is not None and (
        row.valid_at is None or _as_utc(row.valid_at) < _as_utc(filter_.valid_at_after)
    ):
        return False
    return (
        filter_.valid_at_before is None
        or row.valid_at is None
        or _as_utc(row.valid_at) <= _as_utc(filter_.valid_at_before)
    )


def claim_search_text(row: ClaimRow) -> str:
    """The lowercase text an exact-text filter looks for its needles in."""
    return " ".join(
        str(value)
        for value in (
            row.subject_key,
            row.object_key,
            row.claim_key,
            row.fact,
            row.description,
            row.source_ref,
            row.source_refs,
            row.properties,
        )
        if value is not None
    ).lower()


def claim_matches_post_filter(
    row: ClaimRow, filter_: ClaimQueryFilter, *, query_time: datetime
) -> bool:
    """Hydrated predicates that must run before ranking and the result limit."""
    if not claim_matches_time_filter(row, filter_, query_time=query_time):
        return False
    for values, actual in (
        (filter_.environment_in, row.environment),
        (filter_.truth_in, row.truth),
    ):
        # Stored values may carry stray whitespace; readers strip it too.
        if values and (actual or "").strip().lower() not in {
            value.strip().lower() for value in values
        }:
            return False
    if filter_.exact_text_in or filter_.exact_text_pattern:
        haystack = claim_search_text(row)
        if filter_.exact_text_in and not any(
            needle.lower() in haystack for needle in filter_.exact_text_in
        ):
            return False
        if (
            filter_.exact_text_pattern
            and re.fullmatch(filter_.exact_text_pattern, haystack) is None
        ):
            return False
    return True


def embedding_score(fact: str | None, query: str) -> float:
    """Token-overlap stand-in for native vector similarity."""
    if not fact:
        return 0.0
    # Whole words, so "login," in a query still matches "login" in a fact.
    a = set(split_words(query))
    if not a:
        # A query of symbols alone, such as "->" or "::", has no words; it
        # matches a fact by the share of its symbols the fact contains.
        symbols = query.casefold().split()
        if not symbols:
            return 0.0
        text = fact.casefold()
        return math.sqrt(sum(symbol in text for symbol in symbols) / len(symbols))
    b = set(split_words(fact))
    if not b:
        return 0.0
    base = len(a & b) / len(a | b)
    if a & b:
        base = math.sqrt(base)
    return max(0.0, min(1.0, base))


def stamp_similarity(rows: Iterable[ClaimRow], query: str) -> list[ClaimRow]:
    """Sort rows by lexical similarity and stamp ``semantic_similarity``."""
    # Ties break on the claim key, not on the backend's scan order.
    scored = sorted(
        ((embedding_score(row.fact, query), row) for row in rows),
        key=lambda pair: (-pair[0], claim_tie_key(pair[1])),
    )
    return stamp_scored_rows(scored)


def usable_query_vector(vector: Sequence[float]) -> bool:
    """Whether a query embedding has a direction a vector search can use."""
    return all(math.isfinite(x) for x in vector) and any(vector)


def stamp_scored_rows(scored: Iterable[tuple[float, ClaimRow]]) -> list[ClaimRow]:
    """Stamp precomputed scores onto rows, preserving score order.

    A non-finite score (NaN from a degenerate vector) is stamped as 0.0.
    """
    out: list[ClaimRow] = []
    for score, row in scored:
        props = dict(row.properties)
        props["semantic_similarity"] = (
            float(score) if math.isfinite(float(score)) else 0.0
        )
        out.append(dataclasses.replace(row, properties=props))
    return out


_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def newest_first(rows: Iterable[ClaimRow]) -> list[ClaimRow]:
    """Rows newest ``valid_at`` first, undated last, ties by claim key.

    A limit applied to storage order kept whichever rows the backend happened
    to scan first, so a newer claim could be dropped before ranking saw it.
    """

    def instant(row: ClaimRow) -> int:
        # Whole microseconds: a float timestamp cannot tell apart instants a
        # microsecond apart far from 1970.
        value = row.valid_at
        if value is None:
            return 0
        if value.tzinfo is None or value.utcoffset() is None:
            value = value.replace(tzinfo=timezone.utc)
        return -((value - _EPOCH) // timedelta(microseconds=1))

    return sorted(
        rows,
        key=lambda row: (row.valid_at is None, instant(row), claim_tie_key(row)),
    )


def claim_tie_key(row: ClaimRow) -> tuple[str, str, str, str, str]:
    """A stable order for claims that tie, keyless ones by their triple.

    A tuple, not a joined string: keys may contain the separator, so
    ``("a:b", "c")`` and ``("a", "b:c")`` would otherwise compare equal. The
    record ID last separates incarnations of one claim read with history.
    """
    return (
        row.claim_key or "",
        row.predicate,
        row.subject_key,
        row.object_key,
        row.record_id or "",
    )


# Concatenating with [] preserves native arrays and wraps legacy scalar
# source_refs as one element before any() (coalesce alone does not coerce types).
# Keep the vector query predicates consistent with this scan predicate.
#
# ``fact_embedding: NULL`` overrides the ``.*`` projection: embeddings are a
# write/index-side concern, and shipping a full vector per row dominates the
# reply size (and, on redis backends, RESP parse time) of every claim scan.
FIND_CLAIMS_CYPHER = """
MATCH (a:Entity {group_id: $gid})-[r:RELATES_TO]->(b:Entity {group_id: $gid})
WHERE ($include_retired OR (coalesce(r.retired,false)=false AND coalesce(a.retired,false)=false AND coalesce(b.retired,false)=false))
  AND ($preds IS NULL OR r.name IN $preds)
  AND ($subjects IS NULL OR r.subject_key IN $subjects)
  AND ($objects IS NULL OR r.object_key IN $objects)
  AND ($claim_keys IS NULL OR r.claim_key IN $claim_keys)
  AND ($record_ids IS NULL OR coalesce(r.record_id, r.uuid) IN $record_ids)
  AND ($subgraphs IS NULL OR r.subgraph IN $subgraphs)
  AND ($excluded_subgraphs IS NULL OR NOT (r.subgraph IN $excluded_subgraphs))
  AND ($mutation_ids IS NULL OR r.mutation_id IN $mutation_ids)
  AND ($source_refs IS NULL OR toLower(trim(r.source_ref)) IN $source_refs OR any(ref IN [] + coalesce(r.source_refs, []) WHERE toLower(trim(ref)) IN $source_refs))
  AND ($sources IS NULL OR r.source_system IN $sources)
  AND ($endpoint_label IS NULL OR $endpoint_label IN labels(a) OR $endpoint_label IN labels(b))
  AND ($subject_label IS NULL OR $subject_label IN labels(a))
  AND ($object_label IS NULL OR $object_label IN labels(b))
RETURN r{.*, fact_embedding: NULL} AS props
"""


# ANN returns top-k by distance, then WHERE filters predicates/subgraphs. A
# selective filter (predicate allowlist or subgraph exclusion) needs a larger
# candidate pool so a dense neighborhood of out-of-family claims cannot empty
# the post-filter result (resources P9 — section corpus crowding).
_VECTOR_K_BASE_MULTIPLIER = 5
_VECTOR_K_BASE_FLOOR = 50
_VECTOR_K_SELECTIVE_MULTIPLIER = 25
_VECTOR_K_SELECTIVE_FLOOR = 250


def vector_candidate_k(limit: int, *, selective: bool) -> int:
    """How many ANN neighbors to pull before applying claim filters."""
    bound = max(1, int(limit))
    if selective:
        return max(bound * _VECTOR_K_SELECTIVE_MULTIPLIER, _VECTOR_K_SELECTIVE_FLOOR)
    return max(bound * _VECTOR_K_BASE_MULTIPLIER, _VECTOR_K_BASE_FLOOR)


def vector_filter_is_selective(filter_: ClaimQueryFilter) -> bool:
    return bool(filter_.predicate_in or filter_.subgraph_not_in)


def _stored_list_cypher(value: str, *, ids: bool) -> str:
    """``value`` as a list, also when an older engine stored its JSON text.

    The in-query form of ``repository_visibility._stored_list``. String
    functions fail on a list, and list functions on a string, so the text of
    a flat JSON list is split only inside a comprehension that keeps strings.
    """
    items = "split(replace(replace(text, '[', ''), ']', ''), ',')"
    parsed = (
        f"[item IN {items} WHERE trim(item) <> '' | toInteger(trim(item))]"
        if ids
        # A name keeps its own spaces: quotes are dropped after trimming.
        else f"[name IN [item IN {items} | replace(trim(item), '\"', '')]"
        " WHERE name <> '']"
    )
    return (
        f"coalesce(head([text IN [{value}] WHERE typeOf(text) = 'String'"
        f" | {parsed}]), CASE typeOf({value}) WHEN 'List' THEN {value}"
        " ELSE [] END)"
    )


def _unreadable_cypher(value: str, *, ids: bool) -> str:
    """Whether ``value`` is JSON text ``_stored_list_cypher`` cannot read.

    The in-query form of ``repository_visibility._unreadable``: text with an
    escape, with ``,[]"`` inside a name, or with an id that is not an integer.
    """

    def count(char: str) -> str:
        return f"(size(text) - size(replace(text, '{char}', '')))"

    inner = "trim(replace(replace(text, '[', ''), ']', ''))"
    quotes = count('"')
    if ids:
        listed = (
            f"{quotes} = 0 AND ({inner} = '' OR all(item IN split({inner},"
            " ',') WHERE toString(toInteger(trim(item))) = trim(item)))"
        )
    else:
        listed = (
            f"({quotes} = 2 * ({count(',')} + 1) OR ({quotes} = 0 AND {inner} = ''))"
        )
    readable = (
        "NOT text CONTAINS '\\\\' AND trim(text) STARTS WITH '['"
        f" AND trim(text) ENDS WITH ']' AND {count('[')} = 1"
        f" AND {count(']')} = 1 AND {listed}"
    )
    return (
        f"(false IN [text IN [{value}] WHERE typeOf(text) = 'String'"
        f" | coalesce({readable}, false)])"
    )


# Every adapter's reads name the claim edge ``r``; its predicate is ``r.name``.
_CLAIM_EDGE = "r"


def visible_cypher(element: str) -> str:
    """A predicate that holds when every source ``element`` records is allowed.

    The in-query form of ``repository_visibility.is_hidden``, over the
    ``$allowed_ids``, ``$allowed_repos``, ``$any_source``, ``$hidden_repos``
    and ``$require_ids`` parameters of ``allowed_params``: an element that
    records no source holds too. On the claim edge a source also passes when
    it opened the edge's predicate (``$opened_ids`` / ``$opened_repos``,
    ``"id|PREDICATE"`` and ``"repository|PREDICATE"``); the bridge then cuts
    such a claim to its structure. With ``$only_opened`` the claim edge holds
    only when it needs such an opening.
    """
    opened_id = opened_repo = "false"
    needs_opening = ""
    if element == _CLAIM_EDGE:
        # One that has ended is not opened: when it ended is not structure.
        current = f"{element}.invalid_at IS NULL AND coalesce({element}.retired, false) = false"
        opened_id = (
            f"({current} AND (toString(prov_id) + '|' + {element}.name) IN $opened_ids)"
        )
        opened_repo = (
            f"({current} AND (prov_repo + '|' + {element}.name) IN $opened_repos)"
        )
    ids = _stored_list_cypher(f"{element}.prov_sources", ids=True)
    stored_names = _stored_list_cypher(f"{element}.prov_repositories", ids=False)
    names = f"[prov_name IN {stored_names} WHERE prov_name <> '{NO_REPOSITORY}']"
    unreadable = " OR ".join(
        _unreadable_cypher(f"{element}.{name}", ids=name == "prov_sources")
        for name in ("prov_sources", "prov_repositories")
    )
    if element == _CLAIM_EDGE:
        needs_opening = (
            f" AND NOT ($only_opened AND all(prov_id IN {ids} WHERE prov_id IN $allowed_ids)"
            f" AND all(prov_repo IN {names} WHERE prov_repo IN $allowed_repos))"
        )
    authors = _stored_list_cypher(f"{element}.prov_authors", ids=False)
    missed = _stored_list_cypher(f"{element}.prov_note_partial", ids=False)
    partial = (
        f"CASE WHEN {element}.prov_note_values IS NULL"
        f" THEN coalesce({element}.prov_partial, false) ELSE $viewer IN {missed} END"
    )
    return (
        f"(NOT ({unreadable}) AND ((size({ids}) = 0 AND size({names}) = 0"
        f" AND ($viewer IS NULL OR ($viewer IN {authors}"
        f" AND NOT '{NO_REPOSITORY}' IN {stored_names}"
        f" AND NOT ($complete_notes_only AND {partial}))))"
        f" OR ((size({ids}) > 0 OR size({names}) > 0)"
        f" AND NOT ($require_ids AND size({ids}) = 0)"
        f" AND all(prov_id IN {ids} WHERE $any_source OR prov_id IN $allowed_ids"
        f" OR {opened_id})"
        f" AND all(prov_repo IN {names} WHERE NOT prov_repo IN $hidden_repos"
        f" AND ($any_source OR prov_repo IN $allowed_repos OR {opened_repo}))))"
        f"{needs_opening})"
    )


def allowed_params(allowed: AllowedSources) -> dict[str, object]:
    return {
        "allowed_ids": sorted(allowed.ids),
        "allowed_repos": sorted(allowed.repositories),
        "any_source": allowed.any_source,
        "hidden_repos": sorted(allowed.hidden_repositories),
        "require_ids": allowed.require_source_ids,
        "viewer": allowed.viewer,
        "complete_notes_only": allowed.complete_notes_only,
        "only_opened": allowed.only_opened,
        "opened_ids": sorted(f"{i}|{p}" for i, p in allowed.opened_ids),
        "opened_repos": sorted(f"{n}|{p}" for n, p in allowed.opened_repositories),
    }


def visible_only(cypher: str, *elements: str) -> str:
    """``cypher`` with its last ``WHERE`` also requiring each element visible.

    Called on every read that filters, even one that allows nothing; a read
    that filters nothing runs its query unchanged.
    """
    # The last RETURN, however it is spaced: templates are written on one line
    # or several.
    *_, last = re.finditer(r"\sRETURN\s", cypher)
    head, tail = cypher[: last.start()], cypher[last.end() :]
    clauses = "".join(f"\n  AND {visible_cypher(e)}" for e in elements)
    return f"{head}{clauses}\nRETURN {tail}"


ENTITY_LABELS_CYPHER = """
MATCH (e:Entity {group_id: $gid})
WHERE e.entity_key IN $keys AND coalesce(e.retired,false)=false
RETURN e.entity_key AS key, labels(e) AS labels
"""


__all__ = [
    "CONTRACT_EDGE_KEYS",
    "ENTITY_LABELS_CYPHER",
    "FIND_CLAIMS_CYPHER",
    "RESERVED_EDGE_KEYS",
    "allowed_params",
    "claim_query_params",
    "embedding_score",
    "iso",
    "newest_first",
    "claim_tie_key",
    "parse_dt",
    "row_from_record",
    "stamp_scored_rows",
    "stamp_similarity",
    "vector_candidate_k",
    "vector_filter_is_selective",
    "vector_property",
    "visible_cypher",
    "visible_only",
]
