"""``graph stats`` reports: one full claim scan, one cohort selector.

Every report reads the pot through :func:`scan_claims`, so their numbers agree:
one ``find_claims`` read (served by every backend, Neo4j included), the head
revision read before and after it, and honest ``scanned``/``total``/``complete``
counts. Claims carry no revision, so a report describes the head revision and
refuses any other instead of answering a past revision with current data.

A :class:`GraphCohortSelector` names the entities a report is about: an
explicit ID list, the ``ClaimQueryFilter`` axes (what one plan wrote, a
subgraph, a source ref or source system), or entity labels. Requested IDs that
never landed are reported apart from IDs that landed without links.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from potpie_context_engine.core.claim_codec import claim_is_applicable
from potpie_context_engine.core.errors import (
    CapabilityNotImplemented,
    GraphMutationVersionConflict,
)
from potpie_context_engine.core.graph_workbench import (
    GRAPH_WORKBENCH_CONTRACT_VERSION,
    GRAPH_WORKBENCH_ONTOLOGY_VERSION,
)
from potpie_context_engine.core.ports.claim_query import ClaimQueryFilter, ClaimRow
from potpie_context_engine.core.ports.graph.backend import GraphBackend

#: The most claims one report processes. Backends hydrate every matching row
#: before they slice, so the read is not capped; only the work after it is.
STATS_SCAN_MAX = 100_000

#: Predicates connectivity leaves out unless ``--predicate`` names them.
#: SECTION_OF ties every document section to its document, and episode
#: ingestion generates MENTIONS for any entity an activity names; counting
#: either makes peer coverage read close to 100% whatever the domain links are.
DEFAULT_EXCLUDED_PREDICATES: tuple[str, ...] = ("SECTION_OF", "MENTIONS")

STATS_REPORTS: tuple[str, ...] = ("connectivity", "shape")

GAP_NO_LIVE_EDGES = "no_live_edges"
GAP_EXCLUDED_PREDICATES_ONLY = "excluded_predicates_only"
GAP_SELF_LINKS_ONLY = "self_links_only"
GAP_OUTSIDE_COHORT_ONLY = "outside_cohort_only"

#: Stored timestamps that decide whether a claim applies. A claim with a
#: malformed one hydrates as if the field were absent, so its applicability
#: is unknown and it never counts as live.
_VALIDITY_FIELDS = frozenset(
    {"valid_at", "valid_from", "invalid_at", "valid_until", "valid_to"}
)

_UNKNOWN_SOURCE_KIND = "unknown"
_EXAMPLES_PER_PREDICATE = 3
_COMPONENT_SAMPLE = 5


@dataclass(frozen=True, slots=True)
class GraphCohortSelector:
    """Which entities a stats report covers; empty means the whole pot.

    Claim axes (mutation IDs, subgraphs, source refs, source systems) select
    the endpoints of live claims that match all of them. Labels keep the
    entities that carry any of them. An ID list keeps only those IDs. Axes
    combine by intersection.
    """

    entity_keys: tuple[str, ...] = ()
    mutation_ids: tuple[str, ...] = ()
    subgraphs: tuple[str, ...] = ()
    labels: tuple[str, ...] = ()
    source_refs: tuple[str, ...] = ()
    source_systems: tuple[str, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not (self.entity_keys or self.labels or self.has_claim_axes)

    @property
    def has_claim_axes(self) -> bool:
        return bool(
            self.mutation_ids
            or self.subgraphs
            or self.source_refs
            or self.source_systems
        )

    def matches_claim(self, row: ClaimRow) -> bool:
        if self.mutation_ids and row.mutation_id not in self.mutation_ids:
            return False
        if self.subgraphs and row.subgraph not in self.subgraphs:
            return False
        if self.source_systems and row.source_system not in self.source_systems:
            return False
        if self.source_refs:
            wanted = {ref.strip().lower() for ref in self.source_refs if ref.strip()}
            refs = (row.source_ref, *row.source_refs)
            if not any((ref or "").strip().lower() in wanted for ref in refs):
                return False
        return True

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.entity_keys:
            out["entity_key_count"] = len(self.entity_keys)
        for name in (
            "mutation_ids",
            "subgraphs",
            "labels",
            "source_refs",
            "source_systems",
        ):
            values = getattr(self, name)
            if values:
                out[name] = list(values)
        return out


@dataclass(frozen=True, slots=True)
class GraphClaimScan:
    """One read of a pot's claims, shared by every stats report.

    ``rows`` holds the live claims; ``inactive_rows`` the invalidated or
    expired ones. ``entity_keys`` lists every live entity, including ones no
    claim cites, or is ``None`` when the backend cannot list entities.
    ``revision`` is the head ``_global`` revision the scan read, or ``None``
    when the backend has no authoritative revision.
    """

    rows: tuple[ClaimRow, ...]
    inactive_rows: tuple[ClaimRow, ...]
    entity_keys: tuple[str, ...] | None
    scanned: int
    total: int
    complete: bool
    revision: int | None

    def known_entities(self) -> set[str]:
        """Every entity the scan saw: listed entities plus claim endpoints."""
        keys = set(self.entity_keys or ())
        for row in (*self.rows, *self.inactive_rows):
            keys.add(row.subject_key)
            keys.add(row.object_key)
        return keys

    def to_dict(self) -> dict[str, Any]:
        return {
            "scanned": self.scanned,
            "total": self.total,
            "complete": self.complete,
            "entities_listed": self.entity_keys is not None,
        }


@dataclass(frozen=True, slots=True)
class GraphCohort:
    """The entities a report covers, and requested IDs that never landed."""

    keys: frozenset[str]
    missing: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class GraphStatsResult:
    """V2 workbench result body for ``graph stats`` reports."""

    ok: bool
    pot_id: str
    report: str
    status: str
    revision: int | None = None
    scan: Mapping[str, Any] = field(default_factory=dict)
    cohort: Mapping[str, Any] = field(default_factory=dict)
    metrics: Mapping[str, Any] = field(default_factory=dict)
    filters: Mapping[str, Any] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    unsupported: tuple[Mapping[str, Any], ...] = ()
    detail: str | None = None
    recommended_next_action: str | None = None
    subgraph_versions: Mapping[str, int] = field(default_factory=dict)
    graph_contract_version: str = GRAPH_WORKBENCH_CONTRACT_VERSION
    ontology_version: str = GRAPH_WORKBENCH_ONTOLOGY_VERSION

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "ok": self.ok,
            "pot_id": self.pot_id,
            "report": self.report,
            "status": self.status,
            "revision": self.revision,
            "scan": dict(self.scan),
            "cohort": dict(self.cohort),
            "metrics": dict(self.metrics),
            "filters": dict(self.filters),
            "warnings": list(self.warnings),
            "unsupported": [dict(item) for item in self.unsupported],
            "subgraph_versions": dict(self.subgraph_versions),
            "graph_contract_version": self.graph_contract_version,
            "ontology_version": self.ontology_version,
        }
        if self.detail:
            out["detail"] = self.detail
        if self.recommended_next_action:
            out["recommended_next_action"] = self.recommended_next_action
        return out


def head_revision(backend: GraphBackend, pot_id: str) -> int | None:
    """The pot's authoritative ``_global`` revision, or ``None`` without one."""
    current_version = getattr(backend.mutation, "current_version", None)
    if not callable(current_version):
        return None
    try:
        version = current_version(pot_id)
    except (AttributeError, CapabilityNotImplemented):
        return None
    return version if type(version) is int and version >= 0 else None


def require_head_revision(
    backend: GraphBackend, pot_id: str, requested: int | None
) -> int | None:
    """Refuse a revision other than head: claims cannot answer for the past."""
    head = head_revision(backend, pot_id)
    if requested is not None and requested != head:
        raise CapabilityNotImplemented(
            "graph.stats.revision",
            detail=(
                f"stats describe the head revision ({head}); revision {requested} "
                "cannot be answered because claims carry no revision"
            ),
            recommended_next_action=(
                "Rerun without --revision, or compare reports saved at each revision."
            ),
        )
    return head


def scan_claims(
    backend: GraphBackend, *, pot_id: str, max_claims: int = STATS_SCAN_MAX
) -> GraphClaimScan:
    """Read every claim in the pot once, at one head revision.

    A write that lands during the read moves the revision; the read then runs
    once more, and a second move raises ``GraphMutationVersionConflict`` so the
    caller retries instead of mixing two revisions.
    """
    before = head_revision(backend, pot_id)
    for attempt in range(2):
        scan = _scan_once(backend, pot_id=pot_id, max_claims=max_claims)
        after = head_revision(backend, pot_id)
        if after == before:
            return GraphClaimScan(
                rows=scan.rows,
                inactive_rows=scan.inactive_rows,
                entity_keys=scan.entity_keys,
                scanned=scan.scanned,
                total=scan.total,
                complete=scan.complete,
                revision=after,
            )
        if attempt == 1:
            raise GraphMutationVersionConflict(expected=before or 0, current=after or 0)
        before = after
    raise AssertionError("unreachable")


def _scan_once(
    backend: GraphBackend, *, pot_id: str, max_claims: int
) -> GraphClaimScan:
    fetched = list(
        backend.claim_query.find_claims(
            ClaimQueryFilter(pot_id=pot_id, include_invalidated=True)
        )
    )
    rows = _dedupe(fetched)
    total = len(rows)
    kept = rows[:max_claims]
    now = datetime.now(timezone.utc)
    live: list[ClaimRow] = []
    inactive: list[ClaimRow] = []
    for row in kept:
        applies = claim_is_applicable(row, as_of=now) and not (
            _VALIDITY_FIELDS & set(row.temporal_diagnostics)
        )
        (live if applies else inactive).append(row)
    entity_keys: tuple[str, ...] | None = None
    list_entities = getattr(backend.claim_query, "entity_keys", None)
    if callable(list_entities):
        try:
            entity_keys = tuple(list_entities(pot_id=pot_id))
        except CapabilityNotImplemented:
            entity_keys = None
    return GraphClaimScan(
        rows=tuple(live),
        inactive_rows=tuple(inactive),
        entity_keys=entity_keys,
        scanned=len(kept),
        total=total,
        complete=len(kept) == total,
        revision=None,
    )


def _dedupe(rows: Iterable[ClaimRow]) -> list[ClaimRow]:
    out: list[ClaimRow] = []
    seen: set[tuple[Any, ...]] = set()
    for row in rows:
        key = (
            row.record_id,
            row.claim_key,
            row.predicate,
            row.subject_key,
            row.object_key,
            row.mutation_id,
        )
        if key not in seen:
            seen.add(key)
            out.append(row)
    return out


def select_cohort(
    scan: GraphClaimScan,
    selector: GraphCohortSelector,
    *,
    labels: Mapping[str, tuple[str, ...]] | None = None,
) -> GraphCohort:
    """The entities ``selector`` names, among those the scan saw.

    ``labels`` must cover the candidate keys when the selector filters by
    label, and the requested IDs when it lists IDs: an ID the label lookup
    finds has landed even if the scan saw no claim citing it.
    """
    labels = labels or {}
    known = scan.known_entities()
    if selector.has_claim_axes:
        candidates: set[str] = set()
        for row in scan.rows:
            if selector.matches_claim(row):
                candidates.add(row.subject_key)
                candidates.add(row.object_key)
    else:
        candidates = set(known)
    missing: tuple[str, ...] = ()
    if selector.entity_keys:
        requested = tuple(dict.fromkeys(selector.entity_keys))
        landed = {key for key in requested if key in known or labels.get(key)}
        missing = tuple(key for key in requested if key not in landed)
        candidates = candidates & landed if selector.has_claim_axes else set(landed)
    if selector.labels:
        wanted = set(selector.labels)
        candidates = {key for key in candidates if wanted & set(labels.get(key, ()))}
    return GraphCohort(keys=frozenset(candidates), missing=missing)


def cohort_rows(
    scan: GraphClaimScan, selector: GraphCohortSelector, cohort: GraphCohort
) -> tuple[ClaimRow, ...]:
    """The live claims a cohort covers: all of them for an empty selector.

    Otherwise a claim counts when it matches the selector's claim axes and
    touches a cohort entity.
    """
    if selector.is_empty:
        return scan.rows
    return tuple(
        row
        for row in scan.rows
        if (not selector.has_claim_axes or selector.matches_claim(row))
        and (row.subject_key in cohort.keys or row.object_key in cohort.keys)
    )


def cohort_label_keys(scan: GraphClaimScan, selector: GraphCohortSelector) -> list[str]:
    """The keys whose labels :func:`select_cohort` needs for ``selector``."""
    keys: set[str] = set(selector.entity_keys)
    if selector.labels:
        keys |= scan.known_entities()
    return sorted(keys)


def counts_predicate(
    predicate: str, *, allowlist: Sequence[str], excluded: Sequence[str]
) -> bool:
    return predicate in allowlist if allowlist else predicate not in excluded


def connectivity_report(
    rows: Sequence[ClaimRow],
    cohort: Iterable[str],
    *,
    predicates: Sequence[str] = (),
    excluded_predicates: Sequence[str] = DEFAULT_EXCLUDED_PREDICATES,
    top: int = 5,
    uncovered_offset: int = 0,
    uncovered_limit: int = 25,
    by_source_kind: bool = False,
    strongly_connected: bool = False,
) -> dict[str, Any]:
    """Weak components, peer coverage, and gap reasons for a cohort.

    An edge counts when its predicate passes the allowlist (``predicates``,
    or every predicate but ``excluded_predicates``), its endpoints differ,
    and both are in the cohort. A cohort node is covered when a counted edge
    links it to another cohort node, whatever the direction, so the uncovered
    nodes are exactly the singleton components.
    """
    nodes = frozenset(cohort)
    parent: dict[str, str] = {key: key for key in nodes}

    def find(key: str) -> str:
        root = key
        while parent[root] != root:
            root = parent[root]
        while parent[key] != root:
            parent[key], key = root, parent[key]
        return root

    covered: set[str] = set()
    attached: set[str] = set()
    self_linked: set[str] = set()
    touched: set[str] = set()
    pairs: dict[str, set[tuple[str, str]]] = defaultdict(set)
    examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    excluded_counts: Counter[str] = Counter()
    source_kinds: dict[str, Counter[str]] = defaultdict(Counter)
    directed: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        subject, obj = row.subject_key, row.object_key
        in_subject, in_object = subject in nodes, obj in nodes
        if not (in_subject or in_object):
            continue
        for key in (subject, obj):
            if key in nodes:
                touched.add(key)
                source_kinds[key][row.source_system or _UNKNOWN_SOURCE_KIND] += 1
        if not counts_predicate(
            row.predicate, allowlist=predicates, excluded=excluded_predicates
        ):
            excluded_counts[row.predicate] += 1
            continue
        if subject == obj:
            self_linked.add(subject)
            continue
        if not (in_subject and in_object):
            attached.add(subject if in_subject else obj)
            continue
        covered.update((subject, obj))
        parent[find(subject)] = find(obj)
        if strongly_connected:
            directed[subject].add(obj)
        pair = (subject, obj) if subject <= obj else (obj, subject)
        if pair not in pairs[row.predicate]:
            pairs[row.predicate].add(pair)
            if len(examples[row.predicate]) < _EXAMPLES_PER_PREDICATE:
                examples[row.predicate].append(
                    {
                        "subject_key": subject,
                        "object_key": obj,
                        "claim_key": row.claim_key,
                        "source_refs": list(
                            row.source_refs
                            or ((row.source_ref,) if row.source_ref else ())
                        ),
                    }
                )

    members: dict[str, list[str]] = defaultdict(list)
    for key in nodes:
        members[find(key)].append(key)
    components = sorted(
        (sorted(group) for group in members.values()), key=lambda g: (-len(g), g[0])
    )
    sizes = [len(group) for group in components]
    total = len(nodes)
    uncovered = sorted(nodes - covered)
    reasons = {
        key: _gap_reason(key, attached, self_linked, touched) for key in uncovered
    }
    page = uncovered[uncovered_offset : uncovered_offset + uncovered_limit]
    next_offset = uncovered_offset + len(page)
    kind_of = {
        key: _dominant(source_kinds.get(key))
        for key in (nodes if by_source_kind else page)
    }

    report: dict[str, Any] = {
        "cohort_size": total,
        "predicates": {
            "allowlist": list(predicates),
            "excluded": [] if predicates else list(excluded_predicates),
            "excluded_claim_counts": dict(sorted(excluded_counts.items())),
        },
        "components": {
            "count": len(components),
            "singleton_count": sizes.count(1),
            "size_histogram": _size_histogram(sizes),
            "largest": [
                {
                    "size": len(group),
                    "sample_entity_keys": group[:_COMPONENT_SAMPLE],
                }
                for group in components[:top]
            ],
        },
        "coverage": {
            "covered": len(covered),
            "total": total,
            "percentage": _percentage(len(covered), total),
            "uncovered_count": len(uncovered),
            "uncovered": [
                {"entity_key": key, "gap": reasons[key], "source_kind": kind_of[key]}
                for key in page
            ],
            "uncovered_offset": uncovered_offset,
            "next_uncovered_offset": next_offset
            if next_offset < len(uncovered)
            else None,
        },
        "gap_reasons": dict(sorted(Counter(reasons.values()).items())),
        "predicate_breakdown": [
            {
                "predicate": predicate,
                "peer_pairs": len(found),
                "examples": examples[predicate],
            }
            for predicate, found in sorted(
                pairs.items(), key=lambda item: (-len(item[1]), item[0])
            )
        ],
        "attachment": {
            "attached": len(attached),
            "total": total,
            "percentage": _percentage(len(attached), total),
        },
    }
    if by_source_kind:
        breakdown: dict[str, dict[str, Any]] = {}
        for key in nodes:
            bucket = breakdown.setdefault(kind_of[key], {"covered": 0, "total": 0})
            bucket["total"] += 1
            bucket["covered"] += key in covered
        for bucket in breakdown.values():
            bucket["percentage"] = _percentage(bucket["covered"], bucket["total"])
        report["coverage"]["by_source_kind"] = dict(sorted(breakdown.items()))
    if strongly_connected:
        strong = sorted(
            (sorted(group) for group in _strong_components(nodes, directed)),
            key=lambda g: (-len(g), g[0]),
        )
        strong_sizes = [len(group) for group in strong]
        report["strong_components"] = {
            "count": len(strong),
            "singleton_count": strong_sizes.count(1),
            "size_histogram": _size_histogram(strong_sizes),
            "largest": [
                {"size": len(group), "sample_entity_keys": group[:_COMPONENT_SAMPLE]}
                for group in strong[:top]
            ],
        }
    return report


def _gap_reason(
    key: str, attached: set[str], self_linked: set[str], touched: set[str]
) -> str:
    if key in attached:
        return GAP_OUTSIDE_COHORT_ONLY
    if key in self_linked:
        return GAP_SELF_LINKS_ONLY
    if key in touched:
        return GAP_EXCLUDED_PREDICATES_ONLY
    return GAP_NO_LIVE_EDGES


def _dominant(kinds: Counter[str] | None) -> str:
    if not kinds:
        return _UNKNOWN_SOURCE_KIND
    return min(kinds.items(), key=lambda item: (-item[1], item[0]))[0]


def _percentage(part: int, whole: int) -> float | None:
    return round(100.0 * part / whole, 2) if whole else None


def _size_histogram(sizes: Iterable[int]) -> dict[str, int]:
    """Component counts by size bucket: 1, 2, 3-4, 5-8, and so on."""
    buckets: Counter[tuple[int, int]] = Counter()
    for size in sizes:
        low = high = 1
        while high < size:
            low, high = high + 1, high * 2
        buckets[(low, high)] += 1
    return {
        (str(low) if low == high else f"{low}-{high}"): count
        for (low, high), count in sorted(buckets.items())
    }


def _strong_components(
    nodes: frozenset[str], edges: Mapping[str, set[str]]
) -> list[list[str]]:
    """Tarjan's algorithm, iterative so a long chain cannot overflow the stack."""
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    on_stack: set[str] = set()
    stack: list[str] = []
    out: list[list[str]] = []
    counter = 0
    for start in sorted(nodes):
        if start in index:
            continue
        work: list[tuple[str, Iterable[str]]] = [
            (start, iter(sorted(edges.get(start, ()))))
        ]
        index[start] = low[start] = counter
        counter += 1
        stack.append(start)
        on_stack.add(start)
        while work:
            node, successors = work[-1]
            advanced = False
            for succ in successors:
                if succ not in index:
                    index[succ] = low[succ] = counter
                    counter += 1
                    stack.append(succ)
                    on_stack.add(succ)
                    work.append((succ, iter(sorted(edges.get(succ, ())))))
                    advanced = True
                    break
                if succ in on_stack:
                    low[node] = min(low[node], index[succ])
            if advanced:
                continue
            work.pop()
            if work:
                parent_node = work[-1][0]
                low[parent_node] = min(low[parent_node], low[node])
            if low[node] == index[node]:
                group: list[str] = []
                while True:
                    member = stack.pop()
                    on_stack.discard(member)
                    group.append(member)
                    if member == node:
                        break
                out.append(group)
    return out


__all__ = [
    "DEFAULT_EXCLUDED_PREDICATES",
    "GAP_EXCLUDED_PREDICATES_ONLY",
    "GAP_NO_LIVE_EDGES",
    "GAP_OUTSIDE_COHORT_ONLY",
    "GAP_SELF_LINKS_ONLY",
    "STATS_REPORTS",
    "STATS_SCAN_MAX",
    "GraphClaimScan",
    "GraphCohort",
    "GraphCohortSelector",
    "GraphStatsResult",
    "cohort_label_keys",
    "cohort_rows",
    "connectivity_report",
    "head_revision",
    "require_head_revision",
    "scan_claims",
    "select_cohort",
]
