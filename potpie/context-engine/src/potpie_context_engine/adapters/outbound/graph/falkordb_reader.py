"""FalkorDB implementation of :class:`ClaimQueryPort`.

Parity with :class:`InMemoryClaimQueryStore`: same canonical ``:RELATES_TO``
claim shape, filters and ``ClaimRow`` output. The adapter shares its scan query,
row decoding and hydrated predicates with the other native readers. Temporal
comparisons use parsed instants before ranking and limiting, so legacy ISO
offsets never rely on Cypher string ordering.

Structural filters and the row limit run inside FalkorDB, through the query
``falkordb_claim_cypher`` builds for each read. Validity and exact text are
checked on the hydrated rows, so a read fetches a little more than its limit
and widens the fetch when those checks drop too many rows.

``fact_query`` ranks by embedding when an embedder is wired. The vector index
cuts its nearest ``k`` of the whole graph before a read's filters run, so the
adapter asks it only when that is the cheaper way to a full page: a read that
names entities, claims or records, or whose predicates match a small share of
its pot's own graph, ranks its matching claims exactly inside FalkorDB instead,
as does a graph without the index and a read whose neighbours did not fill the
page.
Without an embedder, or when no claim carries a vector, it falls back to the
labeled lexical scorer so local/dev profiles still return useful rows.
"""

from __future__ import annotations

import heapq
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping
from datetime import datetime, timezone
from typing import Any


from potpie_context_engine.core.ports.claim_query import (
    ClaimQueryFilter,
    AllowedSources,
    ClaimRow,
)
from potpie_context_engine.core.search_profile import (
    annotate,
    defer_plan,
    profile_claim_lookup,
    statement,
)

from potpie_context_engine.adapters.outbound.graph.canonical_claim_query import (
    FIND_CLAIMS_CYPHER,
    allowed_params,
    claim_matches_post_filter,
    claim_tie_key,
    embedding_score,
    row_from_record,
    stamp_scored_rows,
    stamp_similarity,
    vector_candidate_k,
    vector_filter_is_selective,
    visible_only,
)
from potpie_context_engine.adapters.outbound.graph.falkordb_claim_cypher import (
    PREDICATE_COUNTS_CYPHER,
    build_claims_query,
    build_vector_query,
    one_pot_per_graph,
    scoped_entity_cypher,
)
from potpie_context_engine.adapters.outbound.graph.claim_text_tokens import (
    indexed_needles,
)
from potpie_context_engine.adapters.outbound.graph.falkordb_pots import (
    NO_GRAPH,
    FalkorDBGraphProvider,
    existing_indexes,
    read_query,
)
from potpie_context_engine.adapters.outbound.graph.falkordb_text_tokens import (
    READY,
    text_tokens_state,
)
from potpie_context_engine.adapters.outbound.graph.falkordb_writer import (
    _records_from_result,
)

from potpie_context_engine.domain.ports.embedder import EmbedderPort
from potpie_context_engine.domain.ports.settings import ContextEngineSettingsPort

_ENTITY_PROPERTIES_CYPHER = """
MATCH (e:Entity {group_id: $gid})
WHERE e.entity_key = $key AND coalesce(e.retired,false)=false
RETURN properties(e) AS props
LIMIT 1
"""
_ENTITY_LABELS_CYPHER = (
    "MATCH (e:Entity {group_id:$gid}) WHERE e.entity_key IN $keys "
    "AND ($include_retired OR coalesce(e.retired,false)=false) "
    "RETURN e.entity_key AS key,labels(e) AS labels"
)
_ENTITY_PROPERTIES_MANY_CYPHER = "MATCH (e:Entity {group_id: $gid}) WHERE e.entity_key IN $keys AND ($include_retired OR coalesce(e.retired,false)=false) RETURN e.entity_key AS key, properties(e) AS props"

# GRAPH.PROFILE executes even writes. Only reads this adapter wrote can be
# replayed: these templates, and the queries ``build_claims_query`` assembles
# from its own fragments. Neither the caller nor an exported trace supplies
# Cypher.
_PROFILE_READS = frozenset(
    scoped_entity_cypher(cypher, per_pot=per_pot)
    for per_pot in (False, True)
    for cypher in (
        FIND_CLAIMS_CYPHER,
        _ENTITY_LABELS_CYPHER,
        _ENTITY_PROPERTIES_CYPHER,
        _ENTITY_PROPERTIES_MANY_CYPHER,
    )
)

#: Rows fetched beyond a read's limit, so the validity and text checks that
#: run on hydrated rows rarely force a second, wider fetch.
_FETCH_MARGIN_MIN = 16
_FETCH_GROWTH = 4

#: The claim vector index, as ``falkordb_pots.existing_indexes`` reports it.
#: Only pots large enough to need one have it; see ``falkordb_pots``.
_VECTOR_INDEX = ("RELATIONSHIP", "RELATES_TO", "fact_embedding")

#: How long a graph's answer to "do you have a vector index?" is reused.
_VECTOR_INDEX_TTL_S = 300.0

#: How long a vector index that refused a query is left alone. FalkorDB lists
#: an index while it is still being built and refuses queries on it until it
#: is done, which takes seconds to minutes on a pot that just grew large
#: enough to get one.
_VECTOR_INDEX_RETRY_S = 5.0

#: How long a pot's claims-per-predicate counts steer the choice between the
#: vector index and exact ranking. A stale count costs time, never rows.
_CLAIM_COUNT_TTL_S = 300.0
_CLAIM_COUNT_CACHE = 4096

#: Neighbours asked of the index per row of the page, once scaled by the share
#: of the pot the read's predicates match: twice what an even spread would need.
_INDEX_COVERAGE = 2

#: Query texts whose embedding is kept. One resolve asks several readers the
#: same question, and each would otherwise embed it again.
_QUERY_EMBEDDING_CACHE = 256
_READ_OPERATORS = frozenset(
    (
        "Results",
        "Project",
        "Filter",
        "All Node Scan",
        "Node By Label Scan",
        "Node By Index Scan",
        "Edge By Index Scan",
        "Conditional Traverse",
        "Conditional Variable Length Traverse",
        "Expand Into",
        "ProcedureCall",
        "Cartesian Product",
        "Apply",
        "Argument",
        "Aggregate",
        "Limit",
        "Sort",
        "Semi Apply",
        "Distinct",
        "Unwind",
    )
)


def _profile_operators(graph, cypher, params):
    def walk(op, depth):
        # Operator arguments can contain literal binding values. Unknown
        # labels retain their place and counters, never their raw text.
        node = {
            "depth": depth,
            "operator": op.name if op.name in _READ_OPERATORS else "Other",
        }
        if op.profile_stats is not None:
            node.update(rows=op.records_produced, db_ms=op.execution_time)
        yield node
        for child in op.children:
            yield from walk(child, depth + 1)

    return walk(graph.profile(cypher, params=params).structured_plan, 0)


#: When a read filters by source, the vector query asks for this many
#: neighbours at most; see ``_filtered_candidate_k``.
_VECTOR_K_FILTERED_CAP = 5000

#: How many times the caller's k a filtered vector query asks for.
_VECTOR_K_FILTERED_FACTOR = 20


def _filtered_candidate_k(k: int) -> int:
    """More neighbours when a read filters by source, since the index cuts
    its top k before the query's filter runs.

    The share of the pot the read allows is unknown, so k grows twentyfold:
    enough for a read allowing one source in twenty. Bounded at
    ``_VECTOR_K_FILTERED_CAP``, so a read allowing a smaller share may still
    return a short page.
    """
    return min(max(k, _VECTOR_K_FILTERED_CAP), k * _VECTOR_K_FILTERED_FACTOR)


def _filtering(
    cypher: str, params: dict[str, Any], allowed: AllowedSources | None, *elements: str
) -> str:
    """``cypher`` leaving out what ``allowed`` hides, when the read filters."""
    if allowed is None:
        return cypher
    params.update(allowed_params(allowed))
    return visible_only(cypher, *elements)


def _distance_to_similarity(distance: float) -> float:
    """FalkorDB vector queries return distance; readers expect similarity."""
    return max(0.0, min(1.0, 1.0 - distance))


class FalkorDBClaimQueryStore:
    """:class:`ClaimQueryPort` over canonical ``:RELATES_TO`` edges in FalkorDB.

    Leaves out what the read's allowed sources do not show inside its queries.
    """

    hides_in_query = True

    def __init__(
        self,
        settings: ContextEngineSettingsPort,
        *,
        graph: Any | None = None,
        graph_provider: Callable[[str], Any] | None = None,
        embedder: EmbedderPort | None = None,
    ) -> None:
        self._settings = settings
        self._graph = graph  # one graph for every pot, injectable for unit tests
        self._graph_provider = graph_provider  # pot graphs shared by the container
        self._embedder = embedder
        self._per_pot = one_pot_per_graph(graph, graph_provider)
        self._lock = threading.Lock()
        self._embeddings: OrderedDict[str, list[float]] = OrderedDict()
        self._vector_indexed: OrderedDict[str, tuple[bool, float]] = OrderedDict()
        self._claim_counts: OrderedDict[str, tuple[dict[str, int], float]] = (
            OrderedDict()
        )
        self._text_indexed: OrderedDict[str, tuple[bool, float]] = OrderedDict()

    @property
    def match_mode(self) -> str:
        return "vector" if self._embedder is not None else "lexical"

    @property
    def scores_calibrated(self) -> bool:
        """Whether query scores come from an embedder whose scale was measured."""
        return bool(
            self._embedder is not None and getattr(self._embedder, "calibrated", False)
        )

    def _get_graph(self, pot_id: str) -> Any:
        if self._graph is not None:
            return self._graph
        if self._graph_provider is None:
            self._graph_provider = FalkorDBGraphProvider(self._settings)
        return self._graph_provider(pot_id)

    def close(self) -> None:
        self._graph = None

    def _query(
        self,
        operation: str,
        cypher: str,
        params: dict[str, Any],
        *,
        pot_id: str,
        replayable: bool = False,
    ) -> Any:
        graph = self._get_graph(pot_id)
        with statement("falkordb", operation, cypher, bindings=params) as span:
            result = read_query(graph, cypher, params)
            if span:
                span.set_attribute(
                    "rows_returned", len(getattr(result, "result_set", None) or ())
                )
                # run_time_ms parses an optional statistics string and returns
                # zero when absent. Neither missing nor malformed timing means
                # the successful retrieval failed or took zero milliseconds.
                try:
                    db_ms = getattr(result, "run_time_ms", None)
                except (IndexError, TypeError, ValueError):
                    db_ms = None
                if isinstance(db_ms, (int, float)) and db_ms > 0:
                    span.set_attribute("db_ms", db_ms)
                # GRAPH.PROFILE creates the key it is given, so a pot with no
                # graph has no plan to replay.
                if result is not NO_GRAPH and (replayable or cypher in _PROFILE_READS):
                    defer_plan(
                        "replayed_actual",
                        lambda: _profile_operators(graph, cypher, params),
                    )
            return result

    @profile_claim_lookup
    def find_claims(self, filter_: ClaimQueryFilter) -> list[ClaimRow]:
        if filter_.limit == 0:
            return []
        query_time = filter_.as_of or datetime.now(timezone.utc)
        if filter_.fact_query and self._embedder is not None:
            rows = self._find_claims_vector(filter_, query_time=query_time)
            wanted = (
                filter_.limit
                if filter_.limit is not None and filter_.limit > 0
                else None
            )
            if rows and wanted is not None and len(rows) >= wanted:
                return rows
            if rows:
                # Claims stored without a vector are never ranked; without a
                # limit every text match among them joins the answer.
                try:
                    extra = self._text_matches(
                        filter_,
                        query_time,
                        None if wanted is None else wanted - len(rows),
                        rows,
                    )
                except Exception:  # noqa: BLE001 - the vector hits still stand
                    annotate(fallback_reason="text_match_error")
                    extra = []
                # One page ordered by similarity, as the filter promises.
                return sorted(
                    rows + extra,
                    key=lambda row: (
                        -row.properties["semantic_similarity"],
                        claim_tie_key(row),
                    ),
                )

        limit = (
            filter_.limit if filter_.limit is not None and filter_.limit > 0 else None
        )
        # Lexical ranking scores every matching claim, so it cannot be cut
        # short inside the query.
        rows = [
            row
            for _, row in self._fetch(
                filter_,
                query_time=query_time,
                limit=None if filter_.fact_query else limit,
            )
        ]
        annotate(
            match_mode="lexical" if filter_.fact_query else "filter",
            rows_after_filter=len(rows),
        )
        if filter_.fact_query:
            rows = stamp_similarity(rows, filter_.fact_query)
        return rows if limit is None else rows[:limit]

    def _text_matches(
        self,
        filter_: ClaimQueryFilter,
        query_time: datetime,
        slots: int | None,
        ranked: list[ClaimRow],
    ) -> list[ClaimRow]:
        """Claims whose text matches, for a ranked page that came back short.

        ``slots`` None asks for every match.

        Claims stored without a vector, such as those written before claims
        were embedded, are never ranked. One whose text matches the query
        still belongs on a page the vector ranking left room on.
        """
        assert filter_.fact_query is not None
        seen = {row.record_id or row.claim_key for row in ranked}
        # Scores every candidate, as the lexical read does, but stamps only
        # the few that fill the page.
        scored = (
            (embedding_score(row.fact, filter_.fact_query), row)
            for _, row in self._fetch(filter_, query_time=query_time, limit=None)
            if (row.record_id or row.claim_key) not in seen
        )
        positive = (pair for pair in scored if pair[0] > 0)

        def order(pair: tuple[float, ClaimRow]) -> tuple[float, tuple[str, ...]]:
            # Ties break on the claim key, not on the backend's scan order.
            return (-pair[0], claim_tie_key(pair[1]))

        matches = stamp_scored_rows(
            sorted(positive, key=order)
            if slots is None
            else heapq.nsmallest(slots, positive, key=order),
            lexical=True,
        )
        annotate(text_matches=len(matches))
        return matches

    def _fetch(
        self,
        filter_: ClaimQueryFilter,
        *,
        query_time: datetime,
        limit: int | None,
        embedding: list[float] | None = None,
    ) -> list[tuple[float | None, ClaimRow]]:
        """Up to ``limit`` claims that pass every filter, with their distance.

        Stored ISO offsets do not sort by instant and exact text spans several
        fields, so those checks run on hydrated rows. The query therefore
        fetches a margin beyond ``limit`` and, when the checks leave the page
        short while more rows exist, fetches again with a limit sized by the
        share of rows that passed.
        """
        fetch = None
        if limit is not None:
            fetch = limit
            if _checks_hydrated_rows(filter_):
                fetch += max(limit // 4, _FETCH_MARGIN_MIN)
        text_index = (
            self._per_pot
            and indexed_needles(filter_.exact_text_in) is not None
            and self._has_text_index(filter_.pot_id)
        )
        while True:
            query = build_claims_query(
                filter_,
                per_pot=self._per_pot,
                limit=fetch,
                embedding=embedding,
                text_index=text_index,
            )
            records = _records_from_result(
                self._query(
                    "claim_match" if embedding is None else "claim_rank",
                    query.cypher,
                    query.params,
                    pot_id=filter_.pot_id,
                    replayable=True,
                )
            )
            rows = []
            for rec in records:
                row = row_from_record(rec)
                if claim_matches_post_filter(row, filter_, query_time=query_time):
                    rows.append((rec.get("score"), row))
            if fetch is None or len(records) < fetch or len(rows) >= (limit or 0):
                return rows if limit is None else rows[:limit]
            # Widen by the share of this page that passed the checks, with a
            # quarter to spare; at most fourfold, when nearly nothing passed.
            wanted = -(-5 * (limit or 0) * len(records) // (4 * max(len(rows), 1)))
            fetch = max(fetch + _FETCH_MARGIN_MIN, min(fetch * _FETCH_GROWTH, wanted))

    def _embed_query(self, text: str) -> list[float]:
        assert self._embedder is not None
        with self._lock:
            cached = self._embeddings.get(text)
            if cached is not None:
                self._embeddings.move_to_end(text)
                return cached
        vector = [float(x) for x in self._embedder.embed(text)]
        with self._lock:
            self._embeddings[text] = vector
            while len(self._embeddings) > _QUERY_EMBEDDING_CACHE:
                self._embeddings.popitem(last=False)
        return vector

    def _has_vector_index(self, pot_id: str) -> bool:
        graph = self._get_graph(pot_id)
        name = str(getattr(graph, "name", ""))
        now = time.monotonic()
        with self._lock:
            known = self._vector_indexed.get(name)
        if known is not None and known[1] > now:
            return known[0]
        try:
            indexed = _VECTOR_INDEX in (existing_indexes(graph) or ())
        except Exception:  # noqa: BLE001 - exact ranking needs no index
            indexed = False
        self._remember_vector_index(name, indexed, now + _VECTOR_INDEX_TTL_S)
        return indexed

    def _remember_vector_index(self, name: str, indexed: bool, until: float) -> None:
        with self._lock:
            self._vector_indexed[name] = (indexed, until)
            self._vector_indexed.move_to_end(name)
            while len(self._vector_indexed) > _CLAIM_COUNT_CACHE:
                self._vector_indexed.popitem(last=False)

    def _skip_vector_index(self, pot_id: str) -> None:
        name = str(getattr(self._get_graph(pot_id), "name", ""))
        self._remember_vector_index(
            name, False, time.monotonic() + _VECTOR_INDEX_RETRY_S
        )

    def _has_text_index(self, pot_id: str) -> bool:
        """Whether every claim of the pot carries indexed exact-text tokens."""
        now = time.monotonic()
        with self._lock:
            known = self._text_indexed.get(pot_id)
        if known is not None and known[1] > now:
            return known[0]
        try:
            ready = text_tokens_state(self._get_graph(pot_id), pot_id) == READY
        except Exception:  # noqa: BLE001 - the read looks at claim text instead
            ready = False
        with self._lock:
            self._text_indexed[pot_id] = (ready, now + _VECTOR_INDEX_TTL_S)
            self._text_indexed.move_to_end(pot_id)
            while len(self._text_indexed) > _CLAIM_COUNT_CACHE:
                self._text_indexed.popitem(last=False)
        return ready

    def _predicate_counts(self, pot_id: str) -> Mapping[str, int] | None:
        """Claims per predicate in ``pot_id``'s own graph; None when unknown."""
        now = time.monotonic()
        with self._lock:
            known = self._claim_counts.get(pot_id)
        if known is not None and known[1] > now:
            return known[0]
        try:
            records = _records_from_result(
                self._query("claim_counts", PREDICATE_COUNTS_CYPHER, {}, pot_id=pot_id)
            )
            counts = {str(rec["name"]): int(rec["n"]) for rec in records}
        except Exception:  # noqa: BLE001 - the counts only steer; the read goes on
            return None
        with self._lock:
            self._claim_counts[pot_id] = (counts, now + _CLAIM_COUNT_TTL_S)
            self._claim_counts.move_to_end(pot_id)
            while len(self._claim_counts) > _CLAIM_COUNT_CACHE:
                self._claim_counts.popitem(last=False)
        return counts

    def _index_k(self, filter_: ClaimQueryFilter, limit: int) -> int | None:
        """How many neighbours to ask the vector index for; None to rank exactly.

        The index returns its nearest ``k`` of the whole graph, and the read's
        filters run afterwards. Exact ranking costs one distance per matching
        claim; the index costs about as much per neighbour. A read that names
        entities, claims or records matches few claims and ranks them exactly.
        In a pot's own graph the share of claims carrying the read's
        predicates sets ``k``, and a read that matches fewer claims than that
        ranks them exactly too, which also guarantees a full page.
        """
        if (
            filter_.subject_key_in
            or filter_.object_key_in
            or filter_.claim_key_in
            or filter_.record_id_in
            or filter_.mutation_id_in
        ):
            return None
        if not self._has_vector_index(filter_.pot_id):
            return None
        k = vector_candidate_k(limit, selective=vector_filter_is_selective(filter_))
        matching = None
        if self._per_pot and filter_.predicate_in:
            counts = self._predicate_counts(filter_.pot_id)
            if counts is not None:
                matching = sum(
                    counts.get(name, 0) for name in set(filter_.predicate_in)
                )
                if matching == 0:
                    return None
                page = limit + max(limit // 4, _FETCH_MARGIN_MIN)
                k = -(-_INDEX_COVERAGE * page * sum(counts.values()) // matching)
        if filter_.allowed is not None:
            k = _filtered_candidate_k(k)
        if matching is not None and matching <= k:
            return None
        return k

    def _find_claims_vector(
        self,
        filter_: ClaimQueryFilter,
        *,
        query_time: datetime,
    ) -> list[ClaimRow]:
        assert filter_.fact_query is not None
        # ``None`` (or a negative limit) asks for every match, as the lexical
        # read returns; only exact ranking can promise all of them.
        limit = (
            filter_.limit if filter_.limit is not None and filter_.limit > 0 else None
        )
        reason = "embedding_error"
        try:
            embedding = self._embed_query(filter_.fact_query)
            reason = "vector_query_error"
            scored: list[tuple[float, ClaimRow]] = []
            k = self._index_k(filter_, limit) if limit is not None else None
            if k is not None:
                from redis.exceptions import ResponseError

                try:
                    scored = self._nearest_by_index(
                        filter_, embedding, limit=limit, k=k, query_time=query_time
                    )
                except ResponseError:
                    # The index is listed but not usable yet. Exact ranking
                    # needs no index, so the read stays a semantic one.
                    annotate(vector_index="unavailable")
                    self._skip_vector_index(filter_.pot_id)
            if limit is None or len(scored) < limit:
                # The index cuts its top k before the read's filters run, and
                # in a shared graph before the pot filter too, so a short page
                # says nothing about the pot. Rank its matching claims exactly.
                annotate(ranking="exact")
                try:
                    exact = [
                        (_distance_to_similarity(float(distance)), row)
                        for distance, row in self._fetch(
                            filter_,
                            query_time=query_time,
                            limit=limit,
                            embedding=embedding,
                        )
                        if distance is not None
                    ]
                except Exception:
                    # The index's hits are still a semantic answer.
                    if not scored:
                        raise
                    annotate(fallback_reason="exact_ranking_error")
                    exact = []
                # Exact ranking sees every claim the index saw. Should it ever
                # return fewer, the index's neighbours are the better answer.
                if len(exact) >= len(scored):
                    scored = exact
        except Exception:
            annotate(fallback_reason=reason)
            return []
        if scored:
            annotate(match_mode="vector", rows_after_filter=len(scored))
        else:
            annotate(fallback_reason="no_vector_hits")
        # Ties break on the claim key, not on the index's or scan's order.
        scored.sort(key=lambda pair: (-pair[0], claim_tie_key(pair[1])))
        return stamp_scored_rows(scored[:limit])

    def _nearest_by_index(
        self,
        filter_: ClaimQueryFilter,
        embedding: list[float],
        *,
        limit: int,
        k: int,
        query_time: datetime,
    ) -> list[tuple[float, ClaimRow]]:
        """Up to ``limit`` of the index's nearest ``k`` that pass every filter.

        FalkorDBLite 4.18.3 corrupts memory when concatenating claim identity
        fields inside ANY, and stored ISO offsets do not sort by instant, so
        text and validity are checked after hydration, and labels with one
        batched entity lookup. The page fetched is therefore a little wider
        than ``limit``, and widens when those checks leave it short.
        """
        annotate(candidate_k=k)
        label_filtered = bool(
            filter_.subject_label
            or filter_.object_label
            or filter_.endpoint_label
            or not filter_.include_retired
        )
        fetch = limit + max(limit // 4, _FETCH_MARGIN_MIN)
        while True:
            query = build_vector_query(
                filter_,
                per_pot=self._per_pot,
                k=k,
                embedding=embedding,
                limit=fetch if fetch < k else None,
            )
            records = _records_from_result(
                self._query(
                    "claim_vector",
                    query.cypher,
                    query.params,
                    pot_id=filter_.pot_id,
                    replayable=True,
                )
            )
            scored = []
            for rec in records:
                row = row_from_record(rec)
                if claim_matches_post_filter(row, filter_, query_time=query_time):
                    scored.append(
                        (_distance_to_similarity(float(rec.get("score", 1.0))), row)
                    )
            if label_filtered:
                scored = self._filter_by_entity_labels(filter_, scored)
            if len(scored) >= limit or fetch >= k or len(records) < fetch:
                return scored
            fetch *= _FETCH_GROWTH

    def _filter_by_entity_labels(
        self,
        filter_: ClaimQueryFilter,
        scored: list[tuple[float, ClaimRow]],
    ) -> list[tuple[float, ClaimRow]]:
        keys = {row.subject_key for _, row in scored if row.subject_key}
        keys |= {row.object_key for _, row in scored if row.object_key}
        labels = self._entity_labels(
            pot_id=filter_.pot_id,
            entity_keys=keys,
            include_retired=filter_.include_retired,
        )

        def keep(row: ClaimRow) -> bool:
            if not filter_.include_retired and (
                row.subject_key not in labels or row.object_key not in labels
            ):
                return False
            if filter_.subject_label is not None and filter_.subject_label not in (
                labels.get(row.subject_key) or ()
            ):
                return False
            if filter_.object_label is not None and filter_.object_label not in (
                labels.get(row.object_key) or ()
            ):
                return False
            if filter_.endpoint_label is not None and not any(
                filter_.endpoint_label in (labels.get(key) or ())
                for key in (row.subject_key, row.object_key)
            ):
                return False
            return True

        return [(score, row) for score, row in scored if keep(row)]

    def entity_labels(
        self,
        *,
        pot_id: str,
        entity_keys: Iterable[str],
        allowed: AllowedSources | None = None,
    ) -> Mapping[str, tuple[str, ...]]:
        return self._entity_labels(
            pot_id=pot_id, entity_keys=entity_keys, allowed=allowed
        )

    def _entity_labels(
        self,
        *,
        pot_id: str,
        entity_keys: Iterable[str],
        include_retired: bool = False,
        allowed: AllowedSources | None = None,
    ) -> Mapping[str, tuple[str, ...]]:
        keys = list(entity_keys)
        if not keys:
            return {}
        params = {"gid": pot_id, "keys": keys, "include_retired": include_retired}
        cypher = _filtering(self._scoped(_ENTITY_LABELS_CYPHER), params, allowed, "e")
        result = self._query("entity_labels", cypher, params, pot_id=pot_id)
        return {
            rec["key"]: tuple(lbl for lbl in (rec["labels"] or []))
            for rec in _records_from_result(result)
        }

    def _scoped(self, cypher: str) -> str:
        return scoped_entity_cypher(cypher, per_pot=self._per_pot)

    def entity_properties_many(
        self,
        *,
        pot_id: str,
        entity_keys: Iterable[str],
        allowed: AllowedSources | None = None,
        include_retired: bool = False,
    ) -> dict[str, dict[str, Any]]:
        keys = list(entity_keys)
        if not keys:
            return {}
        params = {"gid": pot_id, "keys": keys, "include_retired": include_retired}
        cypher = _filtering(
            self._scoped(_ENTITY_PROPERTIES_MANY_CYPHER), params, allowed, "e"
        )
        records = _records_from_result(
            self._query("entity_properties_many", cypher, params, pot_id=pot_id)
        )
        return {rec["key"]: _public_entity_properties(rec["props"]) for rec in records}

    def entity_properties(
        self, *, pot_id: str, entity_key: str, allowed: AllowedSources | None = None
    ) -> dict[str, Any]:
        params = {"gid": pot_id, "key": entity_key}
        cypher = _filtering(
            self._scoped(_ENTITY_PROPERTIES_CYPHER), params, allowed, "e"
        )
        result = self._query("entity_properties", cypher, params, pot_id=pot_id)
        records = _records_from_result(result)
        if not records:
            return {}
        props = records[0].get("props")
        return _public_entity_properties(props)


def _checks_hydrated_rows(filter_: ClaimQueryFilter) -> bool:
    """Whether ``claim_matches_post_filter`` can drop a row the query returned."""
    return bool(
        not filter_.include_invalidated
        or filter_.valid_at_after is not None
        or filter_.valid_at_before is not None
        or filter_.environment_in
        or filter_.truth_in
        or filter_.exact_text_in
        or filter_.exact_text_pattern
    )


def _public_entity_properties(props: Any) -> dict[str, Any]:
    if not isinstance(props, Mapping):
        return {}
    return {
        key: value
        for key, value in props.items()
        if key != "__potpie_snapshot_properties_v2"
    }


__all__ = ["FalkorDBClaimQueryStore"]
