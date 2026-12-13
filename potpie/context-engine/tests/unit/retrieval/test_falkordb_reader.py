"""Unit tests for the FalkorDB ClaimQueryPort adapter.

No live FalkorDB: an injected fake graph returns canned ``result_set`` rows so
we exercise param-building, row parsing (reusing ``_row_from_record``), the
fact_query token-overlap stamping + ordering, limit truncation, and
``entity_labels`` — mirroring ``test_neo4j_claim_query`` for parity.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from redis.exceptions import ResponseError

from potpie_context_engine.core.ports.claim_query import ClaimQueryFilter

from potpie_context_engine.adapters.outbound.graph.falkordb_pots import (
    FalkorDBGraphProvider,
)
from potpie_context_engine.adapters.outbound.graph.falkordb_reader import (
    FalkorDBClaimQueryStore,
)


pytestmark = pytest.mark.unit


class _FakeResult:
    def __init__(self, header, result_set):
        self.header = header
        self.result_set = result_set


class _FakeGraph:
    def __init__(self, header, result_set):
        self._header = header
        self._result_set = result_set
        self.captured: list[tuple[str, dict]] = []

    def ro_query(self, cypher, params=None):
        self.captured.append((cypher, params or {}))
        return _FakeResult(self._header, self._result_set)


def _props_graph(*prop_dicts):
    return _FakeGraph(header=[[1, "props"]], result_set=[[p] for p in prop_dicts])


class _FakeEmbedder:
    name = "fake-embedder"
    dimensions = 3

    def embed(self, text: str) -> tuple[float, ...]:
        return (0.1, 0.2, 0.3)

    def embed_many(self, texts):
        return [self.embed(t) for t in texts]


class _FailingEmbedder:
    name = "failing-embedder"
    dimensions = 384

    def embed(self, text: str) -> tuple[float, ...]:
        raise RuntimeError("model unavailable")

    def embed_many(self, texts):
        raise RuntimeError("model unavailable")


def test_find_claims_builds_params_and_parses_rows() -> None:
    graph = _props_graph(
        {
            "group_id": "p1",
            "name": "DEPENDS_ON",
            "subject_key": "service:web",
            "object_key": "service:auth",
            "valid_at": "2026-02-01T00:00:00+00:00",
            "evidence_strength": "attested",
        }
    )
    store = FalkorDBClaimQueryStore(settings=object(), graph=graph)  # type: ignore[arg-type]
    rows = store.find_claims(
        ClaimQueryFilter(
            pot_id="p1",
            predicate_in=("DEPENDS_ON",),
            as_of=datetime(2026, 3, 1, tzinfo=timezone.utc),
            limit=10,
        )
    )
    assert len(rows) == 1
    assert rows[0].predicate == "DEPENDS_ON"
    assert rows[0].subject_key == "service:web"
    cypher, params = graph.captured[0]
    assert params["gid"] == "p1"
    assert params["preds"] == ["DEPENDS_ON"]
    # Only the filters the read sets are written, so FalkorDB can lead with an
    # index; validity is checked after hydration, on a page a little wider
    # than the limit.
    assert set(params) == {"gid", "preds", "limit"}
    assert params["limit"] > 10
    assert "IS NULL" not in cypher
    assert "LIMIT $limit" in cypher


def test_public_readers_hide_snapshot_encoding_metadata() -> None:
    claim_graph = _props_graph(
        {
            "group_id": "p1",
            "name": "USES",
            "subject_key": "a",
            "object_key": "b",
            "__potpie_snapshot_properties_v2": '{"nested":"{\\"x\\":1}"}',
        }
    )
    claims = FalkorDBClaimQueryStore(settings=object(), graph=claim_graph)  # type: ignore[arg-type]
    row = claims.find_claims(ClaimQueryFilter(pot_id="p1"))[0]
    assert "__potpie_snapshot_properties_v2" not in row.properties

    entity_graph = _props_graph(
        {"name": "A", "__potpie_snapshot_properties_v2": '{"nested":"{}"}'}
    )
    entities = FalkorDBClaimQueryStore(settings=object(), graph=entity_graph)  # type: ignore[arg-type]
    assert entities.entity_properties(pot_id="p1", entity_key="a") == {"name": "A"}


def test_find_claims_hydrates_v15_metadata_from_rows() -> None:
    graph = _props_graph(
        {
            "group_id": "p1",
            "name": "DEPLOYED_TO",
            "subject_key": "service:web",
            "object_key": "environment:prod",
            "valid_at": "2026-02-01T00:00:00+00:00",
            "valid_until": "2026-05-01T00:00:00+00:00",
            "claim_key": "claim:p1:deploy:web:prod",
            "subgraph": "infra_topology",
            "truth": "source_observation",
            "confidence": 1.0,
            "description": "web is deployed to prod",
            "environment": "prod",
            "observed_at": "2026-02-02T00:00:00+00:00",
            "mutation_id": "mut-2",
            "source_refs": ["repo:x:k8s.yaml"],
            "evidence": [
                {"source_ref": "repo:x:k8s.yaml", "authority": "repository_metadata"}
            ],
            "graph_contract_version": "1.5",
            "ontology_version": "2026-06-01",
            "source_system": "kubernetes",
            "source_ref": "repo:x:k8s.yaml",
            "fact": "web is deployed to prod",
            "code_scope": {"service": "web"},
        }
    )
    store = FalkorDBClaimQueryStore(settings=object(), graph=graph)  # type: ignore[arg-type]

    row = store.find_claims(
        ClaimQueryFilter(
            pot_id="p1",
            predicate_in=("DEPLOYED_TO",),
            as_of=datetime(2026, 3, 1, tzinfo=timezone.utc),
            limit=1,
        )
    )[0]

    assert row.claim_key == "claim:p1:deploy:web:prod"
    assert row.subgraph == "infra_topology"
    assert row.truth == "source_observation"
    assert row.evidence_strength == "deterministic"
    assert row.environment == "prod"
    assert row.valid_until == datetime(2026, 5, 1, tzinfo=timezone.utc)
    assert row.source_refs == ("repo:x:k8s.yaml",)
    assert row.evidence == (
        {"source_ref": "repo:x:k8s.yaml", "authority": "repository_metadata"},
    )
    assert row.graph_contract_version == "1.5"
    assert row.ontology_version == "2026-06-01"
    assert "truth" not in row.properties
    assert "environment" not in row.properties
    assert row.properties["code_scope"] == {"service": "web"}


def test_fact_query_stamps_similarity_and_orders() -> None:
    graph = _props_graph(
        {
            "group_id": "p1",
            "name": "X",
            "subject_key": "a",
            "object_key": "b",
            "fact": "connection pool exhausted in checkout",
        },
        {
            "group_id": "p1",
            "name": "X",
            "subject_key": "c",
            "object_key": "d",
            "fact": "unrelated note about logging",
        },
    )
    store = FalkorDBClaimQueryStore(settings=object(), graph=graph)  # type: ignore[arg-type]
    rows = store.find_claims(
        ClaimQueryFilter(pot_id="p1", fact_query="connection pool exhausted")
    )
    assert rows[0].subject_key == "a"
    assert (
        rows[0].properties["semantic_similarity"]
        > rows[1].properties["semantic_similarity"]
    )


def test_fact_query_uses_native_relationship_vector_index_when_embedder_present() -> (
    None
):
    graph = _DispatchGraph(
        vector_rows=[
            [
                {
                    "group_id": "p1",
                    "name": "X",
                    "subject_key": "a",
                    "object_key": "b",
                    "fact": "connection pool exhausted in checkout",
                },
                0.12,
            ]
        ],
        label_rows=[["a", ["Entity"]], ["b", ["Entity"]]],
    )
    store = FalkorDBClaimQueryStore(
        settings=object(), graph=graph, embedder=_FakeEmbedder()
    )  # type: ignore[arg-type]

    rows = store.find_claims(
        ClaimQueryFilter(pot_id="p1", fact_query="connection pool exhausted", limit=1)
    )

    cypher, params = graph.vector_query()
    assert "db.idx.vector.queryRelationships" in cypher
    assert "vecf32($embedding)" in cypher
    # Endpoint-free: no per-hit re-MATCH join, no labels() access, and the
    # embedding is nulled out of the returned props.
    assert "MATCH" not in cypher
    assert "labels(" not in cypher
    assert "fact_embedding: NULL" in cypher
    assert "ORDER BY score ASC" in cypher
    assert params["embedding"] == [0.1, 0.2, 0.3]
    assert params["k"] == 50
    # The page is cut inside the query, a little wider than the read's limit
    # for the checks that run on hydrated rows.
    assert cypher.endswith("LIMIT $limit")
    assert 1 < params["limit"] < params["k"]
    assert rows[0].subject_key == "a"
    assert rows[0].properties["semantic_similarity"] == pytest.approx(0.88)


def test_fact_query_falls_back_to_lexical_when_embedder_fails() -> None:
    graph = _props_graph(
        {
            "group_id": "p1",
            "name": "X",
            "subject_key": "a",
            "object_key": "b",
            "fact": "connection pool exhausted in checkout",
        },
        {
            "group_id": "p1",
            "name": "X",
            "subject_key": "c",
            "object_key": "d",
            "fact": "unrelated note about logging",
        },
    )
    store = FalkorDBClaimQueryStore(
        settings=object(), graph=graph, embedder=_FailingEmbedder()
    )  # type: ignore[arg-type]

    rows = store.find_claims(
        ClaimQueryFilter(pot_id="p1", fact_query="connection pool exhausted")
    )

    assert "db.idx.vector.queryRelationships" not in graph.captured[0][0]
    assert rows[0].subject_key == "a"
    assert rows[0].properties["semantic_similarity"] > 0


def test_limit_truncates() -> None:
    graph = _props_graph(
        *[
            {"group_id": "p1", "name": "X", "subject_key": str(i), "object_key": "o"}
            for i in range(5)
        ]
    )
    store = FalkorDBClaimQueryStore(settings=object(), graph=graph)  # type: ignore[arg-type]
    rows = store.find_claims(
        ClaimQueryFilter(pot_id="p1", predicate_in=("X",), limit=2)
    )
    assert len(rows) == 2


@pytest.mark.parametrize(
    "field",
    (
        "subject_key",
        "object_key",
        "claim_key",
        "fact",
        "description",
        "source_ref",
        "source_refs",
    ),
)
@pytest.mark.parametrize("vector", (False, True))
def test_exact_identity_filters_hydrated_rows_before_limit(field, vector) -> None:
    props = [
        {
            "group_id": "p1",
            "name": "TOUCHED",
            "subject_key": "unrelated",
            "object_key": "repo:example",
        },
        {
            "group_id": "p1",
            "name": "TOUCHED",
            "subject_key": "matched",
            "object_key": "repo:example",
            field: ["https://github.com/acme/example/pull/1"]
            if field == "source_refs"
            else "PR-1",
        },
    ]
    graph = (
        _DispatchGraph(
            [[row, i / 10] for i, row in enumerate(props)],
            [[row["subject_key"], ["Entity"]] for row in props]
            + [[row["object_key"], ["Entity"]] for row in props],
        )
        if vector
        else _props_graph(*props)
    )
    store = FalkorDBClaimQueryStore(
        settings=object(), graph=graph, embedder=_FakeEmbedder() if vector else None
    )  # type: ignore[arg-type]
    rows = store.find_claims(
        ClaimQueryFilter(
            pot_id="p1",
            fact_query="match" if vector else None,
            exact_text_in=("pr-1", "/pull/1"),
            limit=1,
        )
    )
    assert len(rows) == 1
    assert rows[0].subject_key == props[1]["subject_key"]
    # FalkorDBLite corrupts memory matching text inside ANY, so no query
    # uses it. The query only narrows the scan; the hydrated rows decide.
    assert not any(" ANY(" in cypher.upper() for cypher, _ in graph.captured)


@pytest.mark.parametrize(
    ("needles", "in_query"),
    (
        (("pr #42", "pr 42", "/pull/42"), True),
        (("eng-123",), True),
        # Python prints a number, a boolean or an unprintable character its
        # own way, and JSON escapes a quote: the stored JSON cannot say which
        # claims hold these, so every claim is fetched and checked.
        (("42",), False),
        (("true",), False),
        (("a0",), False),
        (("x8",), False),
        (("u20",), False),
        (("t",), False),
        (('say "pr 42"',), False),
        (("caf\u00e9",), False),
    ),
)
def test_exact_text_narrows_the_scan_only_when_the_stored_json_shows_it(
    needles, in_query
) -> None:
    from potpie_context_engine.adapters.outbound.graph.falkordb_claim_cypher import (
        build_claims_query,
    )

    filter_ = ClaimQueryFilter(
        pot_id="p1", predicate_in=("TOUCHED",), exact_text_in=needles
    )
    for per_pot in (True, False):
        query = build_claims_query(filter_, per_pot=per_pot)
        assert ("CONTAINS" in query.cypher) is in_query
        if in_query:
            # Every needle is bound, lowercased; none is written into the text.
            assert all(needle in query.params.values() for needle in needles)
            assert not any(needle in query.cypher for needle in needles)


def test_a_token_index_leads_a_named_record_read_and_keeps_every_filter() -> None:
    from potpie_context_engine.adapters.outbound.graph.falkordb_claim_cypher import (
        build_claims_query,
    )

    needles = ("pr #42", "PR 42", "/pull/42")
    lookup = " IN r.exact_text_tokens"

    def scan(needles=needles, per_pot=True, **scope) -> tuple[str, str, dict]:
        query = build_claims_query(
            ClaimQueryFilter(pot_id="p1", exact_text_in=needles, **scope),
            per_pot=per_pot,
            text_index=True,
        )
        start, _, rest = query.cypher.partition(" WITH ")
        return start, rest, query.params

    start, rest, params = scan(predicate_in=("TOUCHED",))
    assert start.count(lookup) == len(needles)
    assert "r.name IN $preds" in rest and "CONTAINS" not in start + rest
    # Bound, lowercased; no needle is written into the query text.
    assert [params[f"token{i}"] for i in range(3)] == ["pr #42", "pr 42", "/pull/42"]
    # Claims of a named subject, or named by key, still start from those.
    start, rest, _ = scan(subject_key_in=("repo:a",))
    assert "a.entity_key IN $subjects" in start and lookup in rest
    start, rest, _ = scan(claim_key_in=("claim:1",))
    assert "r.claim_key IN $claim_keys" in start and lookup in rest
    # No tokens are stored for a ticket key, a long number, or digits that
    # are not ASCII, and a graph shared by pots has no token index.
    for unindexed in (("eng-123",), ("pr 1234567890123",), ("pr \uff14\uff12",)):
        start, rest, _ = scan(unindexed, predicate_in=("TOUCHED",))
        assert lookup not in start + rest
    start, rest, _ = scan(per_pot=False, predicate_in=("TOUCHED",))
    assert lookup not in start + rest and "CONTAINS" in rest


def test_a_claims_tokens_hold_exactly_the_record_needles_its_text_holds() -> None:
    import random

    from potpie_context_engine.adapters.outbound.graph.claim_text_tokens import (
        indexed_needles,
        text_tokens,
    )
    from potpie_context_engine.application.search_identity import (
        ExactIdentity,
        exact_text_needles,
    )

    assert text_tokens("xpr-420, expr 42 and /pull//pull/9") == [
        "/pull/9",
        "pr 4",
        "pr 42",
        "pr-4",
        "pr-42",
        "pr-420",
    ]
    rng = random.Random(7)
    pieces = ("pr", "issue", "/pull/", "/issues/", " ", "#", ":", "-", "/", "x")
    pieces += ("4", "2", "42", "420", "0", "1234567890123", "\uff14", "', '")
    needles = [
        needle
        for kind in ("pull_request", "issue")
        for value in ("4", "42", "420", "042", "123456789012")
        for needle in indexed_needles(
            exact_text_needles(ExactIdentity(kind, value, value))
        )
    ]
    for _ in range(3000):
        text = "".join(rng.choice(pieces) for _ in range(rng.randrange(1, 12)))
        tokens = set(text_tokens(text))
        assert all((needle in tokens) == (needle in text) for needle in needles), text


def test_a_short_list_of_claim_keys_leads_the_scan_and_keeps_every_filter() -> None:
    from potpie_context_engine.adapters.outbound.graph.falkordb_claim_cypher import (
        build_claims_query,
    )

    def scan(keys: int) -> tuple[str, str]:
        query = build_claims_query(
            ClaimQueryFilter(
                pot_id="p1",
                predicate_in=("USES",),
                claim_key_in=tuple(f"claim:{i}" for i in range(keys)),
            ),
            per_pot=True,
        )
        assert len(query.params["claim_keys"]) == keys
        assert query.params["preds"] == ["USES"]
        indexed, _, filtered = query.cypher.partition(" WITH r, startNode(r)")
        return indexed, filtered

    indexed, filtered = scan(100)
    assert "r.claim_key IN $claim_keys" in indexed
    assert "r.name IN $preds" in filtered
    # FalkorDB checks each claim it scans against the whole list, so a long
    # list starts from the predicates instead.
    indexed, filtered = scan(5000)
    assert "r.name IN $preds" in indexed
    assert "r.claim_key IN $claim_keys" in filtered


class _DispatchGraph:
    """Fake graph with a vector index, whose answers depend on the query."""

    name = "g"

    def __init__(self, vector_rows, label_rows):
        self._vector_rows = vector_rows
        self._label_rows = label_rows
        self.captured: list[tuple[str, dict]] = []

    def ro_query(self, cypher, params=None):
        self.captured.append((cypher, params or {}))
        if "db.indexes()" in cypher:
            return _FakeResult(
                [],
                [
                    ["RELATES_TO", ["fact_embedding"], "RELATIONSHIP"],
                ],
            )
        if "db.idx.vector.queryRelationships" in cypher:
            return _FakeResult([[1, "props"], [1, "score"]], self._vector_rows)
        if "vec.cosineDistance" in cypher:
            return _FakeResult([[1, "props"], [1, "score"]], [])
        return _FakeResult([[1, "key"], [1, "labels"]], self._label_rows)

    def vector_query(self):
        return next(call for call in self.captured if "queryRelationships" in call[0])


class _LimitedVectorGraph(_DispatchGraph):
    """A graph with a vector index whose vector query honours ``$limit``."""

    def ro_query(self, cypher, params=None):
        result = super().ro_query(cypher, params)
        if "queryRelationships" in cypher and "limit" in (params or {}):
            result.result_set = result.result_set[: params["limit"]]
        return result


class _CountingGraph(_DispatchGraph):
    """One pot's graph: it also says how many claims carry each predicate."""

    def __init__(self, *, total, matching):
        super().__init__([], [])
        self._total = total
        self._matching = matching

    def ro_query(self, cypher, params=None):
        if "count(r) AS n" in cypher:
            self.captured.append((cypher, params or {}))
            return _FakeResult(
                [[1, "name"], [1, "n"]],
                [["X", self._matching], ["Y", self._total - self._matching]],
            )
        return super().ro_query(cypher, params)


class _PotProvider(FalkorDBGraphProvider):
    """The engine's provider, which opens one graph per pot, over a fake graph."""

    def __init__(self, graph):
        self._graph = graph

    def __call__(self, pot_id):
        return self._graph


class _LimitedGraph:
    """Fake graph without a vector index that honours ``$limit``."""

    name = "g"

    def __init__(self, rows):
        self._rows = rows
        self.captured: list[tuple[str, dict]] = []

    def ro_query(self, cypher, params=None):
        params = params or {}
        self.captured.append((cypher, params))
        if "db.indexes()" in cypher:
            return _FakeResult([], [])
        rows = self._rows[: params.get("limit", len(self._rows))]
        if "vec.cosineDistance" in cypher:
            return _FakeResult(
                [[1, "props"], [1, "score"]],
                [[row, i / 100] for i, row in enumerate(rows)],
            )
        return _FakeResult([[1, "props"]], [[row] for row in rows])


@pytest.mark.parametrize("ranked", (False, True))
def test_limit_is_filled_when_rows_fail_checks_made_after_hydration(ranked) -> None:
    # The query cannot test validity, so its first page can be all expired
    # claims. The read must widen the page, not return a short one.
    def claim(index, **extra):
        return {
            "group_id": "p1",
            "name": "USES",
            "subject_key": f"s{index}",
            "object_key": "o",
            **extra,
        }

    expired = [claim(i, invalid_at="2026-01-01T00:00:00+00:00") for i in range(40)]
    current = [claim(100 + i) for i in range(5)]
    graph = _LimitedGraph(expired + current)
    store = FalkorDBClaimQueryStore(
        settings=object(), graph=graph, embedder=_FakeEmbedder() if ranked else None
    )  # type: ignore[arg-type]

    rows = store.find_claims(
        ClaimQueryFilter(
            pot_id="p1",
            fact_query="match" if ranked else None,
            as_of=datetime(2026, 3, 1, tzinfo=timezone.utc),
            limit=3,
        )
    )

    assert [row.subject_key for row in rows] == ["s100", "s101", "s102"]
    limits = [p["limit"] for c, p in graph.captured if "RELATES_TO" in c]
    assert limits[0] < 40 < limits[-1]
    if ranked:
        # No vector index: ranked exactly, nearest first, inside the query.
        cypher = graph.captured[-1][0]
        assert "ORDER BY score ASC LIMIT $limit" in cypher
        assert rows[0].properties["semantic_similarity"] == pytest.approx(0.6)


def test_a_pot_with_its_own_graph_is_read_without_a_pot_filter() -> None:
    from potpie_context_engine.adapters.outbound.graph.falkordb_claim_cypher import (
        build_claims_query,
    )

    filter_ = ClaimQueryFilter(
        pot_id="p1", predicate_in=("USES",), subject_key_in=("service:web",)
    )
    shared = build_claims_query(filter_, per_pot=False)
    own = build_claims_query(filter_, per_pot=True)

    assert shared.params["gid"] == "p1"
    assert "a.group_id = $gid" in shared.cypher
    assert "b.group_id = $gid" in shared.cypher
    assert "gid" not in own.params
    assert "group_id" not in own.cypher


def test_fact_query_applies_label_filters_in_python() -> None:
    vector_rows = [
        [
            {
                "group_id": "p1",
                "name": "X",
                "subject_key": "service:web",
                "object_key": "team:platform",
                "fact": "match",
            },
            0.1,
        ],
        [
            {
                "group_id": "p1",
                "name": "X",
                "subject_key": "doc:readme",
                "object_key": "team:platform",
                "fact": "match",
            },
            0.2,
        ],
    ]
    label_rows = [
        ["service:web", ["Entity", "Service"]],
        ["doc:readme", ["Entity", "Document"]],
        ["team:platform", ["Entity", "Team"]],
    ]
    graph = _DispatchGraph(vector_rows, label_rows)
    store = FalkorDBClaimQueryStore(
        settings=object(), graph=graph, embedder=_FakeEmbedder()
    )  # type: ignore[arg-type]

    rows = store.find_claims(
        ClaimQueryFilter(
            pot_id="p1",
            fact_query="match",
            subject_label="Service",
            limit=5,
        )
    )

    assert [r.subject_key for r in rows] == ["service:web"]
    vector_cypher, vector_params = graph.vector_query()
    assert "labels(" not in vector_cypher
    # With a label filter pending in Python, the page is wider than the limit;
    # it widens again when the label check leaves it short.
    assert vector_params["limit"] > 5


def test_vector_page_widens_when_label_checks_leave_it_short() -> None:
    def claim(subject):
        return {
            "group_id": "p1",
            "name": "X",
            "subject_key": subject,
            "object_key": "o",
            "fact": "match",
        }

    # The nearest 30 claims hang off retired entities, which the label lookup
    # does not return; the three wanted rows come after them.
    vector_rows = [[claim(f"retired{i}"), i / 100] for i in range(30)]
    vector_rows += [[claim(f"live{i}"), (30 + i) / 100] for i in range(3)]
    graph = _LimitedVectorGraph(
        vector_rows, [[f"live{i}", ["Entity"]] for i in range(3)] + [["o", ["Entity"]]]
    )
    store = FalkorDBClaimQueryStore(
        settings=object(), graph=graph, embedder=_FakeEmbedder()
    )  # type: ignore[arg-type]

    rows = store.find_claims(ClaimQueryFilter(pot_id="p1", fact_query="match", limit=3))

    assert [row.subject_key for row in rows] == ["live0", "live1", "live2"]
    pages = [p.get("limit") for c, p in graph.captured if "queryRelationships" in c]
    # First a page of the limit plus its margin, then every neighbour.
    assert pages == [19, None]
    assert not any("vec.cosineDistance" in c for c, _ in graph.captured)


@pytest.mark.parametrize(
    "anchor",
    (
        {"claim_key_in": ("c1",)},
        {"subject_key_in": ("a",)},
        {"object_key_in": ("b",)},
        {"record_id_in": ("r1",)},
        {"mutation_id_in": ("m1",)},
    ),
)
def test_ranked_read_naming_its_claims_ranks_them_exactly(anchor) -> None:
    # The index would return its nearest k of the whole graph and then drop
    # nearly all of them; the named claims are few and found by index.
    graph = _DispatchGraph([], [])
    store = FalkorDBClaimQueryStore(
        settings=object(), graph=graph, embedder=_FakeEmbedder()
    )  # type: ignore[arg-type]

    store.find_claims(ClaimQueryFilter(pot_id="p1", fact_query="match", **anchor))

    assert not any("queryRelationships" in c for c, _ in graph.captured)
    assert any("vec.cosineDistance" in c for c, _ in graph.captured)


class _BuildingIndexGraph(_DispatchGraph):
    """Lists its vector index, as FalkorDB does while it is still building it."""

    def __init__(self, rows):
        super().__init__([], [])
        self._rows = rows

    def ro_query(self, cypher, params=None):
        if "queryRelationships" in cypher:
            self.captured.append((cypher, params or {}))
            raise ResponseError(
                "Invalid arguments for procedure 'db.idx.vector.queryRelationships'"
            )
        if "vec.cosineDistance" in cypher:
            self.captured.append((cypher, params or {}))
            return _FakeResult(
                [[1, "props"], [1, "score"]],
                [[row, i / 100] for i, row in enumerate(self._rows)],
            )
        return super().ro_query(cypher, params)


def test_a_vector_index_still_being_built_is_ranked_around() -> None:
    graph = _BuildingIndexGraph(
        [
            {"group_id": "p1", "name": "X", "subject_key": key, "object_key": "o"}
            for key in ("nearest", "next")
        ]
    )
    store = FalkorDBClaimQueryStore(
        settings=object(), graph=graph, embedder=_FakeEmbedder()
    )  # type: ignore[arg-type]
    filter_ = ClaimQueryFilter(pot_id="p1", fact_query="match", limit=2)

    rows = store.find_claims(filter_)
    again = store.find_claims(filter_)

    # Still a semantic answer, ranked exactly, and not a lexical one.
    assert [row.subject_key for row in rows] == ["nearest", "next"]
    assert rows[0].properties["semantic_similarity"] == 1.0
    assert again == rows
    # The index is not asked again straight away.
    assert sum("queryRelationships" in c for c, _ in graph.captured) == 1
    assert sum("vec.cosineDistance" in c for c, _ in graph.captured) == 2


@pytest.mark.parametrize(
    "matching, uses_index, k",
    (
        # 50 of 100,000 claims: ranking 50 exactly beats asking for the
        # 40,000 neighbours that would hold ten of them.
        (50, False, None),
        # Half the pot: twice the page of 26 (the limit and its margin),
        # doubled again for the half.
        (50_000, True, 104),
    ),
)
def test_a_pots_own_graph_ranks_by_the_cheaper_of_index_and_exact(
    matching, uses_index, k
) -> None:
    graph = _CountingGraph(total=100_000, matching=matching)
    store = FalkorDBClaimQueryStore(
        settings=object(),  # type: ignore[arg-type]
        graph_provider=_PotProvider(graph),
        embedder=_FakeEmbedder(),
    )
    filter_ = ClaimQueryFilter(
        pot_id="p1", fact_query="match", predicate_in=("X",), limit=10
    )

    store.find_claims(filter_)
    store.find_claims(filter_)

    index_calls = [p for c, p in graph.captured if "queryRelationships" in c]
    assert bool(index_calls) is uses_index
    if uses_index:
        assert {p["k"] for p in index_calls} == {k}
    # The graph is the pot: no query filters by pot.
    ranked = [c for c, _ in graph.captured if "RELATES_TO" in c]
    assert ranked and not any("group_id" in c for c in ranked)
    # The counts that steer the choice are read once, not once per read.
    assert sum("count(r) AS n" in c for c, _ in graph.captured) == 1


def test_fact_query_vector_result_clamped_to_limit() -> None:
    vector_rows = [
        [
            {
                "group_id": "p1",
                "name": "X",
                "subject_key": f"s{i}",
                "object_key": "o",
                "fact": "match",
            },
            0.1 * i,
        ]
        for i in range(5)
    ]
    graph = _DispatchGraph(
        vector_rows,
        [[f"s{i}", ["Entity"]] for i in range(5)] + [["o", ["Entity"]]],
    )
    store = FalkorDBClaimQueryStore(
        settings=object(), graph=graph, embedder=_FakeEmbedder()
    )  # type: ignore[arg-type]

    rows = store.find_claims(ClaimQueryFilter(pot_id="p1", fact_query="match", limit=2))

    assert len(rows) == 2


@pytest.mark.parametrize("vector", (False, True))
def test_offset_validity_filters_before_limit(vector) -> None:
    props = [
        {
            "group_id": "p1",
            "name": "USES",
            "subject_key": key,
            "object_key": "o",
            "valid_from": "2026-02-28T17:30:00-05:30",
            **validity,
        }
        for key, validity in (
            ("expired", {"invalid_at": "2026-03-01T04:00:00+05:30"}),
            ("current", {"invalid_at": "2026-02-28T20:00:00-05:30"}),
            ("future", {"valid_from": "2026-02-28T20:00:00-05:30"}),
            ("ended", {"valid_until": "2026-03-01T04:00:00+05:30"}),
        )
    ]
    graph = (
        _DispatchGraph(
            [[row, i / 10] for i, row in enumerate(props)],
            [[row["subject_key"], ["Entity"]] for row in props] + [["o", ["Entity"]]],
        )
        if vector
        else _props_graph(*props)
    )
    store = FalkorDBClaimQueryStore(
        settings=object(), graph=graph, embedder=_FakeEmbedder() if vector else None
    )  # type: ignore[arg-type]
    rows = store.find_claims(
        ClaimQueryFilter(
            pot_id="p1",
            fact_query="match" if vector else None,
            as_of=datetime(2026, 3, 1, tzinfo=timezone.utc),
            valid_at_after=datetime(2026, 2, 28, 22, tzinfo=timezone.utc),
            valid_at_before=datetime(2026, 2, 28, 23, 30, tzinfo=timezone.utc),
            limit=1,
        )
    )
    assert [row.subject_key for row in rows] == ["current"]


def test_entity_labels_maps_keys() -> None:
    graph = _FakeGraph(
        header=[[1, "key"], [1, "labels"]],
        result_set=[
            ["service:web", ["Entity", "Service"]],
            ["team:platform", ["Entity", "Team"]],
        ],
    )
    store = FalkorDBClaimQueryStore(settings=object(), graph=graph)  # type: ignore[arg-type]
    out = store.entity_labels(pot_id="p1", entity_keys=["service:web", "team:platform"])
    assert out["service:web"] == ("Entity", "Service")
    assert out["team:platform"] == ("Entity", "Team")


def test_entity_labels_empty_keys_short_circuits() -> None:
    graph = _FakeGraph(header=[], result_set=[])
    store = FalkorDBClaimQueryStore(settings=object(), graph=graph)  # type: ignore[arg-type]
    assert store.entity_labels(pot_id="p1", entity_keys=[]) == {}
    assert graph.captured == []


def test_entity_properties_returns_node_props() -> None:
    graph = _FakeGraph(
        header=[[1, "props"]],
        result_set=[
            [
                {
                    "entity_key": "service:web",
                    "name": "web",
                    "summary": "Web frontend service.",
                    "description": "Web frontend service for browser clients.",
                }
            ]
        ],
    )
    store = FalkorDBClaimQueryStore(settings=object(), graph=graph)  # type: ignore[arg-type]

    props = store.entity_properties(pot_id="p1", entity_key="service:web")

    assert props["summary"] == "Web frontend service."
    assert props["description"] == "Web frontend service for browser clients."
    cypher, params = graph.captured[0]
    assert "RETURN properties(e) AS props" in cypher
    assert params == {"gid": "p1", "key": "service:web"}
