"""Reads of a pot that has its own FalkorDB graph, on Lite and on a server.

A pot's own graph is read without a pot filter: the graph is the scope. These
tests run the queries that differ from the one-graph-for-every-pot form on a
real FalkorDB, through the backend as ``build_backend`` wires it.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from potpie_context_engine.adapters.outbound.graph import falkordb_inspection
from potpie_context_engine.adapters.outbound.graph.backends import build_backend
from potpie_context_engine.adapters.outbound.graph.claim_text_tokens import (
    TEXT_TOKENS,
    claim_text_tokens,
)
from potpie_context_engine.adapters.outbound.graph.falkordb_pots import (
    ensure_pot_indexes,
    existing_indexes,
)
from potpie_context_engine.adapters.outbound.graph.falkordb_reader import (
    FalkorDBClaimQueryStore,
)
from potpie_context_engine.adapters.outbound.graph.falkordb_text_tokens import (
    enable_text_tokens,
)
from potpie_context_engine.adapters.outbound.graph.falkordb_writer import (
    shutdown_embedded_servers,
)
from potpie_context_engine.application.use_cases.hard_reset_pot import hard_reset_pot
from potpie_context_engine.core.context_events import EventRef
from potpie_context_engine.core.graph_mutations import (
    EdgeUpsert,
    EntityUpsert,
    InvalidationOp,
    ProvenanceContext,
)
from potpie_context_engine.core.ports.claim_query import (
    AllowedSources,
    ClaimQueryFilter,
)
from potpie_context_engine.core.reconciliation import MutationBatch
from tests.graph_reliability import backend_factory

pytestmark = pytest.mark.integration

_VECTOR_INDEX = ("RELATIONSHIP", "RELATES_TO", "fact_embedding")


class _Embedder:
    """Three dimensions: one per word the facts below are told apart by."""

    name, dimensions = "three", 3
    _axes = ("cache", "queue", "database")

    def embed(self, text):
        vector = [1.0 if word in text else 0.0 for word in self._axes]
        return tuple(vector) if any(vector) else (0.1, 0.1, 0.1)

    def embed_many(self, texts):
        return [self.embed(text) for text in texts]


@pytest.fixture(params=("falkordb_lite", "falkordb"))
def backend(request, tmp_path, monkeypatch):
    backend_factory(request.param, tmp_path, monkeypatch)  # settings; may skip
    built = build_backend(request.param, embedder=_Embedder())
    try:
        yield built
    finally:
        provider = built.graph_provider
        for pot_id in provider.pot_ids():
            provider(pot_id).delete()
        if request.param == "falkordb_lite":
            shutdown_embedded_servers()


def _chain(pot_id: str, *keys: str, fact: str | None = None) -> MutationBatch:
    """``keys[0] -> keys[1] -> ...`` as ``DEPENDS_ON`` claims of ``pot_id``."""
    return MutationBatch(
        event_ref=EventRef(
            event_id=f"e-{pot_id}", source_system="agent", pot_id=pot_id
        ),
        summary="chain",
        entity_upserts=[
            EntityUpsert(entity_key=key, labels=("Service",)) for key in keys
        ],
        edge_upserts=[
            EdgeUpsert(
                edge_type="DEPENDS_ON",
                from_entity_key=src,
                to_entity_key=tgt,
                properties={"fact": fact or f"{src} depends on {tgt}"},
            )
            for src, tgt in zip(keys, keys[1:])
        ],
    )


def _claims(pot_id: str, *pairs: tuple[str, str]) -> MutationBatch:
    """One ``DEPENDS_ON`` claim of ``pot_id`` per ``(subject, object)`` pair."""
    keys = dict.fromkeys(key for pair in pairs for key in pair)
    return MutationBatch(
        event_ref=EventRef(
            event_id=f"e-{pot_id}", source_system="agent", pot_id=pot_id
        ),
        summary="claims",
        entity_upserts=[
            EntityUpsert(entity_key=key, labels=("Service",)) for key in keys
        ],
        edge_upserts=[
            EdgeUpsert(
                edge_type="DEPENDS_ON",
                from_entity_key=src,
                to_entity_key=tgt,
                properties={
                    "fact": f"{src} depends on {tgt}",
                    "claim_key": f"claim:{src}>{tgt}",
                },
            )
            for src, tgt in pairs
        ],
    )


def _pairs(rows) -> set[tuple[str, str]]:
    return {(row.subject_key, row.object_key) for row in rows}


def test_a_read_finds_only_its_own_pots_claims(backend) -> None:
    backend.mutation.apply(
        _chain("pot-a", "service:a1", "service:a2"), expected_pot_id="pot-a"
    )
    backend.mutation.apply(
        _chain("pot-b", "service:b1", "service:b2", "service:b3"),
        expected_pot_id="pot-b",
    )
    find = backend.claim_query.find_claims

    in_a = find(ClaimQueryFilter(pot_id="pot-a"))
    assert _pairs(in_a) == {("service:a1", "service:a2")}
    # Rows still say which pot they belong to; only the queries stop filtering.
    assert {row.pot_id for row in in_a} == {"pot-a"}
    # Each kind of read the reader plans differently: by predicate, by subject,
    # by object, and with a limit in the query.
    by_predicate = ClaimQueryFilter(
        pot_id="pot-b", predicate_in=("DEPENDS_ON",), limit=5
    )
    assert _pairs(find(by_predicate)) == {
        ("service:b1", "service:b2"),
        ("service:b2", "service:b3"),
    }
    by_subject = ClaimQueryFilter(pot_id="pot-b", subject_key_in=("service:b2",))
    assert _pairs(find(by_subject)) == {("service:b2", "service:b3")}
    by_object = ClaimQueryFilter(pot_id="pot-b", object_key_in=("service:b2",))
    assert _pairs(find(by_object)) == {("service:b1", "service:b2")}
    assert len(find(ClaimQueryFilter(pot_id="pot-b", limit=1))) == 1
    assert backend.claim_query.entity_labels(
        pot_id="pot-b", entity_keys=["service:b1", "service:a1"]
    ).keys() == {"service:b1"}
    assert backend.analytics.counts("pot-a")["claims"] == 1
    assert backend.analytics.counts("pot-b")["claims"] == 2

    # A key that exists only in the other pot finds nothing here.
    assert find(ClaimQueryFilter(pot_id="pot-a", subject_key_in=("service:b1",))) == []
    assert not backend.inspection.neighborhood(
        pot_id="pot-a", entity_key="service:b1"
    ).edges
    assert not backend.inspection.path(
        pot_id="pot-a", from_key="service:b1", to_key="service:b3"
    ).edges


def test_claims_are_found_by_key_with_and_without_their_predicate(backend) -> None:
    pairs = (("service:a", "service:b"), ("service:b", "service:c"))
    backend.mutation.apply(_claims("pot-a", *pairs), expected_pot_id="pot-a")
    backend.mutation.apply(_claims("pot-b", pairs[0]), expected_pot_id="pot-b")
    find = backend.claim_query.find_claims

    named = ClaimQueryFilter(
        pot_id="pot-a", claim_key_in=("claim:service:b>service:c", "claim:none")
    )
    assert _pairs(find(named)) == {pairs[1]}
    assert _pairs(find(replace(named, predicate_in=("DEPENDS_ON",)))) == {pairs[1]}
    # The other filters still apply to a claim found by its key.
    assert find(replace(named, predicate_in=("USES",))) == []
    assert find(replace(named, subject_key_in=("service:a",))) == []
    assert find(replace(named, pot_id="pot-b")) == []
    # A list too long to start the read from finds the same claim.
    long = replace(
        named, claim_key_in=(*named.claim_key_in, *(f"claim:{i}" for i in range(2000)))
    )
    assert _pairs(find(replace(long, predicate_in=("DEPENDS_ON",)))) == {pairs[1]}
    assert find(replace(long, predicate_in=("USES",))) == []


def test_no_read_of_a_pot_nobody_wrote_creates_its_graph(backend) -> None:
    backend.mutation.apply(
        _chain("pot-a", "service:a1", "service:a2"), expected_pot_id="pot-a"
    )
    find = backend.claim_query.find_claims
    new = "pot-new"

    assert (
        find(ClaimQueryFilter(pot_id=new, predicate_in=("DEPENDS_ON",), limit=5)) == []
    )
    assert find(ClaimQueryFilter(pot_id=new, subject_key_in=("service:a1",))) == []
    # A ranked read first asks the graph for its vector index and its counts.
    assert find(ClaimQueryFilter(pot_id=new, fact_query="cache", limit=5)) == []
    assert (
        backend.claim_query.entity_labels(pot_id=new, entity_keys=["service:a1"]) == {}
    )
    assert backend.analytics.freshness(new)["oldest"] is None
    assert not backend.inspection.slice(
        pot_id=new, filter_=ClaimQueryFilter(pot_id=new)
    ).edges
    assert not backend.inspection.path(
        pot_id=new, from_key="service:a1", to_key="service:a2"
    ).edges

    assert backend.graph_provider.pot_ids() == ["pot-a"]


@pytest.mark.parametrize("indexed", (False, True))
def test_a_ranked_read_orders_a_pots_claims_with_or_without_a_vector_index(
    backend, indexed
) -> None:
    pot = "pot-a"
    for target in ("cache", "queue", "database"):
        backend.mutation.apply(
            _chain(
                pot, "service:web", f"service:{target}", fact=f"web needs the {target}"
            ),
            expected_pot_id=pot,
        )
    graph = backend.graph_provider(pot)
    if indexed:
        # The search a pot gets once it is large enough for a vector index.
        ensure_pot_indexes(graph, vector_dimensions=3, vector_min_facts=0)
    # A pot this small has no vector index of its own accord.
    assert (_VECTOR_INDEX in existing_indexes(graph)) is indexed

    find = backend.claim_query.find_claims
    ranked = find(ClaimQueryFilter(pot_id=pot, fact_query="the queue", limit=2))
    assert ranked[0].object_key == "service:queue"
    assert len(ranked) == 2
    # Naming the subject ranks its claims exactly; a subject with none has none.
    scoped = find(
        ClaimQueryFilter(
            pot_id=pot,
            fact_query="the database",
            subject_key_in=("service:web",),
            limit=1,
        )
    )
    assert [row.object_key for row in scoped] == ["service:database"]
    assert (
        find(
            ClaimQueryFilter(
                pot_id=pot,
                fact_query="the database",
                subject_key_in=("service:queue",),
                limit=1,
            )
        )
        == []
    )


def test_path_is_the_shortest_chain_of_live_claims(backend) -> None:
    pot = "pot-a"
    backend.mutation.apply(
        _chain(pot, "service:a", "service:b", "service:c", "service:d"),
        expected_pot_id=pot,
    )
    # A shortcut from a to c, stored against the direction of travel.
    backend.mutation.apply(_chain(pot, "service:c", "service:a"), expected_pot_id=pot)

    path = backend.inspection.path(pot_id=pot, from_key="service:a", to_key="service:d")

    assert [(e.from_key, e.to_key) for e in path.edges] == [
        ("service:c", "service:a"),
        ("service:c", "service:d"),
    ]
    assert [node.key for node in path.nodes] == [
        "service:a",
        "service:c",
        "service:d",
    ]
    # Too far for the depth allowed, and nothing at all to an unknown entity.
    assert not backend.inspection.path(
        pot_id=pot, from_key="service:a", to_key="service:d", max_depth=1
    ).edges
    assert not backend.inspection.path(
        pot_id=pot, from_key="service:a", to_key="service:nowhere"
    ).edges


def test_neighborhood_honours_direction_predicates_and_limit(backend) -> None:
    pot = "pot-a"
    backend.mutation.apply(
        _chain(pot, "service:up", "service:hub", "service:down"), expected_pot_id=pot
    )
    for index in range(4):
        backend.mutation.apply(
            _chain(pot, "service:hub", f"service:leaf{index}"), expected_pot_id=pot
        )
    around = backend.inspection.neighborhood

    out = around(pot_id=pot, entity_key="service:hub", direction="out")
    assert {(e.from_key, e.to_key) for e in out.edges} == {
        ("service:hub", "service:down"),
        *(("service:hub", f"service:leaf{i}") for i in range(4)),
    }
    into = around(pot_id=pot, entity_key="service:hub", direction="in")
    assert {(e.from_key, e.to_key) for e in into.edges} == {
        ("service:up", "service:hub")
    }
    assert not around(
        pot_id=pot, entity_key="service:hub", predicates=("OWNED_BY",)
    ).edges
    limited = around(pot_id=pot, entity_key="service:hub", limit=2)
    assert len(limited.edges) == 2
    assert limited.truncated is True
    # The whole pot as a slice: every claim, each endpoint once.
    whole = backend.inspection.slice(pot_id=pot, filter_=ClaimQueryFilter(pot_id=pot))
    assert len(whole.edges) == 6
    assert len({node.key for node in whole.nodes}) == 7


def test_a_slice_leaves_out_what_the_reader_may_not_see(backend) -> None:
    pot = "pot-visible"
    backend.mutation.apply(
        _chain(pot, "service:a", "service:b", "service:c", "service:d"),
        expected_pot_id=pot,
    )
    # The claim a -> b and the entity d are known only from a repository the
    # reader is denied. c -> d is known from an allowed one, so it shows; d
    # itself stays out of the nodes, named by the claim's key alone.
    backend.graph_provider(pot).query(
        "MATCH (:Entity {entity_key:'service:a'})-[r:RELATES_TO]->() "
        "MATCH (d:Entity {entity_key:'service:d'}) "
        "SET r.prov_repositories = ['org/repo/private'], "
        "d.prov_repositories = ['org/repo/private']"
    )
    allowed = AllowedSources(
        any_source=True, hidden_repositories=frozenset({"org/repo/private"})
    )

    seen = backend.inspection.slice(
        pot_id=pot, filter_=ClaimQueryFilter(pot_id=pot), allowed=allowed
    )

    assert {node.key for node in seen.nodes} == {"service:a", "service:b", "service:c"}
    assert {(edge.from_key, edge.to_key) for edge in seen.edges} == {
        ("service:b", "service:c"),
        ("service:c", "service:d"),
    }
    # The same around d's neighbour, and in a slice of one predicate: c's
    # claims show, d by its key alone. A retired d takes its claim with it,
    # hidden or not.
    predicate = seen.edges[0].predicate

    def around_c():
        near = backend.inspection.neighborhood(
            pot_id=pot, entity_key="service:c", allowed=allowed
        )
        only = backend.inspection.slice(
            pot_id=pot,
            filter_=ClaimQueryFilter(pot_id=pot, predicate_in=(predicate,)),
            allowed=allowed,
        )
        for found in (near, only):
            assert {node.key for node in found.nodes} == {"service:b", "service:c"}
            yield {(edge.from_key, edge.to_key) for edge in found.edges}

    both = {("service:b", "service:c"), ("service:c", "service:d")}
    assert list(around_c()) == [both, both]
    retire = "MATCH (d:Entity {entity_key:'service:d'}) SET d.retired = "
    backend.graph_provider(pot).query(retire + "true")
    assert list(around_c()) == [{("service:b", "service:c")}] * 2
    backend.graph_provider(pot).query(retire + "false")
    everything = backend.inspection.slice(
        pot_id=pot, filter_=ClaimQueryFilter(pot_id=pot)
    )
    assert len(everything.nodes) == 4 and len(everything.edges) == 3


#: What each claim of ``_text_pot`` holds besides its endpoints, by subject.
_TEXTS = {
    "service:t01": "r.fact = 'Merged PR #42 today'",
    "service:t02": "r.source_refs = ['https://github.com/acme/app/pull/42']",
    # JSON text, as an older engine stored a map: its slashes are escaped.
    "service:t03": 'r.note = \'{"url":"https:\\\\/\\\\/g\\\\/pull\\\\/42"}\'',
    # The needle "pr 42" lies across the end of one field and the next.
    "service:t04": "r.fact = 'see the pr', r.description = '42 files changed'",
    "service:t05": 'r.note = \'{"title":"\\\\u0050R #42"}\'',
    "service:t06": "r.fact = 'PR 7 only'",
    "service:t07": "r.fact = 'follow-up to pr 420'",
    "service:t08": "r.count = 42",
    "service:t09": "r.tags = ['release', 'PR-42']",
    # A left-to-right mark, which Python prints as "\\u200e", before "ng-123".
    "service:t10": "r.note = ['\u200eng-123']",
    "service:t11": "r.fact = 'Closes ENG-123'",
    # The Kelvin sign lowercases to "k".
    "service:t12": "r.fact = 'Ticket S\u212a-9'",
    # A delete character, which Python prints as "\\x7f", and the mark again:
    # these needles begin with the escape itself.
    "service:t14": "r.note = ['\x7f-123']",
    "service:t15": "r.note = ['\u200e-456']",
    # A tab, a line feed and a carriage return, which Python prints as "\\t",
    # "\\n" and "\\r" and FalkorDB 4.16 stores in its JSON as they are.
    "service:t16": "r.note = [$tab + '-77']",
    "service:t17": "r.note = [$feed + '-88', $back + '-99']",
    # A character Python prints as "\\x80": the needle "x8" is in that text
    # only, so the query cannot say which claims hold it.
    "service:t18": "r.note = [$pad]",
    # JSON text that spells with an escape the U+0130 that lowercases to "i"
    # and a dot, the Kelvin sign, and the letter "v".
    "service:t19": "r.note = '[\"ZQ\\\\u0130\"]'",
    "service:t20": "r.note = '[\"\\\\u212a9-68\"]'",
    "service:t21": "r.note = '[\"re\\\\u0076-21\"]'",
    # Decoded, this JSON text holds a number Python prints as "-inf".
    "service:t22": "r.note = '[-1e999]'",
    # Decoded, this JSON text holds None, which JSON spells "null".
    "service:t13": "r.note = '{\"reviewer\": null}'",
}


def _text_pot(backend, pot: str) -> None:
    keys = sorted(_TEXTS)
    backend.mutation.apply(
        _claims(pot, *((key, "service:target") for key in keys)),
        expected_pot_id=pot,
    )
    graph = backend.graph_provider(pot)
    for key, assignment in _TEXTS.items():
        graph.query(
            "MATCH (:Entity {entity_key: $key})-[r:RELATES_TO]->() "
            f"SET r.description = NULL, {assignment}",
            {"key": key, "tab": "\t", "feed": "\n", "back": "\r", "pad": "\x80"},
        )


@pytest.mark.parametrize(
    ("needles", "subjects"),
    (
        (
            ("pr #42", "pr 42", "pr:42", "pr-42", "pr/42", "/pull/42"),
            {"t01", "t02", "t03", "t04", "t05", "t07", "t09"},
        ),
        (("eng-123",), {"t10", "t11"}),
        (("sk-9",), {"t12"}),
        (("x7f-123",), {"t14"}),
        (("u200e-456",), {"t15"}),
        (("t-77",), {"t16"}),
        (("n-88",), {"t17"}),
        (("r-99",), {"t17"}),
        (("x8",), {"t18"}),
        (("zqi",), {"t19"}),
        (("k9-68",), {"t20"}),
        (("rev-21",), {"t21"}),
        (("issue 42", "/issues/42"), set()),
        # The stored JSON does not spell a missing value as Python prints
        # it: every claim is fetched and checked.
        (("none",), {"t13"}),
        (("-inf",), {"t22"}),
    ),
)
def test_exact_text_finds_every_claim_whose_hydrated_text_holds_it(
    backend, needles, subjects
) -> None:
    pot = "pot-text"
    _text_pot(backend, pot)
    find = backend.claim_query.find_claims
    wanted = {f"service:{subject}" for subject in subjects}

    for scope in (
        {},
        {"predicate_in": ("DEPENDS_ON",)},
        {"object_key_in": ("service:target",)},
        {"subject_key_in": tuple(sorted(_TEXTS))},
    ):
        filter_ = ClaimQueryFilter(pot_id=pot, exact_text_in=needles, **scope)
        assert {row.subject_key for row in find(filter_)} == wanted, scope
        if wanted:
            assert len(find(replace(filter_, limit=1))) == 1


_PR_42 = ("pr #42", "pr 42", "pr:42", "pr-42", "pr/42", "/pull/42")
_PR_73 = ("pr #73", "pr 73", "pr:73", "pr-73", "pr/73", "/pull/73")


def _merge_claim(pot: str, note: str, mutation_id: str):
    """``(batch, provenance)`` asserting the one claim of ``service:merge``."""
    batch = _claims(pot, ("service:merge", "service:target"))
    edge = batch.edge_upserts[0]
    batch = replace(
        batch,
        edge_upserts=[replace(edge, properties={**edge.properties, "note": note})],
    )
    return batch, ProvenanceContext(mutation_id=mutation_id)


def _stored_tokens_are_current(graph) -> bool:
    rows = graph.ro_query(
        "MATCH ()-[r:RELATES_TO]->() RETURN r{.*, fact_embedding: NULL}"
    ).result_set
    return bool(rows) and all(
        props.get(TEXT_TOKENS) == claim_text_tokens(props) for (props,) in rows
    )


# The journal is offered on the FalkorDB server only.
@pytest.mark.parametrize(
    ("backend", "journal"),
    (("falkordb_lite", False), ("falkordb", False), ("falkordb", True)),
    indirect=["backend"],
)
def test_a_token_index_answers_exact_text_as_reading_every_claim_does(
    backend, journal, monkeypatch
) -> None:
    pot = "pot-tokens"
    _text_pot(backend, pot)  # written before the index: backfilled
    if journal:
        backend.journal.activate(pot_id=pot, rollback_enabled=True)
    graph = backend.graph_provider(pot)
    # Left under the tokens' name before the index existed: not trusted.
    graph.query(
        "MATCH (:Entity {entity_key:'service:t09'})-[r:RELATES_TO]->() "
        f"SET r.{TEXT_TOKENS} = ['pr 73']"
    )
    assert not backend.text_tokens_enabled(pot)
    enable_text_tokens(graph, pot, page=4)
    assert backend.text_tokens_enabled(pot)
    queries: list[str] = []
    lookup = f" IN r.{TEXT_TOKENS}"
    run = FalkorDBClaimQueryStore._query

    def spy(self, operation, cypher, params, **kwargs):
        queries.append(cypher)
        return run(self, operation, cypher, params, **kwargs)

    monkeypatch.setattr(FalkorDBClaimQueryStore, "_query", spy)

    def subjects(needles, **scope) -> list[str]:
        """Subjects found through the index, checked against the text scan."""
        filter_ = ClaimQueryFilter(pot_id=pot, exact_text_in=needles, **scope)
        queries.clear()
        indexed = sorted(
            row.subject_key for row in backend.claim_query.find_claims(filter_)
        )
        assert all(lookup in cypher for cypher in queries), queries
        with monkeypatch.context() as scan:
            scan.setattr(
                FalkorDBClaimQueryStore, "_has_text_index", lambda self, pot_id: False
            )
            queries.clear()
            scanned = sorted(
                row.subject_key for row in backend.claim_query.find_claims(filter_)
            )
            assert not any(lookup in cypher for cypher in queries)
        assert indexed == scanned
        return indexed

    def everywhere(needles) -> list[str]:
        found = subjects(needles)
        for scope in (
            {"predicate_in": ("DEPENDS_ON",)},
            {"object_key_in": ("service:target",)},
            {"subject_key_in": (*sorted(_TEXTS), "service:merge")},
            {"claim_key_in": ("claim:service:merge>service:target",)},
        ):
            assert set(subjects(needles, **scope)) <= set(found), scope
        assert subjects(needles, predicate_in=("DEPENDS_ON",)) == found
        return found

    backfilled = [f"service:{t}" for t in ("t01", "t02", "t03", "t04", "t05")]
    backfilled += ["service:t07", "service:t09"]
    assert everywhere(_PR_42) == backfilled
    assert everywhere(_PR_73) == []
    assert everywhere(("issue 42", "/issues/42")) == []
    assert _stored_tokens_are_current(graph)

    # A claim created, then changed, after the index was enabled.
    batch, provenance = _merge_claim(pot, "merged in PR #42", "one")
    backend.mutation.apply(batch, expected_pot_id=pot, provenance_context=provenance)
    assert everywhere(_PR_42) == sorted([*backfilled, "service:merge"])
    batch, provenance = _merge_claim(pot, "merged in PR #73", "two")
    backend.mutation.apply(batch, expected_pot_id=pot, provenance_context=provenance)
    assert everywhere(_PR_42) == backfilled
    assert everywhere(_PR_73) == ["service:merge"]
    assert _stored_tokens_are_current(graph)

    if journal:
        plan = backend.journal.plan_restore(
            pot_id=pot, target_commit_id="two", expected_head="two", mode="revert"
        )
        backend.journal.apply_restore(plan, mutation_id="three", actor="actor")
        assert everywhere(_PR_42) == sorted([*backfilled, "service:merge"])
        assert everywhere(_PR_73) == []
        assert _stored_tokens_are_current(graph)

    backend.mutation.apply(
        MutationBatch(
            invalidations=[
                InvalidationOp(
                    target_entity_key=None,
                    target_edge=("DEPENDS_ON", "service:t01", "service:target"),
                    reason="closes PR #73",
                )
            ]
        ),
        expected_pot_id=pot,
    )
    assert "service:t01" not in everywhere(_PR_42)
    assert _stored_tokens_are_current(graph)

    # A build that stopped half way is not read from, and finishes when run
    # again. The reader remembers a ready index, so it is made to ask again.
    graph.query(
        f"MATCH (v:PotpieRevision) SET v.{TEXT_TOKENS} = 'building' WITH v "
        "MATCH (:Entity {entity_key:'service:t02'})-[r:RELATES_TO]->() "
        f"SET r.{TEXT_TOKENS} = NULL"
    )
    backend.claim_query._text_indexed.clear()
    queries.clear()
    found = backend.claim_query.find_claims(
        ClaimQueryFilter(pot_id=pot, exact_text_in=_PR_42)
    )
    assert "service:t02" in {row.subject_key for row in found}
    assert not any(lookup in cypher for cypher in queries)
    enable_text_tokens(graph, pot, page=4)
    backend.claim_query._text_indexed.clear()
    assert "service:t02" in everywhere(_PR_42)
    assert _stored_tokens_are_current(graph)

    # A reset would leave the index describing claims that are gone. A hard
    # reset is refused before it clears anything else.
    with pytest.raises(Exception, match="exact-text token index"):
        backend.mutation.apply(MutationBatch(reset_pot=True), expected_pot_id=pot)
    refused = "journal_capture_active" if journal else "text_tokens_enabled"
    assert hard_reset_pot(backend, pot)["error"] == refused

    # Inspection hides a claim's tokens, not an entity's property of that name.
    graph.query(
        f"MATCH (e:Entity {{entity_key:'service:t02'}}) SET e.{TEXT_TOKENS} = ['mine']"
    )
    seen = backend.inspection.neighborhood(pot_id=pot, entity_key="service:t02")
    (entity,) = [node for node in seen.nodes if node.key == "service:t02"]
    assert dict(entity.properties)[TEXT_TOKENS] == ["mine"]
    assert seen.edges
    assert not any(TEXT_TOKENS in dict(edge.properties) for edge in seen.edges)


def test_a_token_index_is_refused_for_claims_that_share_an_identity(backend) -> None:
    pot = "pot-shared"
    backend.mutation.apply(
        _claims(pot, ("service:a", "service:target"), ("service:b", "service:target")),
        expected_pot_id=pot,
    )
    graph = backend.graph_provider(pot)
    # As data from before identities were checked can be: two claims, one id.
    graph.query(
        "MATCH (:Entity {entity_key:'service:a'})-[a:RELATES_TO]->() "
        "MATCH (:Entity {entity_key:'service:b'})-[b:RELATES_TO]->() "
        "SET a.note = 'PR #42', b.note = 'PR #73', b.record_id = a.record_id"
    )

    with pytest.raises(ValueError, match="share a record_id"):
        enable_text_tokens(graph, pot)

    # Not ready, so each claim is still found by its own text.
    for needles, subject in ((_PR_42, "service:a"), (_PR_73, "service:b")):
        found = backend.claim_query.find_claims(
            ClaimQueryFilter(pot_id=pot, exact_text_in=needles)
        )
        assert [row.subject_key for row in found] == [subject]


def test_a_whole_pot_slice_is_the_same_page_from_its_first_subjects(
    backend, monkeypatch
) -> None:
    pot = "pot-page"
    backend.mutation.apply(
        _claims(
            pot,
            ("service:a", "service:b"),
            ("service:b", "service:c"),
            ("service:b", "service:e"),
            ("service:b", "service:g"),
            ("service:c", "service:d"),
            ("service:e", "service:f"),
            ("service:g", "service:h"),
        ),
        expected_pot_id=pot,
    )
    graph = backend.graph_provider(pot)
    # Two more claims of one triple. FalkorDB gives the later one the id of
    # the claim deleted before it, so it stores the two in one order and
    # numbers them in the other.
    again = (
        "MATCH (a:Entity {entity_key:'service:a'})-[r:RELATES_TO]->"
        "(b:Entity {entity_key:'service:b'}) WITH a, b, r LIMIT 1 "
        "CREATE (a)-[:RELATES_TO {name: r.name, record_id: $id}]->(b)"
    )
    graph.query(
        "MATCH (a:Entity {entity_key:'service:a'}) "
        "CREATE (a)-[:RELATES_TO {name: 'SPARE', record_id: 'spare'}]->(a)"
    )
    graph.query(again, {"id": "late"})
    graph.query("MATCH ()-[r:RELATES_TO {record_id: 'spare'}]->() DELETE r")
    graph.query(again, {"id": "early"})
    ids = dict(
        graph.ro_query(
            "MATCH ()-[r:RELATES_TO]->() WHERE r.record_id IN ['early', 'late'] "
            "RETURN r.record_id, id(r)"
        ).result_set
    )
    assert ids["early"] < ids["late"]
    # What else a page must not be thrown by: a second entity with one key,
    # and claims of a document section, which a slice shows after every other.
    graph.query(
        "MATCH (a:Entity {entity_key:'service:a'}) "
        "CREATE (twin:Entity {entity_key: 'service:b'}) "
        "CREATE (x:Entity {entity_key: 'docsection:x'}) "
        "CREATE (:Entity {entity_key: 'docsection:y'}) "
        "CREATE (a)-[:RELATES_TO {name: 'DOCUMENTS', record_id: 'out'}]->(x) "
        "CREATE (x)-[:RELATES_TO {name: 'DOCUMENTS', record_id: 'in'}]->(a) "
        "WITH twin UNWIND ['service:d', 'service:f', 'service:h'] AS key "
        "MATCH (target:Entity {entity_key: key}) "
        "CREATE (twin)-[:RELATES_TO {name: 'DEPENDS_ON', record_id: key}]->(target)"
    )
    # One node more than the page holds starts the slice from its first
    # subjects. The page leaves out only docsection:y, which has no claim, so
    # every claim has both its ends on the page.
    monkeypatch.setattr(falkordb_inspection, "_MAX_NODES", 10)
    # Pages as small as the slice asks for, so this pot can fill one.
    monkeypatch.setattr(falkordb_inspection, "_MIN_PAGE", 1)

    def page(edges: int, subjects: int):
        monkeypatch.setattr(falkordb_inspection, "_MAX_EDGES", edges)
        monkeypatch.setattr(falkordb_inspection, "_PAGE_SUBJECTS", subjects)
        seen = backend.inspection.slice(
            pot_id=pot, filter_=ClaimQueryFilter(pot_id=pot)
        )
        assert seen.truncated
        return [
            (edge.from_key, edge.to_key, dict(edge.properties)["record_id"])
            for edge in seen.edges
        ]

    # With no subjects to start from, every claim of the pot is sorted.
    whole = page(4, 0)
    assert [edge[:2] for edge in whole] == [
        ("service:a", "service:b"),
        ("service:a", "service:b"),
        ("service:a", "service:b"),
        ("service:b", "service:c"),
    ]
    # The claims of one triple are in the order of their ids, whichever
    # FalkorDB reads first.
    assert [edge[2] for edge in whole[1:3]] == ["early", "late"]
    # One subject leaves the page short, two and three end between or on the
    # entities that share a key, four fill it, nine are every one the pot has.
    for subjects in (1, 2, 3, 4, 9):
        assert page(4, subjects) == whole, subjects
    # A page cut between the claims of one triple keeps the same ones.
    assert page(2, 2) == page(2, 0) == whole[:2]
    # Every subject of the pot is read and their claims leave a page of
    # thirteen short: the claims of the document section complete it.
    short = page(13, 20)
    assert short == page(13, 0)
    assert [edge[:2] for edge in short[11:]] == [
        ("service:g", "service:h"),
        ("docsection:x", "service:a"),
    ]

    # With four subjects the page is theirs: the whole pot is never sorted.
    sent: list[str] = []
    run = falkordb_inspection.FalkorDBInspection._query

    def spy(self, cypher, *args, **kwargs):
        sent.append(cypher)
        return run(self, cypher, *args, **kwargs)

    monkeypatch.setattr(falkordb_inspection.FalkorDBInspection, "_query", spy)
    assert page(4, 4) == whole
    assert page(2, 2) == whole[:2]
    assert not any("SKIP $skip" in cypher for cypher in sent)
