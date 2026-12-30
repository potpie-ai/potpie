"""FalkorDB shows only knowledge from allowed sources, inside its own queries."""

import json
import os
import uuid
from datetime import datetime, timezone
from urllib.parse import urlparse

import pytest
from redis.exceptions import ResponseError

from potpie_context_engine.adapters.outbound.graph.backends.falkordb_backend import (
    FalkorDBGraphBackend,
)
from potpie_context_engine.adapters.outbound.graph.falkordb_pots import (
    ensure_pot_indexes,
)
from potpie_context_engine.adapters.outbound.graph.canonical_claim_query import (
    allowed_params,
    visible_cypher,
)
from potpie_context_engine.core.ports.claim_query import (
    AllowedSources,
    ClaimQueryFilter,
)
from potpie_context_engine.core.repository_visibility import (
    NoteAuthor,
    is_hidden,
    noting_sources,
    provenance_of,
)
from potpie_context_engine.core.runtime import build_graph_runtime_with_sources
from potpie_context_engine.testing import (
    InMemoryGraphInboxStore,
    InMemoryGraphPlanStore,
)

from tests.embedded_falkordb import embedded_falkordb

pytestmark = pytest.mark.integration

POT = "pot"
SOURCES = range(1, 21)
PER_SOURCE = 12


class Settings:
    def is_enabled(self):
        return True

    def falkordb_graph_name(self):
        return "allowed_sources"


class _Embedder:
    """A small deterministic embedding, so the vector index is exercised."""

    name = "test-embedder"
    dimensions = 3

    def embed(self, text: str) -> tuple[float, ...]:
        return (1.0, float(len(text) % 7), float(sum(map(ord, text)) % 13))

    def embed_many(self, texts):
        return [self.embed(text) for text in texts]


class _Recording:
    """The graph handle, recording the text of every query sent to it."""

    def __init__(self, graph) -> None:
        self._graph = graph
        self.queries: list[str] = []

    def query(self, cypher, *args, **kwargs):
        self.queries.append(cypher)
        return self._graph.query(cypher, *args, **kwargs)

    def ro_query(self, cypher, *args, **kwargs):
        self.queries.append(cypher)
        return self._graph.ro_query(cypher, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._graph, name)


@pytest.fixture(params=("lite", "server"))
def graph(request, tmp_path):
    if request.param == "lite":
        with embedded_falkordb(tmp_path / "allowed.db") as database:
            yield database.select_graph("allowed_sources")
        return
    endpoint = os.getenv("PROTOCOL_TEST_FALKORDB_URL")
    if not endpoint:
        pytest.skip("set PROTOCOL_TEST_FALKORDB_URL for native server evidence")
    from falkordb import FalkorDB

    parsed = urlparse(endpoint)
    database = FalkorDB(host=parsed.hostname, port=parsed.port or 6379)
    native = database.select_graph(f"allowed_{uuid.uuid4().hex}")
    try:
        yield native
    finally:
        try:
            native.delete()
        except ResponseError as exc:
            if "empty key" not in str(exc).lower():
                raise
        database.connection.close()


def test_the_in_query_rule_matches_the_shared_one(graph):
    readers = [
        AllowedSources(ids=frozenset({1, 2}), repositories=frozenset({"a/b/c"})),
        # Readers the host answered one kind for: the other allows nothing.
        AllowedSources(repositories=frozenset({"a/b/c"})),
        AllowedSources(ids=frozenset({1, 2})),
        AllowedSources(),
        # A repository removed from the pot: hidden with no allow list, and
        # over one that allows it.
        AllowedSources(any_source=True, hidden_repositories=frozenset({"a/b/d"})),
        AllowedSources(
            ids=frozenset({1, 2}),
            repositories=frozenset({"a/b/c", "a/b/d"}),
            hidden_repositories=frozenset({"a/b/d"}),
        ),
        # A host that names sources by id: a repository with no id is an
        # untagged import, hidden.
        AllowedSources(
            ids=frozenset({1, 2}),
            repositories=frozenset({"a/b/c"}),
            require_source_ids=True,
        ),
        # Notes their authors' own: only u1's, and nothing without an author.
        AllowedSources(ids=frozenset({1, 2}), viewer="u1"),
        # Read for new work: u1's note from a partially tracked run is left out.
        AllowedSources(ids=frozenset({1, 2}), viewer="u1", complete_notes_only=True),
    ]
    cases = [
        {},
        {"prov_sources": [1, 2]},
        {"prov_sources": [1, 3]},
        {"prov_repositories": ["a/b/c"]},
        {"prov_repositories": ["a/b/c", "a/b/d"]},
        {"prov_sources": [1], "prov_repositories": ["a/b/c"]},
        {"prov_sources": [1], "prov_repositories": ["a/b/d"]},
        {"prov_sources": [3], "prov_repositories": ["a/b/c"]},
        {"prov_sources": [3], "prov_repositories": ["NONE"]},
        {"prov_sources": [], "prov_repositories": []},
        # Lists an older engine stored as their JSON text.
        {"prov_repositories": '["a/b/c"]'},
        {"prov_repositories": '["a/b/c", "a/b/d"]'},
        {"prov_sources": "[1, 2]", "prov_repositories": '["a/b/c"]'},
        {"prov_sources": "[3]"},
        {"prov_repositories": '["NONE"]'},
        {"prov_repositories": "[]", "prov_sources": "[]"},
        {"prov_repositories": '["", "a/b/c"]'},
        {"prov_repositories": '[" a/b/c"]'},
        # Text the in-query reader cannot read as JSON does: JSON escapes,
        # punctuation inside a name, an id that is not an integer, or no JSON
        # at all. Hidden whenever a read filters.
        {"prov_repositories": '["a\\/b\\/c"]'},
        {"prov_repositories": '["a/b/c", "a/b/\\u0064"]'},
        {"prov_repositories": '["a/b/\\"d"]'},
        {"prov_repositories": '["a/b/c", "a/b/c,d"]'},
        {"prov_repositories": '["a/b/[d]"]'},
        {"prov_repositories": '["a/b/c"]', "prov_sources": '["1"]'},
        {"prov_sources": "[1.0]"},
        {"prov_sources": "[true]"},
        {"prov_repositories": "[a/b/c]"},
        {"prov_repositories": '["NONE"]', "prov_sources": '[1, "x"]'},
        # Notes by verified authors, alone and on an import.
        {"prov_authors": ["u1"], "prov_partial": True},
        {"prov_authors": ["u1"], "prov_sources": [3], "prov_repositories": ["a/b/c"]},
        # An untagged import a write tied to no source touched later.
        {"prov_repositories": ["NONE", "a/b/c"]},
        # Notes by two authors, where it is known whose run missed a source.
        *(
            {
                "prov_authors": ["u1", "u2"],
                "prov_partial": True,
                "prov_note_values": "{}",
                "prov_note_partial": [author],
            }
            for author in ("u1", "u2")
        ),
    ]
    for index, props in enumerate(cases):
        graph.query(
            "CREATE (n:Case {index: $index}) SET n += $props",
            {"props": props, "index": index},
        )

    for allowed in readers:
        shown = graph.query(
            f"MATCH (n:Case) WHERE {visible_cypher('n')} "
            "RETURN n.index ORDER BY n.index",
            allowed_params(allowed),
        ).result_set

        assert [row[0] for row in shown] == [
            index for index, props in enumerate(cases) if not is_hidden(props, allowed)
        ], allowed
    # Removed alone: what records it is hidden, the rest shown.
    assert [
        index for index, props in enumerate(cases) if is_hidden(props, readers[4])
    ] == [4, 6, 11, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27]
    # Only what records no source, or every source it records allowed: the
    # NONE marker no longer shows an element that records a source (8, 30).
    assert [
        index for index, props in enumerate(cases) if not is_hidden(props, readers[0])
    ] == [0, 1, 3, 5, 9, 10, 12, 14, 15, 16, 28, 30, 31, 32]
    assert [
        index for index, props in enumerate(cases) if not is_hidden(props, readers[3])
    ] == [0, 9, 14, 15, 28, 31, 32]
    # With notes their authors' own, u1 sees its own notes (28, 31, 32) and the imports
    # every source of which is allowed (1); records with no verified author
    # (0, 9, 14, 15) show to no one.
    assert [
        index for index, props in enumerate(cases) if not is_hidden(props, readers[7])
    ] == [1, 28, 31, 32]
    # For new work, not those a run of its own missed a source for.
    assert [
        index for index, props in enumerate(cases) if not is_hidden(props, readers[8])
    ] == [1, 32]
    # Naming sources by id hides the untagged imports among those (3, 10, 16, 30).
    assert [
        index for index, props in enumerate(cases) if not is_hidden(props, readers[6])
    ] == [0, 1, 5, 9, 12, 14, 15, 28, 31, 32]


def test_reads_fill_their_page_from_the_one_allowed_source(graph):
    recording = _Recording(graph)
    backend = FalkorDBGraphBackend(
        Settings(), graph_provider=lambda _pot: recording, embedder=_Embedder()
    )
    ensure_pot_indexes(
        graph, vector_dimensions=_Embedder.dimensions, vector_min_facts=0
    )
    writing: dict[str, int | None] = {"id": None}
    allowed: dict[str, list[int] | None] = {"ids": None}
    stores = (backend, InMemoryGraphPlanStore(), InMemoryGraphInboxStore())
    runtime = build_graph_runtime_with_sources(
        *stores,
        source_id=lambda pot_id: writing["id"],
        allowed_source_ids=lambda pot_id: allowed["ids"],
    )

    def write(runtime, source: int | None, subject: str, count: int) -> None:
        writing["id"] = source
        operations = [
            {
                "op": "link_entities",
                "subgraph": "infra_topology",
                "subject": {"key": f"service:{subject}", "type": "Service"},
                "predicate": "DEPENDS_ON",
                "object": {"key": f"service:o{subject}x{n}", "type": "Service"},
                "truth": "source_observation",
                "evidence": [{"source_ref": "repo:manifest"}],
                "description": f"{subject} depends on o{subject}x{n}",
            }
            for n in range(count)
        ]
        proposal = runtime.propose({"operations": operations}, pot_id=POT)
        assert proposal.ok, proposal
        assert runtime.commit(proposal.plan_id, pot_id=POT, verify=True).ok

    for source in SOURCES:
        write(runtime, source, f"s{source}", PER_SOURCE)
    reads = runtime.backend

    def read(page: int = 10) -> dict[str, set[str]]:
        """Each read path's subjects, from a fresh query log."""
        recording.queries.clear()
        claims = reads.claim_query.find_claims(ClaimQueryFilter(pot_id=POT, limit=10))
        found = reads.semantic.search(pot_id=POT, query="depends on", k=10)
        sliced = reads.inspection.slice(
            pot_id=POT,
            filter_=ClaimQueryFilter(
                pot_id=POT, predicate_in=("DEPENDS_ON",), limit=10
            ),
        )
        around = reads.inspection.neighborhood(pot_id=POT, entity_key="service:s2")
        entities = reads.claim_query.entity_properties_many(
            pot_id=POT,
            entity_keys=("service:s1", "service:s2", "service:n", "service:m"),
        )
        assert len(claims) == len(found) == len(sliced.edges) == page
        return {
            "claims": {row.subject_key for row in claims},
            "search": {row.subject_key for row in found},
            "slice": {edge.from_key for edge in sliced.edges},
            "around": {node.key for node in around.nodes},
            "entities": {key for key, props in entities.items() if props},
        }

    everything = read()
    # Not filtering: no query carries a visibility predicate.
    assert not any("prov_" in query for query in recording.queries)
    assert everything["around"] >= {"service:s2", "service:os2x0"}

    # One source of 20 allowed: every page is still full, from it alone.
    allowed["ids"] = [1]
    assert read() == {
        "claims": {"service:s1"},
        "search": {"service:s1"},
        "slice": {"service:s1"},
        "around": set(),
        "entities": {"service:s1"},
    }
    # The search is answered by the vector index, filtered in its query, not
    # by the lexical scan it falls back to.
    recording.queries.clear()
    assert len(reads.semantic.search(pot_id=POT, query="depends on", k=10)) == 10
    assert any(
        "queryRelationships" in q and "prov_sources" in q for q in recording.queries
    )
    assert not any("RELATES_TO]->(b:Entity" in q for q in recording.queries)

    # Then a write tied to no source, and one stored before sources were
    # recorded: allowing nothing shows only those.
    write(runtime, None, "n", 1)
    write(build_graph_runtime_with_sources(*stores), None, "m", 1)
    allowed["ids"] = []
    shown = read(page=2)
    assert shown == {
        "claims": {"service:n", "service:m"},
        "search": {"service:n", "service:m"},
        "slice": {"service:n", "service:m"},
        "around": set(),
        "entities": {"service:n", "service:m"},
    }


def test_falkordb_keeps_each_kind_of_provenance_and_filters_by_it(graph):
    backend = FalkorDBGraphBackend(
        Settings(), graph_provider=lambda _pot: graph, embedder=_Embedder()
    )
    ensure_pot_indexes(
        graph, vector_dimensions=_Embedder.dimensions, vector_min_facts=0
    )
    host: dict = {"id": None, "repo": None, "author": None, "ids": None, "repos": None}
    stores = (backend, InMemoryGraphPlanStore(), InMemoryGraphInboxStore())
    runtime = build_graph_runtime_with_sources(
        *stores,
        source_repository=lambda pot_id: host["repo"],
        source_id=lambda pot_id: host["id"],
        allowed_repositories=lambda pot_id: host["repos"],
        allowed_source_ids=lambda pot_id: host["ids"],
        note_author=lambda pot_id: host["author"],
    )

    def write(object_: str, *, id_=None, repo=None, author=None, runtime=runtime):
        host.update(id=id_, repo=repo, author=author)
        proposal = runtime.propose(
            {
                "operations": [
                    {
                        "op": "link_entities",
                        "subgraph": "infra_topology",
                        "subject": {"key": f"service:{object_}x", "type": "Service"},
                        "predicate": "DEPENDS_ON",
                        "object": {"key": f"service:{object_}", "type": "Service"},
                        "truth": "source_observation",
                        "evidence": [{"source_ref": "repo:manifest"}],
                        "description": f"{object_}x depends on {object_}",
                    }
                ]
            },
            pot_id=POT,
        )
        assert proposal.ok, proposal
        assert runtime.commit(proposal.plan_id, pot_id=POT, verify=True).ok

    # One fact from two sources; a complete note, then a partial one; an
    # untagged import; a legacy note.
    write("b", id_=5, repo="github.com/acme/a")
    write("b", id_=9, repo="github.com/acme/b")
    write("c", author=NoteAuthor("alice", complete=True))
    write("c", author=NoteAuthor("bob"))
    write("d", repo="github.com/acme/a")
    write("e", runtime=build_graph_runtime_with_sources(*stores))

    def found() -> dict:
        rows = runtime.backend.claim_query.find_claims(ClaimQueryFilter(pot_id=POT))
        return {row.object_key: provenance_of(row.properties) for row in rows}

    stored = found()
    assert stored["service:b"].kind == "import"
    assert stored["service:b"].source_ids == (5, 9)
    assert (stored["service:c"].kind, stored["service:c"].authors) == (
        "note",
        ("alice", "bob"),
    )
    assert not stored["service:c"].complete
    assert stored["service:d"].kind == "untagged_import"
    assert stored["service:e"].kind == "legacy_note"
    # Filtered inside the query: an id allow list hides the untagged import,
    # even with its repository allowed, and what is known from a source not
    # allowed; notes stay.
    host["ids"], host["repos"] = [5], ["github.com/acme/a", "github.com/acme/b"]
    assert set(found()) == {"service:c", "service:e"}
    host["ids"] = [5, 9]
    assert set(found()) == {"service:b", "service:c", "service:e"}
    searched = runtime.backend.semantic.search(pot_id=POT, query="depends on", k=10)
    assert {row.object_key for row in searched} == set(found())


def test_falkordb_shows_a_notes_values_on_a_shared_entity_only_to_its_author(graph):
    """The store fills in a description from a summary, and both from a name;
    none of it may carry one author's words to another."""
    backend = FalkorDBGraphBackend(
        Settings(), graph_provider=lambda _pot: graph, embedder=_Embedder()
    )
    ensure_pot_indexes(
        graph, vector_dimensions=_Embedder.dimensions, vector_min_facts=0
    )
    host: dict = {"id": None, "who": None}
    runtime = build_graph_runtime_with_sources(
        backend,
        InMemoryGraphPlanStore(),
        InMemoryGraphInboxStore(),
        source_id=lambda pot_id: host["id"],
        allowed_source_ids=lambda pot_id: [5],
        note_author=lambda pot_id: NoteAuthor(host["who"]) if host["who"] else None,
        viewer=lambda pot_id: host["who"] or "importer",
    )

    def write(who: str | None, **fields) -> None:
        host.update(id=None if who else 5, who=who)
        operation = {
            "op": "link_entities",
            "subgraph": "infra_topology",
            "subject": {"key": f"service:{who or 'import'}", "type": "Service"},
            "predicate": "DEPENDS_ON",
            "object": {"key": "service:b", "type": "Service", **fields},
            "truth": "source_observation",
            "evidence": [{"source_ref": "repo:manifest"}],
            "description": f"{who} depends on it",
        }
        proposal = runtime.propose({"operations": [operation]}, pot_id=POT)
        assert proposal.ok, proposal
        committed = runtime.commit(proposal.plan_id, pot_id=POT, verify=True)
        assert committed.ok, committed
        # What a note may not replace is not reported as lost.
        readback = committed.verification.content_readback
        assert not [m for m in readback["mismatches"] if "entity_key" in m]

    def shown(who: str) -> tuple:
        host.update(id=None, who=who)
        query, key = runtime.backend.claim_query, "service:b"
        around = runtime.backend.inspection.neighborhood(pot_id=POT, entity_key=key)
        (node,) = [node for node in around.nodes if node.key == key]
        assert query.entity_labels(pot_id=POT, entity_keys=[key])[key]
        views = [
            tuple(props.get(name) for name in ("name", "summary", "description"))
            for props in (
                query.entity_properties(pot_id=POT, entity_key=key),
                query.entity_properties_many(pot_id=POT, entity_keys=[key])[key],
                node.properties,
            )
        ]
        assert len(set(views)) == 1
        return views[0]

    write("bob")
    write("alice", name="her name", summary="her words")
    write("bob", name="his name")
    assert shown("alice") == ("her name", "her words", "her words")
    assert shown("bob") == ("his name", "his name", "his name")
    write(None, name="the name", description="the words")
    assert shown("alice") == shown("bob") == ("the name", "the words", "the words")
    write("alice", name='her "name", again')
    assert shown("alice") == ('her "name", again', "the words", "the words")
    assert shown("bob") == ("the name", "the words", "the words")


def test_a_path_names_the_source_of_each_step(graph):
    """Two entities of one source may be linked by another alone, so an answer
    made from the path rests on both."""
    backend = FalkorDBGraphBackend(
        Settings(), graph_provider=lambda _pot: graph, embedder=_Embedder()
    )
    ensure_pot_indexes(
        graph, vector_dimensions=_Embedder.dimensions, vector_min_facts=0
    )
    host: dict = {"ids": None, "opened": None}
    runtime = build_graph_runtime_with_sources(
        backend,
        InMemoryGraphPlanStore(),
        InMemoryGraphInboxStore(),
        source_id=lambda pot_id: 2,
        allowed_source_ids=lambda pot_id: host["ids"],
        opened=lambda pot_id: host["opened"],
    )
    operation = {
        "op": "link_entities",
        "subgraph": "infra_topology",
        "subject": {"key": "service:a", "type": "Service"},
        "predicate": "DEPENDS_ON",
        "object": {"key": "service:b", "type": "Service"},
        "truth": "source_observation",
        "evidence": [{"source_ref": "repo:manifest"}],
        "description": "since the outage",
    }
    proposal = runtime.propose({"operations": [operation]}, pot_id=POT)
    assert runtime.commit(proposal.plan_id, pot_id=POT, verify=True).ok, proposal
    graph.query("MATCH (e:Entity) SET e.prov_sources = [1]")

    def path():
        return runtime.backend.inspection.path(
            pot_id=POT, from_key="service:b", to_key="service:a"
        )

    host["ids"] = [1, 2]
    with noting_sources() as shown_by:
        (edge,) = path().edges
        assert shown_by(json.dumps([edge.from_key, edge.to_key])) == [1, 2]
    around = runtime.backend.inspection.neighborhood(pot_id=POT, entity_key="service:a")
    assert (edge,) == around.edges
    host["ids"] = [1]
    assert path().edges == ()
    # Opened by its source, the step still tells only that it is there.
    host["opened"] = [(2, "github.com/acme/b", ["DEPENDS_ON"])]
    (edge,) = path().edges
    assert edge.properties["opened"] is True and "outage" not in repr(edge)


def test_an_opened_predicate_passes_the_in_query_rule_only_on_claim_edges(graph):
    readers = [
        AllowedSources(ids=frozenset({1}), repositories=frozenset({"a/b/c"})),
        AllowedSources(
            ids=frozenset({1}),
            repositories=frozenset({"a/b/c"}),
            opened_ids=frozenset({(2, "DEPENDS_ON")}),
            opened_repositories=frozenset({("a/b/d", "DEPENDS_ON")}),
            require_source_ids=True,
        ),
        # Opened by id alone: a claim that also records the repository's
        # name is not shown through it.
        AllowedSources(
            ids=frozenset({1}),
            repositories=frozenset({"a/b/c"}),
            opened_ids=frozenset({(2, "DEPENDS_ON")}),
        ),
    ]
    cases = [
        ("DEPENDS_ON", {"prov_sources": [1], "prov_repositories": ["a/b/c"]}),
        ("DEPENDS_ON", {"prov_sources": [2], "prov_repositories": ["a/b/d"]}),
        ("OWNED_BY", {"prov_sources": [2], "prov_repositories": ["a/b/d"]}),
        (
            "DEPENDS_ON",
            {"prov_sources": [1, 2], "prov_repositories": ["a/b/c", "a/b/d"]},
        ),
        (
            "DEPENDS_ON",
            {"prov_sources": [2, 3], "prov_repositories": ["a/b/d", "a/b/e"]},
        ),
        ("DEPENDS_ON", {"prov_sources": "[2]", "prov_repositories": '["a/b/d"]'}),
    ]
    for index, (predicate, props) in enumerate(cases):
        graph.query(
            "CREATE (:Case {index: $index})-[r:RELATES_TO {name: $name}]->(:Case)"
            " SET r += $props",
            {"props": props, "index": index, "name": predicate},
        )
        graph.query(
            "CREATE (n:Node {index: $index}) SET n += $props",
            {"props": props, "index": index},
        )
    for allowed in readers:
        edges = graph.query(
            f"MATCH (a:Case)-[r:RELATES_TO]->() WHERE {visible_cypher('r')} "
            "RETURN a.index ORDER BY a.index",
            allowed_params(allowed),
        ).result_set
        assert [row[0] for row in edges] == [
            index
            for index, (predicate, props) in enumerate(cases)
            if not is_hidden(props, allowed, predicate)
        ], allowed
        # An entity never passes through an opening.
        nodes = graph.query(
            f"MATCH (n:Node) WHERE {visible_cypher('n')} RETURN n.index ORDER BY n.index",
            allowed_params(allowed),
        ).result_set
        assert [row[0] for row in nodes] == [
            index
            for index, (_, props) in enumerate(cases)
            if not is_hidden(props, allowed)
        ], allowed
    assert [
        index
        for index, (predicate, props) in enumerate(cases)
        if not is_hidden(props, readers[1], predicate)
    ] == [0, 1, 3, 5]
    assert [
        index
        for index, (predicate, props) in enumerate(cases)
        if not is_hidden(props, readers[2], predicate)
    ] == [0]


def test_a_read_through_an_opened_source_shows_claims_by_structure_alone(graph):
    backend = FalkorDBGraphBackend(
        Settings(), graph_provider=lambda _pot: graph, embedder=_Embedder()
    )
    ensure_pot_indexes(
        graph, vector_dimensions=_Embedder.dimensions, vector_min_facts=0
    )
    host: dict = {"id": None, "repo": None, "ids": None, "names": None, "opened": None}
    runtime = build_graph_runtime_with_sources(
        backend,
        InMemoryGraphPlanStore(),
        InMemoryGraphInboxStore(),
        source_id=lambda pot_id: host["id"],
        source_repository=lambda pot_id: host["repo"],
        allowed_source_ids=lambda pot_id: host["ids"],
        allowed_repositories=lambda pot_id: host["names"],
        opened=lambda pot_id: host["opened"],
    )

    def write(source, repo, predicate, obj, text, obj_type="Service"):
        host["id"], host["repo"] = source, repo
        proposal = runtime.propose(
            {
                "operations": [
                    {
                        "op": "link_entities",
                        "subgraph": "infra_topology",
                        "subject": {"key": "service:invoices", "type": "Service"},
                        "predicate": predicate,
                        "object": {"key": obj, "type": obj_type},
                        "truth": "source_observation",
                        "evidence": [{"source_ref": "repo:manifest"}],
                        "description": text,
                    }
                ]
            },
            pot_id=POT,
        )
        assert proposal.ok, proposal
        assert runtime.commit(proposal.plan_id, pot_id=POT, verify=True).ok

    write(1, "github.com/acme/a", "DEPENDS_ON", "service:auth", "invoices calls auth")
    write(
        2,
        "github.com/acme/b",
        "DEPENDS_ON",
        "service:ledger",
        "since the Dec 12 outage",
    )
    write(
        2,
        "github.com/acme/b",
        "USES",
        "datastore:vault",
        "reads the vault token",
        "DataStore",
    )
    host.update(ids=[1], names=["github.com/acme/a"])
    reads = runtime.backend

    def shown():
        claims = reads.claim_query.find_claims(ClaimQueryFilter(pot_id=POT))
        found = reads.semantic.search(pot_id=POT, query="invoices ledger", k=10)
        around = reads.inspection.neighborhood(
            pot_id=POT, entity_key="service:invoices"
        )
        return claims, found, around

    claims, found, around = shown()
    assert {row.object_key for row in claims} == {"service:auth"}
    assert {edge.to_key for edge in around.edges} == {"service:auth"}

    host["opened"] = [(2, "github.com/acme/b", ["DEPENDS_ON"])]
    claims, found, around = shown()
    by_object = {row.object_key: row for row in claims}
    assert set(by_object) == {"service:auth", "service:ledger"}
    assert (
        by_object["service:ledger"].fact == "service:invoices depends on service:ledger"
    )
    assert by_object["service:ledger"].description is None
    assert {row.object_key for row in found} <= {"service:auth", "service:ledger"}
    edges = {edge.to_key: edge for edge in around.edges}
    assert set(edges) == {"service:auth", "service:ledger"}
    assert edges["service:ledger"].properties["opened"] is True
    for text in ("outage", "vault"):
        assert text not in repr((claims, found, around))
    assert by_object["service:ledger"].claim_key.startswith("opened:")
    # A search meets the structure, never the words its source wrote, and one
    # over dates or evidence meets no opened claim at all.
    search = reads.semantic.search
    assert "service:ledger" in {
        row.object_key for row in search(pot_id=POT, query="what is the ledger", k=5)
    }
    assert "service:ledger" not in {
        row.object_key for row in search(pot_id=POT, query="december outage", k=5)
    }
    dated = ClaimQueryFilter(
        pot_id=POT, valid_at_after=datetime(2000, 1, 1, tzinfo=timezone.utc)
    )
    assert {row.object_key for row in reads.claim_query.find_claims(dated)} == {
        "service:auth"
    }
    # Neither does a slice that asks about the words, nor one that includes
    # what has ended, once the claim no longer holds.
    slice_ = reads.inspection.slice
    for asked in (
        {"exact_text_in": ("since the dec 12 outage",)},
        {"fact_query": "december outage"},
    ):
        edges = slice_(pot_id=POT, filter_=ClaimQueryFilter(pot_id=POT, **asked)).edges
        assert "service:ledger" not in {edge.to_key for edge in edges}, asked
    ledger = "MATCH ()-[r:RELATES_TO]->(o:Entity {entity_key: 'service:ledger'}) "
    ended = ClaimQueryFilter(pot_id=POT, include_invalidated=True)

    def ledger_edges() -> int:
        edges = slice_(pot_id=POT, filter_=ended).edges
        return sum(edge.to_key == "service:ledger" for edge in edges)

    assert ledger_edges() == 1
    graph.query(ledger + "SET r.valid_until = '2020-01-01T00:00:00+00:00'")
    assert ledger_edges() == 0
    graph.query(ledger + "SET r.valid_until = null")
    # One the reader's own source knows too needs both: their own and the
    # opened. Every read finds it alike.
    graph.query(
        ledger + "SET r.prov_sources = [1, 2], "
        "r.prov_repositories = ['github.com/acme/a', 'github.com/acme/b']"
    )
    claims, found, around = shown()
    assert {row.object_key for row in claims} == {"service:auth", "service:ledger"}
    assert "service:ledger" in {row.object_key for row in found}
    assert "service:ledger" in {edge.to_key for edge in around.edges}
    assert "outage" not in repr((claims, found, around))
    # Who may see a claim is judged by its sources however many they are.
    many = list(range(100, 150))
    graph.query(
        "MATCH ()-[r:RELATES_TO]->(o:Entity {entity_key: 'service:ledger'}) "
        "SET r.prov_sources = $ids",
        {"ids": [2, *many]},
    )
    host["opened"] = [
        (source, "github.com/acme/b", ["DEPENDS_ON"]) for source in (2, *many)
    ]
    assert "outage" not in repr(shown())
    assert "service:ledger" not in {node.key for node in around.nodes}
