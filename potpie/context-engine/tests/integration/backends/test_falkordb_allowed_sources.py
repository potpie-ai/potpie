"""FalkorDB shows only knowledge from allowed sources, inside its own queries."""

import os
import uuid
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
from potpie_context_engine.core.repository_visibility import is_hidden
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
    # Only what records every source allowed, no source, or the NONE marker.
    assert [
        index for index, props in enumerate(cases) if not is_hidden(props, readers[0])
    ] == [0, 1, 3, 5, 8, 9, 10, 12, 14, 15, 16]
    assert [
        index for index, props in enumerate(cases) if not is_hidden(props, readers[3])
    ] == [0, 8, 9, 14, 15]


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
