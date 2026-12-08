"""FalkorDB leaves out knowledge from hidden sources inside its own queries."""

import os
import uuid
from urllib.parse import urlparse

import pytest
from redis.exceptions import ResponseError

from potpie_context_engine.adapters.outbound.graph.backends.falkordb_backend import (
    FalkorDBGraphBackend,
)
from potpie_context_engine.adapters.outbound.graph.falkordb_writer import (
    FalkorDBGraphWriter,
)
from potpie_context_engine.adapters.outbound.graph.canonical_claim_query import (
    hidden_params,
    visible_cypher,
)
from potpie_context_engine.core.ports.claim_query import (
    ClaimQueryFilter,
    HiddenSources,
)
from potpie_context_engine.core.repository_visibility import is_hidden
from potpie_context_engine.core.runtime import build_graph_runtime
from potpie_context_engine.testing import (
    InMemoryGraphInboxStore,
    InMemoryGraphPlanStore,
)

from tests.embedded_falkordb import embedded_falkordb

pytestmark = pytest.mark.integration

POT = "pot"
SOURCES = range(1, 21)
PER_SOURCE = 10


class Settings:
    def is_enabled(self):
        return True

    def falkordb_graph_name(self):
        return "hidden_sources"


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

    def __getattr__(self, name):
        return getattr(self._graph, name)


@pytest.fixture(params=("lite", "server"))
def graph(request, tmp_path):
    if request.param == "lite":
        with embedded_falkordb(tmp_path / "hidden.db") as database:
            yield database.select_graph("hidden_sources")
        return
    endpoint = os.getenv("PROTOCOL_TEST_FALKORDB_URL")
    if not endpoint:
        pytest.skip("set PROTOCOL_TEST_FALKORDB_URL for native server evidence")
    from falkordb import FalkorDB

    parsed = urlparse(endpoint)
    database = FalkorDB(host=parsed.hostname, port=parsed.port or 6379)
    native = database.select_graph(f"hidden_{uuid.uuid4().hex}")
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
        HiddenSources(ids=frozenset({1, 2}), repositories=frozenset({"a/b/c"})),
        # Readers that hide by one kind of source only.
        HiddenSources(repositories=frozenset({"a/b/c"})),
        HiddenSources(ids=frozenset({1, 2})),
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
        {"prov_sources": [1], "prov_repositories": ["NONE"]},
        # Lists an older engine stored as their JSON text.
        {"prov_repositories": '["a/b/c"]'},
        {"prov_repositories": '["a/b/c", "a/b/d"]'},
        {"prov_sources": "[1, 2]", "prov_repositories": '["a/b/c"]'},
        {"prov_sources": "[3]"},
        {"prov_repositories": '["NONE"]'},
        {"prov_repositories": "[]", "prov_sources": "[]"},
        {"prov_repositories": '["", "a/b/d"]'},
        {"prov_repositories": '[" a/b/c"]'},
        # Text the in-query reader cannot read as JSON does: JSON escapes,
        # punctuation inside a name, an id that is not an integer, or no JSON
        # at all. Hidden whenever anything is.
        {"prov_repositories": '["a\\/b\\/c"]'},
        {"prov_repositories": '["a/b/c", "a/b/\\u0064"]'},
        {"prov_repositories": '["a/b/\\"d"]'},
        {"prov_repositories": '["a/b/d", "a/b/c,d"]'},
        {"prov_repositories": '["a/b/[d]"]'},
        {"prov_repositories": '["a/b/d"]', "prov_sources": '["1"]'},
        {"prov_sources": "[3.0]"},
        {"prov_sources": "[true]"},
        {"prov_repositories": "[a/b/d]"},
        {"prov_repositories": '["NONE"]', "prov_sources": '[3, "x"]'},
    ]
    for index, props in enumerate(cases):
        graph.query(
            "CREATE (n:Case {index: $index}) SET n += $props",
            {"props": props, "index": index},
        )

    for hidden in readers:
        shown = graph.query(
            f"MATCH (n:Case) WHERE {visible_cypher('n')} "
            "RETURN n.index ORDER BY n.index",
            hidden_params(hidden),
        ).result_set

        assert [row[0] for row in shown] == [
            index for index, props in enumerate(cases) if not is_hidden(props, hidden)
        ], hidden


def test_reads_fill_their_page_when_most_sources_are_hidden(graph):
    recording = _Recording(graph)
    backend = FalkorDBGraphBackend(
        Settings(), graph_provider=lambda: recording, embedder=_Embedder()
    )
    FalkorDBGraphWriter._ensure_indexes_sync(graph, _Embedder.dimensions)
    writing: dict[str, int | None] = {"id": None}
    hidden: list[int] = []
    runtime = build_graph_runtime(
        backend,
        InMemoryGraphPlanStore(),
        InMemoryGraphInboxStore(),
        source_id=lambda pot_id: writing["id"],
        hidden_source_ids=lambda pot_id: hidden,
    )
    for source in SOURCES:
        writing["id"] = source
        operations = [
            {
                "op": "link_entities",
                "subgraph": "infra_topology",
                "subject": {"key": f"service:s{source}", "type": "Service"},
                "predicate": "DEPENDS_ON",
                "object": {"key": f"service:o{source}x{n}", "type": "Service"},
                "truth": "source_observation",
                "evidence": [{"source_ref": "repo:manifest"}],
                "description": f"s{source} depends on o{source}x{n}",
            }
            for n in range(PER_SOURCE)
        ]
        proposal = runtime.propose({"operations": operations}, pot_id=POT)
        assert proposal.ok, proposal
        assert runtime.commit(proposal.plan_id, pot_id=POT, verify=True).ok
    reads = runtime.backend

    def read() -> dict[str, set[str]]:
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
            pot_id=POT, entity_keys=("service:s1", "service:s2")
        )
        assert len(claims) == len(found) == len(sliced.edges) == 10
        return {
            "claims": {row.subject_key for row in claims},
            "search": {row.subject_key for row in found},
            "slice": {edge.from_key for edge in sliced.edges},
            "around": {node.key for node in around.nodes},
            "entities": {key for key, props in entities.items() if props},
        }

    everything = read()
    # Nothing hidden: no query carries a visibility predicate.
    assert not any("prov_" in query for query in recording.queries)
    assert everything["around"] >= {"service:s2", "service:o2x0"}

    # 19 of 20 sources hidden: every page is still full, from source 1 alone.
    hidden[:] = [source for source in SOURCES if source != 1]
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
