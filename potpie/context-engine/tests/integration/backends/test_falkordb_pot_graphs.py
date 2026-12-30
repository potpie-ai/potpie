"""One FalkorDB graph per pot, on an isolated server and on Lite."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import os
import uuid

import pytest
from redis.exceptions import ResponseError

from potpie_context_engine.adapters.outbound.graph import (
    falkordb_adoption,
    falkordb_atomic,
    falkordb_journal,
    falkordb_pots,
)
from potpie_context_engine.adapters.outbound.graph.backends.falkordb_backend import (
    FalkorDBGraphBackend,
)
from potpie_context_engine.adapters.outbound.graph.falkordb_adoption import (
    adopted_key,
)
from potpie_context_engine.adapters.outbound.graph.falkordb_record_ids import (
    backfill_record_ids,
)
from potpie_context_engine.adapters.outbound.graph.falkordb_pots import (
    POT_RANGE_INDEXES,
    FalkorDBGraphProvider,
    existing_indexes,
    pot_graph_name,
)
from potpie_context_engine.application.services.graph_service import (
    DefaultGraphService,
)
from potpie_context_engine.core.mutation_execution import MutationPersistenceError
from potpie_context_engine.core.graph_mutations import (
    EdgeDelete,
    EdgeUpsert,
    EntityUpsert,
    ProvenanceContext,
)
from potpie_context_engine.core.ports.agent_context import SearchRequest
from potpie_context_engine.core.ports.claim_query import ClaimQueryFilter
from potpie_context_engine.core.reconciliation import MutationBatch

from tests.embedded_falkordb import embedded_falkordb

pytestmark = pytest.mark.integration


class Settings:
    def __init__(self, base):
        self._base = base

    def is_enabled(self):
        return True

    def falkordb_graph_name(self):
        return self._base

    def falkordb_mode(self):
        return "server"

    def falkordb_url(self):
        # Never dialed: the tests hand the provider an open database.
        return "redis://unused"


class Embedder:
    name, dimensions = "three", 3

    def embed(self, text):
        return (1.0, 0.0, 0.0) if "db" in text else (0.0, 1.0, 0.0)

    def embed_many(self, texts):
        return [self.embed(text) for text in texts]


class Provider(FalkorDBGraphProvider):
    """The production provider over a database the test owns."""

    def __init__(self, database, base, **options):
        super().__init__(Settings(base), ensure_indexes=True, **options)
        self._database = database


@pytest.fixture(params=("lite", "server"))
def database(request, tmp_path):
    if request.param == "lite":
        with embedded_falkordb(tmp_path / "pots.db") as embedded:
            yield embedded
        return
    endpoint = os.getenv("PROTOCOL_TEST_FALKORDB_URL")
    if not endpoint:
        pytest.skip("set PROTOCOL_TEST_FALKORDB_URL for native server evidence")
    from falkordb import FalkorDB

    server = FalkorDB.from_url(endpoint)
    yield server
    server.connection.close()


@pytest.fixture
def base(database):
    name = f"pots_{uuid.uuid4().hex}"
    yield name
    client = database.connection
    for key in client.scan_iter(match=name + "*"):
        client.delete(key)


def pots_backend(database, base, embedder=None, **options):
    return FalkorDBGraphBackend(
        Settings(base),
        graph_provider=Provider(database, base, **options),
        embedder=embedder,
    )


def shared_backend(database, base, embedder=None):
    """A backend that keeps every pot in one graph, as engines before this did."""
    shared = database.select_graph(base)
    return FalkorDBGraphBackend(
        Settings(base), graph_provider=lambda _pot: shared, embedder=embedder
    )


def dependency(target, *, summary="serves requests"):
    return MutationBatch(
        entity_upserts=[
            EntityUpsert("service:web", ("Entity", "Service"), {"summary": summary}),
            EntityUpsert(target, ("Entity", "Service")),
        ],
        edge_upserts=[
            EdgeUpsert(
                "DEPENDS_ON",
                "service:web",
                target,
                {
                    "claim_key": f"web-needs-{target}",
                    "source_ref": "config",
                    "source_system": "inventory",
                    "truth": "authoritative_fact",
                    "fact": f"web depends on {target}",
                },
            )
        ],
    )


def write(backend, pot_id, batch, mutation_id):
    return backend.mutation.apply(
        batch,
        expected_pot_id=pot_id,
        provenance_context=ProvenanceContext(mutation_id=mutation_id),
    )


def objects(backend, pot_id):
    rows = backend.claim_query.find_claims(ClaimQueryFilter(pot_id=pot_id))
    return sorted(row.object_key for row in rows)


def test_each_pot_is_written_to_and_read_from_its_own_indexed_graph(database, base):
    backend = pots_backend(database, base)
    write(backend, "pot-a", dependency("service:db"), "a1")
    write(backend, "pot-b", dependency("service:cache"), "b1")

    assert objects(backend, "pot-a") == ["service:db"]
    assert objects(backend, "pot-b") == ["service:cache"]
    assert backend.graph_provider.pot_ids() == ["pot-a", "pot-b"]
    graph = database.select_graph(pot_graph_name(base, "pot-a"))
    assert graph.ro_query("MATCH (e:Entity) RETURN count(e)").result_set == [[2]]
    assert existing_indexes(graph) == set(POT_RANGE_INDEXES)


def test_an_index_a_busy_server_refused_is_created_by_the_next_write(
    database, base, monkeypatch
):
    backend = pots_backend(database, base)
    graph = backend.graph_provider("pot-a")
    run, refused, busy = graph.query, [], [True]

    def busy_during_first_write(statement, *args, **kwargs):
        if busy[0] and "RELATES_TO" in statement and "x.record_id" in statement:
            refused.append(statement)
            raise ResponseError("Max pending queries exceeded")
        return run(statement, *args, **kwargs)

    monkeypatch.setattr(graph, "query", busy_during_first_write)
    write(backend, "pot-a", dependency("service:db"), "a1")
    busy[0] = False
    assert refused
    assert ("RELATIONSHIP", "RELATES_TO", "record_id") not in existing_indexes(graph)

    write(backend, "pot-a", dependency("service:cache"), "a2")
    assert existing_indexes(graph) == set(POT_RANGE_INDEXES)
    assert objects(backend, "pot-a") == ["service:cache", "service:db"]


def test_reading_a_pot_nobody_wrote_creates_no_graph(database, base):
    backend = pots_backend(database, base)

    assert objects(backend, "never-written") == []
    assert backend.mutation.current_version("never-written") == 0
    assert backend.analytics.counts("never-written")["claims"] == 0
    assert (
        backend.inspection.neighborhood(
            pot_id="never-written", entity_key="service:web"
        ).edges
        == ()
    )
    # A profiled search replays its reads through GRAPH.PROFILE, which would
    # create the graph it is given.
    profiled = DefaultGraphService(backend).search(
        SearchRequest(
            pot_id="never-written",
            query="anything",
            include=("infra_topology",),
            scope={"service": "web"},
            profile=True,
            profile_plan=1,
        )
    )
    assert profiled.items == ()
    # The history read a mutation makes before it writes.
    assert (
        asyncio.run(
            backend.writer.claim_rows(
                "never-written", history_scopes=[("service:web", "DEPENDS_ON")]
            )
        )
        == []
    )
    assert backend.graph_provider.pot_ids() == []


def test_indexes_missing_from_a_cut_short_catalog_are_still_created(
    database, base, monkeypatch
):
    graph = database.select_graph(f"{base}:indexes")
    graph.query("CREATE INDEX FOR (x:Entity) ON (x.entity_key)")
    present = falkordb_pots.existing_indexes(graph)
    # A catalog cut short by RESULTSET_SIZE omits the index that exists.
    monkeypatch.setattr(falkordb_pots, "existing_indexes", lambda _graph: set())

    ranged, _ = falkordb_pots.ensure_pot_indexes(graph)

    monkeypatch.undo()
    assert ranged
    assert falkordb_pots.existing_indexes(graph) == {
        *present,
        *falkordb_pots.POT_RANGE_INDEXES,
    }


def test_a_pot_gets_its_vector_index_once_it_holds_enough_claims(
    database, base, monkeypatch
):
    # Ask the pot's size on every write, not once a minute.
    monkeypatch.setattr(falkordb_pots, "_VECTOR_RECHECK_S", 0.0)
    backend = pots_backend(database, base, embedder=Embedder(), vector_min_facts=2)
    graph = database.select_graph(pot_graph_name(base, "pot-a"))
    vector = ("RELATIONSHIP", "RELATES_TO", "fact_embedding")

    # Each write is checked against the claims the pot held before it.
    write(backend, "pot-a", dependency("service:db"), "a1")
    write(backend, "pot-a", dependency("service:cache"), "a2")
    assert vector not in existing_indexes(graph)

    write(backend, "pot-a", dependency("service:queue"), "a3")
    assert vector in existing_indexes(graph)
    found = backend.claim_query.find_claims(
        ClaimQueryFilter(pot_id="pot-a", fact_query="db", limit=1)
    )
    assert [row.object_key for row in found] == ["service:db"]
    assert found[0].properties["semantic_similarity"] > 0.9


def test_writers_to_different_pots_never_make_each_other_retry(
    database, base, monkeypatch
):
    backend = pots_backend(database, base)
    pots = [f"pot-{index}" for index in range(6)]
    for pot_id in pots:
        write(backend, pot_id, dependency("service:db"), "seed")
    attempts = []
    apply_watched = falkordb_atomic._apply_watched

    def counted(*args, **kwargs):
        attempts.append(kwargs["expected_pot_id"])
        return apply_watched(*args, **kwargs)

    monkeypatch.setattr(falkordb_atomic, "_apply_watched", counted)
    writes = [(pot_id, f"w{round}") for round in range(5) for pot_id in pots]
    with ThreadPoolExecutor(max_workers=len(pots)) as pool:
        results = list(
            pool.map(
                lambda item: write(
                    backend,
                    item[0],
                    dependency("service:db", summary=item[1]),
                    item[1],
                ),
                writes,
            )
        )

    assert all(result.ok for result in results)
    # A writer that lost its WATCH to another pot's writer would run twice.
    assert len(attempts) == len(writes)
    assert {backend.mutation.current_version(pot_id) for pot_id in pots} == {6}


def test_writers_to_one_pot_all_land_without_losing_an_update(database, base):
    backend = pots_backend(database, base)
    write(backend, "pot-a", dependency("service:db"), "seed")
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(
            pool.map(
                lambda index: write(
                    backend,
                    "pot-a",
                    MutationBatch(
                        entity_upserts=[
                            EntityUpsert(f"service:n{index}", ("Entity", "Service"))
                        ]
                    ),
                    f"w{index}",
                ),
                range(24),
            )
        )

    assert all(result.ok for result in results)
    assert backend.mutation.current_version("pot-a") == 25
    assert sorted(result.execution.version_after for result in results) == list(
        range(2, 26)
    )


def test_a_pot_in_the_shared_graph_is_copied_to_its_own_on_first_use(database, base):
    old = shared_backend(database, base, embedder=Embedder())
    # A plain callable cannot list the pots provisioning would index.
    assert "FalkorDBGraphProvider" in old.provision().detail
    first = write(old, "pot-a", dependency("service:db"), "a1")
    old.journal.activate(pot_id="pot-a", rollback_enabled=True)
    write(old, "pot-a", dependency("service:db", summary="changed"), "a2")
    write(old, "pot-b", dependency("service:cache"), "b1")
    shared = database.select_graph(base)
    count = "MATCH (n) RETURN count(n)"
    before = shared.ro_query(count).result_set

    # One claim is enough for this provider's vector index, so the copy below
    # carries one the way a large pot's does.
    backend = pots_backend(database, base, embedder=Embedder(), vector_min_facts=1)
    assert objects(backend, "pot-a") == ["service:db"]

    # Records, revision, receipts and journal all moved; the other pot did not.
    assert backend.mutation.current_version("pot-a") == 2
    graph = database.select_graph(pot_graph_name(base, "pot-a"))
    assert graph.ro_query("MATCH (e:Entity) RETURN count(e)").result_set == [[2]]
    assert (
        backend.claim_query.entity_properties(pot_id="pot-a", entity_key="service:web")[
            "summary"
        ]
        == "changed"
    )
    replay = write(backend, "pot-a", dependency("service:db"), "a1")
    assert replay.execution.version_after == first.execution.version_after
    state = backend.journal.journal_state("pot-a")
    assert state.sequence == 1 and state.head == "a2"
    assert backend.journal.get_receipt(pot_id="pot-a", commit_id="a2") is not None
    # Semantic search still finds the claim by its copied vector.
    found = backend.claim_query.find_claims(
        ClaimQueryFilter(pot_id="pot-a", fact_query="db", limit=5)
    )
    assert [row.object_key for row in found] == ["service:db"]
    assert found[0].properties["semantic_similarity"] > 0.9
    # The shared graph is left as it was, and the copy is recorded.
    assert shared.ro_query(count).result_set == before
    assert database.connection.sismember(adopted_key(base), "pot-a")

    # The copied pot takes new writes, journaled like before.
    write(backend, "pot-a", dependency("service:db", summary="after"), "a3")
    assert backend.journal.journal_state("pot-a").sequence == 2
    assert objects(backend, "pot-b") == ["service:cache"]
    assert backend.graph_provider.pot_ids() == ["pot-a", "pot-b"]


def test_provisioning_copies_every_pot_out_of_the_shared_graph(database, base):
    old = shared_backend(database, base)
    write(old, "pot-a", dependency("service:db"), "a1")
    write(old, "pot-b", dependency("service:cache"), "b1")

    backend = pots_backend(database, base)
    assert backend.provision().ok
    assert backend.graph_provider.pot_ids() == ["pot-a", "pot-b"]
    assert objects(backend, "pot-b") == ["service:cache"]


def test_records_from_before_record_id_take_writes_after_the_backfill(database, base):
    old = shared_backend(database, base)
    write(old, "pot-a", dependency("service:db"), "a1")
    shared = database.select_graph(base)
    # Releases up to 2.0.1 stored only ``uuid``.
    shared.query("MATCH (n:Entity) REMOVE n.record_id")
    shared.query("MATCH ()-[r]->() REMOVE r.record_id")
    with pytest.raises(Exception, match="no record_id"):
        write(old, "pot-a", dependency("service:db", summary="changed"), "a2")

    done = backfill_record_ids(database, base)

    assert (done.entities, done.claims, done.unidentified) == (2, 1, 0)
    unmatched = "MATCH (n:Entity) WHERE n.record_id <> n.uuid RETURN count(n)"
    assert shared.ro_query(unmatched).result_set == [[0]]
    backend = pots_backend(database, base)
    write(backend, "pot-a", dependency("service:db", summary="changed"), "a2")
    assert (
        backend.claim_query.entity_properties(pot_id="pot-a", entity_key="service:web")[
            "summary"
        ]
        == "changed"
    )
    assert backfill_record_ids(database, base) == type(done)()


def test_a_delete_sees_the_whole_history_whatever_the_limit_does(tmp_path, monkeypatch):
    # Its own server: the setting applies to every graph on it.
    with embedded_falkordb(tmp_path / "capped.db") as database:
        backend = pots_backend(database, "capped")
        for number in range(8):
            write(backend, "pot", dependency(f"service:{number}"), f"m{number}")
        config = database.connection.execute_command
        # service:web has eight claims and a read returns four rows. The limit
        # is raised again before anything could ask for it, as when an
        # operator changes it while the write runs.
        config("GRAPH.CONFIG", "SET", "RESULTSET_SIZE", 4)
        limit = falkordb_journal.result_limit

        def raised(graph):
            config("GRAPH.CONFIG", "SET", "RESULTSET_SIZE", 10_000)
            return limit(graph)

        monkeypatch.setattr(falkordb_journal, "result_limit", raised)

        delete = MutationBatch(
            edge_deletes=[EdgeDelete("DEPENDS_ON", "service:web", "service:7")]
        )
        assert write(backend, "pot", delete, "d1").ok
        config("GRAPH.CONFIG", "SET", "RESULTSET_SIZE", 10_000)
        assert "service:7" not in objects(backend, "pot")


def test_a_write_whose_read_was_cut_short_is_refused(tmp_path):
    with embedded_falkordb(tmp_path / "tiny.db") as database:
        backend = pots_backend(database, "tiny")
        write(backend, "pot", dependency("service:db"), "m1")
        # Fewer rows than a write's reads have branches.
        database.connection.execute_command("GRAPH.CONFIG", "SET", "RESULTSET_SIZE", 1)
        with pytest.raises(MutationPersistenceError, match="cut a write's read short"):
            write(backend, "pot", dependency("service:cache"), "m2")
        database.connection.execute_command(
            "GRAPH.CONFIG", "SET", "RESULTSET_SIZE", 10_000
        )
        assert objects(backend, "pot") == ["service:db"]


def test_a_pot_id_the_old_engine_accepted_still_opens(database, base):
    old = shared_backend(database, base)
    write(old, "team.alpha", dependency("service:db"), "a1")
    write(old, "team:beta", dependency("service:cache"), "b1")

    backend = pots_backend(database, base)
    assert backend.mutation.current_version("team.alpha") == 1
    assert objects(backend, "team.alpha") == ["service:db"]
    assert objects(backend, "team:beta") == ["service:cache"]
    assert backend.graph_provider.pot_ids() == ["team.alpha", "team:beta"]


def test_provisioning_copies_every_pot_when_pages_are_small(tmp_path):
    with embedded_falkordb(tmp_path / "small.db") as database:
        old = shared_backend(database, "small")
        pots = [f"pot-{number}" for number in range(5)]
        for pot in pots:
            write(old, pot, dependency("service:db"), f"m-{pot}")
        database.connection.execute_command("GRAPH.CONFIG", "SET", "RESULTSET_SIZE", 2)

        backend = pots_backend(database, "small")
        assert backend.provision().ok
        assert backend.graph_provider.pot_ids() == pots
        for pot in pots:
            graph = database.select_graph(pot_graph_name("small", pot))
            assert graph.ro_query("MATCH (e:Entity) RETURN count(e)").result_set == [
                [2]
            ]


def test_provisioning_lists_every_pot_when_the_limit_drops_midway(
    tmp_path, monkeypatch
):
    with embedded_falkordb(tmp_path / "dropping.db") as database:
        old = shared_backend(database, "dropping")
        pots = [f"pot-{number}" for number in range(5)]
        for pot in pots:
            write(old, pot, dependency("service:db"), f"m-{pot}")
        page_size = falkordb_adoption._page_size

        def then_lowered(graph, wanted):
            # The page is sized for the old limit, then the limit drops.
            size = page_size(graph, wanted)
            database.connection.execute_command(
                "GRAPH.CONFIG", "SET", "RESULTSET_SIZE", 2
            )
            return size

        monkeypatch.setattr(falkordb_adoption, "_page_size", then_lowered)

        backend = pots_backend(database, "dropping")
        assert backend.provision().ok
        assert backend.graph_provider.pot_ids() == pots
        for pot in pots:
            graph = database.select_graph(pot_graph_name("dropping", pot))
            assert graph.ro_query("MATCH (e:Entity) RETURN count(e)").result_set == [
                [2]
            ]


def test_copying_a_pot_keeps_every_stored_property(database, base):
    old = shared_backend(database, base)
    batch = dependency("service:db")
    batch.entity_upserts[0].properties["__potpie_adopted_from"] = "kept"
    write(old, "pot-a", batch, "a1")

    backend = pots_backend(database, base)
    props = backend.claim_query.entity_properties(
        pot_id="pot-a", entity_key="service:web"
    )
    assert props["__potpie_adopted_from"] == "kept"
    assert not any(key.startswith("__potpie_adopting_") for key in props)


def test_a_path_search_cut_short_by_the_server_says_so(tmp_path):
    with embedded_falkordb(tmp_path / "paths.db") as database:
        backend = pots_backend(database, "paths")
        for number in range(6):
            write(backend, "pot", dependency(f"service:{number}"), f"m{number}")
        alone = MutationBatch(
            entity_upserts=[EntityUpsert("service:alone", ("Entity", "Service"))]
        )
        write(backend, "pot", alone, "m-alone")
        database.connection.execute_command("GRAPH.CONFIG", "SET", "RESULTSET_SIZE", 4)

        # service:web has six claims and a read returns four, so "no path"
        # is not an answer the search can give.
        found = backend.inspection.path(
            pot_id="pot", from_key="service:web", to_key="service:alone"
        )
        assert found.edges == ()
        assert found.truncated is True

        # At a limit of 1 no hop is read whole.
        database.connection.execute_command("GRAPH.CONFIG", "SET", "RESULTSET_SIZE", 1)
        assert backend.inspection.path(
            pot_id="pot", from_key="service:web", to_key="service:alone"
        ).truncated

        # A limit that cannot be read leaves "no path" possibly incomplete.
        database.connection.execute_command("GRAPH.CONFIG", "SET", "RESULTSET_SIZE", -1)
        client, run = database.connection, database.connection.execute_command

        def no_config(*args, **kwargs):
            if args[:2] == ("GRAPH.CONFIG", "GET"):
                raise ResponseError("unknown command")
            return run(*args, **kwargs)

        client.execute_command = no_config
        try:
            assert backend.inspection.path(
                pot_id="pot", from_key="service:web", to_key="service:alone"
            ).truncated
            # A path found that way may not be the shortest.
            direct = backend.inspection.path(
                pot_id="pot", from_key="service:web", to_key="service:0"
            )
            assert direct.edges and direct.truncated
        finally:
            del client.execute_command


def test_a_path_longer_than_a_read_returns_is_whole(tmp_path):
    with embedded_falkordb(tmp_path / "long.db") as database:
        backend = pots_backend(database, "long")
        chain = [f"service:{number}" for number in range(4)]
        links = MutationBatch(
            entity_upserts=[EntityUpsert(key, ("Entity", "Service")) for key in chain],
            edge_upserts=[
                EdgeUpsert("DEPENDS_ON", start, end, {"claim_key": f"{start}-{end}"})
                for start, end in zip(chain, chain[1:])
            ],
        )
        write(backend, "pot", links, "m1")
        # Each hop returns one claim, but the path has three, and four entities.
        database.connection.execute_command("GRAPH.CONFIG", "SET", "RESULTSET_SIZE", 2)

        found = backend.inspection.path(
            pot_id="pot", from_key=chain[0], to_key=chain[-1]
        )
        assert [node.key for node in found.nodes] == chain
        assert [edge.to_key for edge in found.edges] == chain[1:]
        assert all(edge.properties["claim_key"] for edge in found.edges)
        assert not found.truncated


@pytest.mark.parametrize("limit", [5, None])
def test_a_ranked_read_keeps_a_text_match_stored_without_a_vector(
    database, base, limit
):
    embedded = pots_backend(database, base, embedder=Embedder())
    write(embedded, "pot", dependency("service:db"), "m1")
    # Written with no embedder, as claims were before they were embedded.
    write(pots_backend(database, base), "pot", dependency("service:cache"), "m2")

    found = embedded.claim_query.find_claims(
        ClaimQueryFilter(pot_id="pot", fact_query="web service:cache", limit=limit)
    )

    # The vector ranking finds only service:db, at similarity 0 (the lexical
    # read scores it above 0 for "web"), and the text match ranks above it.
    assert [row.object_key for row in found] == ["service:cache", "service:db"]
    assert found[1].properties["semantic_similarity"] == 0.0
    assert found[0].properties["semantic_similarity"] > 0


def test_a_write_does_not_need_the_result_limit(tmp_path, monkeypatch):
    with embedded_falkordb(tmp_path / "unreadable.db") as database:
        backend = pots_backend(database, "unreadable")
        client = database.connection
        run = client.execute_command

        def no_config(*args, **kwargs):
            if args[:2] == ("GRAPH.CONFIG", "GET"):
                raise ResponseError("unknown command")
            return run(*args, **kwargs)

        monkeypatch.setattr(client, "execute_command", no_config)
        # Each read shows by its own shape whether it came back whole.
        write(backend, "pot", dependency("service:db"), "m1")
        write(backend, "pot", dependency("service:cache"), "m2")
        assert objects(backend, "pot") == ["service:cache", "service:db"]
