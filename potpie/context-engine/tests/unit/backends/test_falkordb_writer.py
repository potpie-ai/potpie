"""Unit tests for the FalkorDB GraphWriterPort adapter.

No live FalkorDB: an injected fake graph captures queries and feeds canned
results, so we exercise the ``enabled`` gate, the ``reset_pot`` contract
(client-side batched delete, same result-dict shape as Neo4j), the unnamed
best-effort index DDL, the async-shim record mapping, and that the reused
``cypher.py`` mutation path issues the expected MERGE.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from potpie_context_engine.adapters.outbound.graph.falkordb_writer import (
    _OPEN_SERVERS,
    FalkorDBGraphWriter,
    _aof_dir,
    _aof_is_ready,
    _died_without_saving,
    _ensure_lite_durability,
    _lite_server_config,
    _records_from_result,
    _refuse_untrustworthy_state,
    _remember_open_server,
    build_falkordb_graph,
    shutdown_embedded_servers,
)
from potpie_context_engine.adapters.outbound.graph.falkordb_pots import (
    POT_RANGE_INDEXES,
)
from potpie_context_engine.core.errors import GraphSubstrateUnavailable
from potpie_context_engine.core.claim_lifecycle import ClaimLifecycleConflict
from potpie_context_engine.core.api import (
    DEFAULT_GRAPH_DEFINITION,
    EdgeTypeSpec,
    EntityTypeSpec,
    IdentityClass,
)
from potpie_context_engine.core.definition import GraphExtension
from potpie_context_engine.core.graph_mutations import (
    EdgeUpsert,
    EntityUpsert,
    InvalidationOp,
    ProvenanceRef,
)

pytestmark = pytest.mark.unit


class _FakeResult:
    def __init__(self, header=None, result_set=None):
        self.header = header or []
        self.result_set = result_set or []


class _FakeGraph:
    """Captures queries; answers count() and absorbs DETACH DELETE."""

    def __init__(
        self, count: int = 0, *, raise_on_index: bool = False, claims: int = 0
    ):
        self.queries: list[tuple[str, dict]] = []
        self.reads: list[str] = []
        self.claims = claims
        self._count = count
        self._deleted = False
        self._raise_on_index = raise_on_index

    def query(self, cypher: str, params=None):
        self.queries.append((cypher, params or {}))
        if "CREATE INDEX" in cypher and self._raise_on_index:
            raise RuntimeError("already indexed")
        if "DETACH DELETE" in cypher:
            self._deleted = True
            return _FakeResult()
        if "UNION ALL" in cypher and "AS identity" in cypher:
            # No existing identities in these new-claim shim fixtures.
            return _FakeResult()
        if "count(n) AS cnt" in cypher:
            val = 0 if self._deleted else self._count
            return _FakeResult(header=[[1, "cnt"]], result_set=[[val]])
        if "CREATE (a)-[r:RELATES_TO]" in cypher:
            # These writer-shim tests supply existing endpoints; candidate
            # reads are empty and one new physical relationship is created.
            return _FakeResult(header=[[1, "cnt"]], result_set=[[1]])
        return _FakeResult()

    def ro_query(self, cypher: str, params=None):
        self.reads.append(cypher)
        if "RETURN count(r)" in cypher:
            return _FakeResult(result_set=[[self.claims]])
        # Journal-state probes: this fake pot never has journal capture on.
        return _FakeResult()


class _FakeSettings:
    def __init__(
        self, *, enabled=True, url="redis://localhost:6379", name="g", mode="server"
    ):
        self._enabled = enabled
        self._url = url
        self._name = name
        self._mode = mode

    def is_enabled(self) -> bool:
        return self._enabled

    def falkordb_url(self):
        return self._url

    def falkordb_graph_name(self) -> str:
        return self._name

    def falkordb_mode(self) -> str:
        return self._mode

    def falkordb_lite_path(self) -> str:
        return ".potpie/test/falkordb.db"


class _FakeEmbedder:
    name = "fake-embedder"
    dimensions = 3

    def embed(self, text: str) -> tuple[float, ...]:
        return (0.1, 0.2, 0.3)

    def embed_many(self, texts):
        return [self.embed(t) for t in texts]


def test_records_from_result_maps_columns() -> None:
    res = _FakeResult(
        header=[[1, "key"], [1, "labels"]], result_set=[["s", ["Entity", "Service"]]]
    )
    recs = _records_from_result(res)
    assert recs == [{"key": "s", "labels": ["Entity", "Service"]}]


def test_records_from_result_empty() -> None:
    assert _records_from_result(_FakeResult()) == []


def test_enabled_false_when_context_graph_disabled() -> None:
    w = FalkorDBGraphWriter(_FakeSettings(enabled=False), graph=_FakeGraph())
    assert w.enabled is False


def test_enabled_false_when_unconfigured() -> None:
    # Server mode with no url and no injected graph → not configured.
    w = FalkorDBGraphWriter(_FakeSettings(url=None, mode="server"))
    assert w.enabled is False


def test_enabled_true_when_lite_mode() -> None:
    # Lite is the default local path: needs no url/graph to be enabled.
    w = FalkorDBGraphWriter(_FakeSettings(url=None, mode="lite"))
    assert w.enabled is True


def test_enabled_true_when_url_set() -> None:
    w = FalkorDBGraphWriter(_FakeSettings(url="redis://localhost:6379"))
    assert w.enabled is True


def test_enabled_true_when_graph_injected() -> None:
    w = FalkorDBGraphWriter(_FakeSettings(url=None), graph=_FakeGraph())
    assert w.enabled is True


async def test_reset_pot_disabled_returns_error() -> None:
    w = FalkorDBGraphWriter(_FakeSettings(enabled=False), graph=_FakeGraph())
    out = await w.reset_pot("pot-1")
    assert out == {"ok": False, "error": "context_graph_disabled"}


async def test_reset_pot_rejects_invalid_pot_id() -> None:
    w = FalkorDBGraphWriter(_FakeSettings(), graph=_FakeGraph(count=3))
    out = await w.reset_pot("bad pot id")
    assert out["ok"] is False
    assert out["error"].startswith("invalid_pot_id")


async def test_reset_pot_delegates_to_the_atomic_reset(monkeypatch) -> None:
    # The reset runs as one watched graph transaction (falkordb_atomic); the
    # embedded round-trip integration test exercises it against a real graph.
    from potpie_context_engine.adapters.outbound.graph import falkordb_atomic

    graph = _FakeGraph(count=3)
    calls: list[tuple[object, str]] = []

    def fake_reset(g, pot_id):
        calls.append((g, pot_id))
        return {
            "ok": True,
            "group_id_nodes_before": 3,
            "group_id_nodes_remaining": 0,
            "version": 1,
        }

    monkeypatch.setattr(falkordb_atomic, "reset_pot", fake_reset)
    w = FalkorDBGraphWriter(_FakeSettings(), graph=graph)
    out = await w.reset_pot("pot-1")
    assert out["ok"] is True
    assert out["group_id_nodes_before"] == 3
    assert out["group_id_nodes_remaining"] == 0
    assert calls == [(graph, "pot-1")]


async def test_ensure_indexes_best_effort_swallows_errors() -> None:
    graph = _FakeGraph(raise_on_index=True)
    w = FalkorDBGraphWriter(_FakeSettings(), graph=graph)
    # Even though every CREATE INDEX raises, ensure_indexes must not propagate.
    assert await w.ensure_indexes() is True
    # A refused statement for a label is retried one attribute at a time.
    singles = [q for q, _ in graph.queries if "CREATE INDEX" in q and ", " not in q]
    assert len(singles) == len(POT_RANGE_INDEXES)


async def test_ensure_indexes_uses_unnamed_form() -> None:
    graph = _FakeGraph()
    w = FalkorDBGraphWriter(_FakeSettings(), graph=graph)
    await w.ensure_indexes()
    index_qs = [q for q, _ in graph.queries if "CREATE INDEX" in q]
    # FalkorDB rejects named indexes + IF NOT EXISTS; assert neither is used.
    for q in index_qs:
        assert "IF NOT EXISTS" not in q
        assert q.startswith("CREATE INDEX FOR")


async def test_ensure_indexes_creates_falkordb_vector_index_with_embedder_dim() -> None:
    small = _FakeGraph(claims=19_999)
    w = FalkorDBGraphWriter(_FakeSettings(), graph=small, embedder=_FakeEmbedder())
    await w.ensure_indexes()
    assert not [q for q, _ in small.queries if "CREATE VECTOR INDEX" in q]

    graph = _FakeGraph(claims=20_000)
    w = FalkorDBGraphWriter(_FakeSettings(), graph=graph, embedder=_FakeEmbedder())
    await w.ensure_indexes()
    vector_qs = [q for q, _ in graph.queries if "CREATE VECTOR INDEX" in q]
    assert len(vector_qs) == 1
    assert "RELATES_TO" in vector_qs[0]
    assert "fact_embedding" in vector_qs[0]
    assert "dimension:3" in vector_qs[0]
    assert "similarityFunction:'cosine'" in vector_qs[0]


async def test_upsert_entities_issues_merge_via_shim() -> None:
    graph = _FakeGraph()
    w = FalkorDBGraphWriter(_FakeSettings(), graph=graph)
    prov = ProvenanceRef(pot_id="p1", source_event_id="e1")
    n = await w.upsert_entities(
        "p1",
        [EntityUpsert(entity_key="service:web", labels=("Entity",), properties={})],
        prov,
    )
    assert n == 1
    assert any("MERGE (e:Entity" in q for q, _ in graph.queries)


async def test_upsert_entities_removes_stale_labels_in_one_query() -> None:
    graph = _FakeGraph()
    writer = FalkorDBGraphWriter(_FakeSettings(), graph=graph)

    await writer.upsert_entities(
        "p1",
        [
            EntityUpsert(
                entity_key="environment:production",
                labels=("Entity", "Environment"),
                properties={},
            )
        ],
        ProvenanceRef(pot_id="p1", source_event_id="e1"),
    )

    removals = [query for query, _ in graph.queries if " REMOVE e:" in query]
    assert len(removals) == 1
    assert "Environment" not in removals[0]
    assert removals[0].count(":") > 1


async def test_upsert_entities_empty_is_noop() -> None:
    graph = _FakeGraph()
    w = FalkorDBGraphWriter(_FakeSettings(), graph=graph)
    n = await w.upsert_entities(
        "p1", [], ProvenanceRef(pot_id="p1", source_event_id="e1")
    )
    assert n == 0
    assert graph.queries == []


async def test_writer_uses_bound_extension_labels_and_predicates() -> None:
    definition = DEFAULT_GRAPH_DEFINITION.extend(
        GraphExtension(
            name="widgets",
            version="1",
            entity_types={
                "Widget": EntityTypeSpec(
                    label="Widget",
                    category="topology",
                    description="Widget.",
                    identity_class=IdentityClass.SLUG_ALIAS,
                    key_prefix="widget",
                    identity_policy="widget:<slug>",
                )
            },
            edge_types={
                "CONNECTS_WIDGET": EdgeTypeSpec(
                    edge_type="CONNECTS_WIDGET",
                    description="Connects widgets.",
                    allowed_pairs=(("Widget", "Widget"),),
                )
            },
        )
    )
    graph = _FakeGraph()
    writer = FalkorDBGraphWriter(
        _FakeSettings(),
        graph=graph,
        definition=definition,
    )
    provenance = ProvenanceRef(pot_id="p1", source_event_id="e1")

    await writer.upsert_entities(
        "p1",
        [
            EntityUpsert("widget:a", ("Widget",), {}),
            EntityUpsert("widget:b", ("Widget",), {}),
        ],
        provenance,
    )
    written = await writer.upsert_edges(
        "p1",
        [EdgeUpsert("CONNECTS_WIDGET", "widget:a", "widget:b")],
        provenance,
    )

    assert written == 1
    assert any("SET e:Widget" in query for query, _ in graph.queries)
    assert any(
        params.get("predicate") == "CONNECTS_WIDGET" for _, params in graph.queries
    )


async def test_writer_removes_builtin_label_conflicting_with_extension_key() -> None:
    definition = DEFAULT_GRAPH_DEFINITION.extend(
        GraphExtension(
            name="widgets",
            version="1",
            entity_types={
                "Widget": EntityTypeSpec(
                    label="Widget",
                    category="topology",
                    description="Widget.",
                    identity_class=IdentityClass.SLUG_ALIAS,
                    key_prefix="widget",
                    identity_policy="widget:<slug>",
                )
            },
        )
    )
    graph = _FakeGraph()
    writer = FalkorDBGraphWriter(
        _FakeSettings(),
        graph=graph,
        definition=definition,
    )

    await writer.upsert_entities(
        "p1",
        [
            EntityUpsert(
                "widget:a",
                ("Entity", "Service", "Widget"),
                {},
            )
        ],
        ProvenanceRef(pot_id="p1", source_event_id="e1"),
    )

    removals = [query for query, _ in graph.queries if " REMOVE e:" in query]
    assert len(removals) == 1
    assert ":Service" in removals[0]
    assert ":Widget" not in removals[0]
    assert any("SET e:Widget" in query for query, _ in graph.queries)


async def test_writer_never_embeds_unsafe_registered_labels_in_cypher() -> None:
    unsafe = EntityTypeSpec(
        label="Bad-Label",
        category="topology",
        description="Deliberately malformed test label.",
        identity_class=IdentityClass.SLUG_ALIAS,
        key_prefix="bad",
        identity_policy="bad:<slug>",
    )
    definition = SimpleNamespace(entity_types={"Bad-Label": unsafe})
    graph = _FakeGraph()
    writer = FalkorDBGraphWriter(
        _FakeSettings(),
        graph=graph,
        definition=definition,
    )

    await writer.upsert_entities(
        "p1",
        [EntityUpsert("bad:a", ("Bad-Label",), {})],
        ProvenanceRef(pot_id="p1", source_event_id="e1"),
    )

    assert graph.queries
    assert all("Bad-Label" not in query for query, _ in graph.queries)


async def test_writer_uses_bound_extension_predicate_and_requires_resolved_invalidation() -> (
    None
):
    definition = DEFAULT_GRAPH_DEFINITION.extend(
        GraphExtension(
            name="widgets",
            version="1",
            entity_types={
                "Widget": EntityTypeSpec(
                    label="Widget",
                    category="topology",
                    description="Widget.",
                    identity_class=IdentityClass.SLUG_ALIAS,
                    key_prefix="widget",
                    identity_policy="widget:<slug>",
                )
            },
            edge_types={
                "CONNECTS_WIDGET": EdgeTypeSpec(
                    edge_type="CONNECTS_WIDGET",
                    description="Connects widgets.",
                    allowed_pairs=(("Widget", "Widget"),),
                )
            },
        )
    )
    graph = _FakeGraph()
    writer = FalkorDBGraphWriter(
        _FakeSettings(),
        graph=graph,
        definition=definition,
    )

    operation = InvalidationOp(
        None, ("CONNECTS_WIDGET", "widget:a", "widget:b"), "superseded"
    )
    provenance = ProvenanceRef(pot_id="p1", source_event_id="e1")
    with pytest.raises(
        ClaimLifecycleConflict, match="resolved inside the atomic mutation boundary"
    ):
        await writer.invalidate("p1", [operation], provenance)
    operation.closures = ()
    assert await writer.invalidate("p1", [operation], provenance) == 0
    assert not graph.queries


async def test_upsert_edges_writes_falkordb_vecf32_embedding() -> None:
    graph = _FakeGraph()
    w = FalkorDBGraphWriter(_FakeSettings(), graph=graph, embedder=_FakeEmbedder())
    prov = ProvenanceRef(pot_id="p1", source_event_id="e1")
    n = await w.upsert_edges(
        "p1",
        [
            EdgeUpsert(
                edge_type="DEPENDS_ON",
                from_entity_key="service:web",
                to_entity_key="service:auth",
                properties={"fact": "web depends on auth"},
            )
        ],
        prov,
    )

    assert n == 1
    vector_writes = [item for item in graph.queries if "vecf32($embedding)" in item[0]]
    assert len(vector_writes) == 1
    _, params = vector_writes[0]
    assert params["embedding"] == [0.1, 0.2, 0.3]
    assert params["props"]["embedding_model"] == "fake-embedder"
    assert params["props"]["embedding_dim"] == 3


def test_build_falkordb_graph_server_mode_requires_url() -> None:
    # Server mode with no URL must fail loudly, not silently fall back to Lite.
    with pytest.raises(RuntimeError, match="server mode requires a URL"):
        build_falkordb_graph(_FakeSettings(url=None, mode="server"))


def test_enabled_false_server_mode_no_url_even_with_provider() -> None:
    # The container always injects a shared graph_provider; the enabled gate must
    # still report False for an unsatisfiable config (server mode, no URL), so it
    # never disagrees with what build_falkordb_graph can actually honor.
    w = FalkorDBGraphWriter(
        _FakeSettings(url=None, mode="server"),
        graph_provider=lambda _pot: _FakeGraph(),
    )
    assert w.enabled is False


# --- Lite AOF durability ----------------------------------------------------
# The embedded profile persists only on a clean shutdown unless AOF is on, so
# these pin the two decisions that make enabling it non-destructive. Both were
# found the hard way: each of the wrong answers silently discards a populated
# pot on the next startup.


def _lite_db(tmp_path) -> str:
    return str(tmp_path / "context_graph" / "falkordb.db")


def test_lite_server_config_withholds_aof_until_the_manifest_exists(tmp_path) -> None:
    # Startup ``appendonly yes`` makes the AOF authoritative and Redis reads a
    # missing AOF as an empty dataset — so requesting it on a db that only has
    # an RDB wipes every claim. Nothing is requested until an AOF is complete.
    path = _lite_db(tmp_path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    assert _lite_server_config(path) == {}

    open(path, "wb").write(b"fake-rdb")
    assert _lite_server_config(path) == {}, "an RDB alone must not request AOF"


def test_lite_server_config_requests_aof_once_the_manifest_exists(tmp_path) -> None:
    path = _lite_db(tmp_path)
    aof = _aof_dir(path)
    os.makedirs(aof, exist_ok=True)
    open(os.path.join(aof, "appendonly.aof.manifest"), "w").write("file x seq 1\n")
    assert _lite_server_config(path) == {
        "appendonly": "yes",
        "appendfsync": "always",
    }


def test_interrupted_migration_falls_back_to_the_rdb(tmp_path) -> None:
    # ``CONFIG SET appendonly yes`` makes the directory and a temp incr file
    # immediately, then rewrites in the background. A process killed in that
    # window leaves the directory with no manifest. Keying readiness on the
    # directory would load that empty AOF over a good RDB and lose the pot;
    # keying on the manifest retries the migration instead.
    path = _lite_db(tmp_path)
    aof = _aof_dir(path)
    os.makedirs(aof, exist_ok=True)
    open(os.path.join(aof, "temp-appendonly.aof.incr"), "w").write("")

    assert os.path.isdir(aof)
    assert _aof_is_ready(path) is False
    assert _lite_server_config(path) == {}


def test_ensure_lite_durability_is_a_no_op_once_the_aof_is_complete(tmp_path) -> None:
    path = _lite_db(tmp_path)
    aof = _aof_dir(path)
    os.makedirs(aof, exist_ok=True)
    open(os.path.join(aof, "appendonly.aof.manifest"), "w").write("file x seq 1\n")

    calls: list[tuple[str, str]] = []
    db = SimpleNamespace(
        connection=SimpleNamespace(
            config_set=lambda k, v: calls.append((k, v)),
            info=lambda _section: {"aof_rewrite_in_progress": 0},
        )
    )
    _ensure_lite_durability(db, path)
    assert calls == [], "a migrated store must not be reconfigured on every open"


def test_ensure_lite_durability_enables_aof_and_waits_for_the_rewrite(
    tmp_path,
) -> None:
    # The rewrite is asynchronous. Returning before the manifest lands lets the
    # caller write claims and exit with the AOF still a temp file — reaching
    # neither a finished AOF nor (on a crash) the RDB.
    path = _lite_db(tmp_path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    calls: list[tuple[str, str]] = []
    polls = {"n": 0}

    def _info(_section: str) -> dict[str, int]:
        polls["n"] += 1
        if polls["n"] >= 3:  # rewrite finishes on the third poll
            aof = _aof_dir(path)
            os.makedirs(aof, exist_ok=True)
            open(os.path.join(aof, "appendonly.aof.manifest"), "w").write("x")
            return {"aof_rewrite_in_progress": 0}
        return {"aof_rewrite_in_progress": 1}

    db = SimpleNamespace(
        connection=SimpleNamespace(
            config_set=lambda k, v: calls.append((k, v)), info=_info
        )
    )
    _ensure_lite_durability(db, path)

    assert ("appendfsync", "always") in calls
    assert ("appendonly", "yes") in calls
    assert _aof_is_ready(path), "must not return before the manifest exists"


def test_ensure_lite_durability_waits_for_a_rewrite_however_long_it_runs(
    tmp_path, monkeypatch
) -> None:
    # A big graph rewrites for longer than any fixed bound. Returning early
    # lets the caller acknowledge writes that a crash then loses.
    from potpie_context_engine.adapters.outbound.graph import falkordb_writer

    clock = {"now": 0.0}

    def _tick() -> float:
        clock["now"] += 10.0  # every poll looks ten seconds later
        return clock["now"]

    monkeypatch.setattr(
        falkordb_writer, "time", SimpleNamespace(monotonic=_tick, sleep=lambda _s: None)
    )
    path = _lite_db(tmp_path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    polls = {"n": 0}

    def _info(_section: str) -> dict[str, object]:
        polls["n"] += 1
        if polls["n"] < 30:  # about five minutes of rewriting, still writing
            with open(
                os.path.join(os.path.dirname(path), "temp-rewriteaof-1.aof"), "a"
            ) as f:
                f.write("x")
            return {"aof_rewrite_in_progress": 1, "aof_last_bgrewrite_status": "ok"}
        aof = _aof_dir(path)
        os.makedirs(aof, exist_ok=True)
        open(os.path.join(aof, "appendonly.aof.manifest"), "w").write("x")
        return {"aof_rewrite_in_progress": 0, "aof_last_bgrewrite_status": "ok"}

    db = SimpleNamespace(
        connection=SimpleNamespace(config_set=lambda _k, _v: None, info=_info)
    )
    _ensure_lite_durability(db, path)

    assert _aof_is_ready(path), "returned before a still-running rewrite finished"


def test_ensure_lite_durability_stops_waiting_when_the_rewrite_fails(
    tmp_path, monkeypatch
) -> None:
    # Redis retries a failed rewrite with a growing backoff, so the rewrite
    # still looks scheduled; the failure status must end the wait.
    from potpie_context_engine.adapters.outbound.graph import falkordb_writer

    clock = {"now": 0.0}

    def _tick() -> float:
        clock["now"] += 10.0
        return clock["now"]

    monkeypatch.setattr(
        falkordb_writer, "time", SimpleNamespace(monotonic=_tick, sleep=lambda _s: None)
    )
    path = _lite_db(tmp_path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    db = SimpleNamespace(
        connection=SimpleNamespace(
            config_set=lambda _k, _v: None,
            # What Redis reports between a failed rewrite and its retry.
            info=lambda _section: {
                "aof_rewrite_in_progress": 0,
                "aof_rewrite_scheduled": 1,
                "aof_last_bgrewrite_status": "err",
            },
        )
    )
    _ensure_lite_durability(db, path)
    assert _aof_is_ready(path) is False


def test_ensure_lite_durability_waits_for_a_retry_already_running(
    tmp_path, monkeypatch
) -> None:
    # A second open can attach while Redis retries an earlier failure. The
    # status still says "err" then, but the retry may yet finish the AOF.
    from potpie_context_engine.adapters.outbound.graph import falkordb_writer

    monkeypatch.setattr(
        falkordb_writer,
        "time",
        SimpleNamespace(monotonic=lambda: 0.0, sleep=lambda _s: None),
    )
    path = _lite_db(tmp_path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    polls = {"n": 0}

    def _info(_section: str) -> dict[str, object]:
        polls["n"] += 1
        if polls["n"] < 5:
            return {"aof_rewrite_in_progress": 1, "aof_last_bgrewrite_status": "err"}
        aof = _aof_dir(path)
        os.makedirs(aof, exist_ok=True)
        open(os.path.join(aof, "appendonly.aof.manifest"), "w").write("x")
        return {"aof_rewrite_in_progress": 0, "aof_last_bgrewrite_status": "ok"}

    db = SimpleNamespace(
        connection=SimpleNamespace(config_set=lambda _k, _v: None, info=_info)
    )
    _ensure_lite_durability(db, path)
    assert _aof_is_ready(path), "stopped waiting while a retry was running"


def _durability_clock(monkeypatch, step: float):
    from potpie_context_engine.adapters.outbound.graph import falkordb_writer

    clock = {"now": 0.0}

    def _tick() -> float:
        clock["now"] += step
        return clock["now"]

    monkeypatch.setattr(
        falkordb_writer, "time", SimpleNamespace(monotonic=_tick, sleep=lambda _s: None)
    )


def test_ensure_lite_durability_stops_waiting_when_the_rewrite_stops_unfinished(
    tmp_path, monkeypatch
) -> None:
    # Nothing running and no manifest: the migration stopped, so waiting on
    # would hang the open for nothing.
    _durability_clock(monkeypatch, 0.5)
    path = _lite_db(tmp_path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    db = SimpleNamespace(
        connection=SimpleNamespace(
            config_set=lambda _k, _v: None,
            info=lambda _section: {"aof_rewrite_in_progress": 0},
        )
    )
    _ensure_lite_durability(db, path)
    assert _aof_is_ready(path) is False


def test_ensure_lite_durability_stops_waiting_on_a_rewrite_that_writes_nothing(
    tmp_path, monkeypatch
) -> None:
    # A rewrite stuck on its disk reports itself running forever. Without a
    # bound the first open, and every request queued behind it, hangs.
    _durability_clock(monkeypatch, 10.0)
    path = _lite_db(tmp_path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    polls = {"n": 0}

    def _info(_section: str) -> dict[str, object]:
        polls["n"] += 1
        # Writes still arrive and grow the incremental AOF; that is not the
        # rewrite making progress.
        incr = os.path.join(_aof_dir(path), "temp-appendonly.aof.incr")
        os.makedirs(os.path.dirname(incr), exist_ok=True)
        with open(incr, "a") as f:
            f.write("x")
        if polls["n"] >= 100:  # end the loop either way; asserted below
            return {"aof_rewrite_in_progress": 0, "aof_last_bgrewrite_status": "err"}
        return {"aof_rewrite_in_progress": 1, "aof_last_bgrewrite_status": "ok"}

    db = SimpleNamespace(
        connection=SimpleNamespace(config_set=lambda _k, _v: None, info=_info)
    )
    _ensure_lite_durability(db, path)
    assert polls["n"] < 100, "kept waiting on a rewrite that wrote nothing"


def test_ensure_lite_durability_warns_but_never_blocks_startup(tmp_path) -> None:
    # A store that will not take the setting is exactly as usable as before, so
    # this degrades rather than bricking the CLI.
    path = _lite_db(tmp_path)
    os.makedirs(os.path.dirname(path), exist_ok=True)

    def _boom(*_args, **_kwargs):
        raise RuntimeError("CONFIG SET is disabled")

    db = SimpleNamespace(
        connection=SimpleNamespace(config_set=_boom, info=_boom),
    )
    _ensure_lite_durability(db, path)  # must not raise
    assert _aof_is_ready(path) is False


# --- Stale substrate ---------------------------------------------------------
# AOF shrinks the window in which writes are lost; it does not stop a *read*
# from serving whatever survived as if it were the whole graph. These pin the
# detector and the refusal, which is the half that turns a crash into confident
# wrong answers.


def _write_settings(path: str, *, pid: int | None) -> None:
    """Reproduce redislite's handshake file, with a pid that may be dead."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pidfile = path + ".pid"
    if pid is not None:
        with open(pidfile, "w") as handle:
            handle.write(str(pid))
    with open(path + ".settings", "w") as handle:
        json.dump({"pidfile": pidfile, "unixsocket": path + ".sock"}, handle)


def _dead_pid() -> int:
    """A pid guaranteed not to be running: run a child to completion, reuse its id.

    A real pid rather than a made-up one, so the liveness check under test is
    the actual ``os.kill(pid, 0)`` probe and not a stub of it.
    """
    proc = subprocess.Popen([sys.executable, "-c", ""])
    proc.wait()
    return proc.pid


def test_clean_shutdown_leaves_nothing_to_detect(tmp_path) -> None:
    # redislite removes the settings file when its owning process exits
    # cleanly, so its absence is the normal, healthy state.
    path = _lite_db(tmp_path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    assert _died_without_saving(path) is False
    _refuse_untrustworthy_state(path)  # must not raise


def test_a_live_server_is_not_an_unclean_shutdown(tmp_path) -> None:
    # Attaching to a running server is the whole point of the settings file.
    path = _lite_db(tmp_path)
    _write_settings(path, pid=os.getpid())
    assert _died_without_saving(path) is False
    _refuse_untrustworthy_state(path)  # must not raise


def test_settings_left_behind_by_a_dead_server_is_an_unclean_shutdown(
    tmp_path,
) -> None:
    path = _lite_db(tmp_path)
    _write_settings(path, pid=_dead_pid())
    assert _died_without_saving(path) is True


def test_a_settings_file_with_no_pidfile_counts_as_unclean(tmp_path) -> None:
    # Conservative on purpose: the alternative is guessing in the direction
    # that loses data quietly.
    path = _lite_db(tmp_path)
    _write_settings(path, pid=None)
    assert _died_without_saving(path) is True


def test_unclean_shutdown_without_an_aof_refuses_to_serve(
    tmp_path, monkeypatch
) -> None:
    # The data on disk may predate writes that were reported as committed.
    # Answering from it would be a confident wrong answer, which is worse for a
    # memory product than an error.
    from potpie_context_engine.adapters.outbound.graph import falkordb_writer

    monkeypatch.setattr(falkordb_writer, "_CLEAN_EXIT_WAIT_S", 0.2)
    path = _lite_db(tmp_path)
    _write_settings(path, pid=_dead_pid())

    with pytest.raises(GraphSubstrateUnavailable) as exc:
        _refuse_untrustworthy_state(path)

    # The refusal is only useful if it names the way out.
    assert ".settings" in (exc.value.recommended_next_action or "")


def test_a_clean_exit_still_removing_its_settings_file_serves_normally(
    tmp_path, monkeypatch
) -> None:
    # A clean exit stops the server and removes the settings file only after
    # it: an older daemon does this at interpreter exit, after releasing the
    # daemon lock, so the next start can look in between and must wait.
    from potpie_context_engine.adapters.outbound.graph import falkordb_writer

    path = _lite_db(tmp_path)
    _write_settings(path, pid=_dead_pid())
    waits: list[bool] = []

    def _exit_finishes(_seconds: float) -> None:
        # Only once the check has seen the stale file and waits on it.
        waits.append(_died_without_saving(path))
        os.remove(path + ".settings")

    monkeypatch.setattr(
        falkordb_writer,
        "time",
        SimpleNamespace(monotonic=time.monotonic, sleep=_exit_finishes),
    )

    _refuse_untrustworthy_state(path)  # must not raise

    assert waits == [True]


def test_unclean_shutdown_with_a_complete_aof_serves_normally(tmp_path) -> None:
    # The AOF replays every committed write, so there is nothing to warn about
    # — this is the case the durability fix turned from data loss into a
    # non-event, and it must not now become a refusal.
    path = _lite_db(tmp_path)
    _write_settings(path, pid=_dead_pid())
    aof = _aof_dir(path)
    os.makedirs(aof, exist_ok=True)
    open(os.path.join(aof, "appendonly.aof.manifest"), "w").write("file x seq 1\n")

    _refuse_untrustworthy_state(path)  # must not raise


# --- Leaked embedded servers -------------------------------------------------


def _client(events: list, *, other_clients: int = 0, shutdown=None):
    """A redislite-shaped client whose server has ``other_clients`` besides us."""
    return SimpleNamespace(
        connection=SimpleNamespace(
            set_retry=lambda retry: events.append(("retries", retry.get_retries())),
            connection_pool=SimpleNamespace(
                disconnect=lambda: events.append(("disconnect",))
            ),
            client_list=lambda: [{"id": str(i)} for i in range(other_clients + 1)],
            shutdown=shutdown or (lambda **kwargs: events.append(("shutdown", kwargs))),
        )
    )


def test_a_server_another_process_uses_is_left_running(tmp_path) -> None:
    """Never stop a server out from under another process.

    ``potpie setup`` starts the server, launches the daemon, and exits while the
    daemon is attached. Stopping the server then left the daemon answering
    every request with a connection error until it was restarted.
    """
    _OPEN_SERVERS.clear()
    events: list = []
    _remember_open_server(_client(events, other_clients=1), str(tmp_path / "shared.db"))

    assert shutdown_embedded_servers() == 0
    assert ("shutdown", {"save": True, "now": True, "force": True}) not in events
    assert _OPEN_SERVERS == {}


def test_the_last_user_stops_the_server_and_forgets_it(tmp_path) -> None:
    """``daemon stop`` must actually stop the server, even one it attached to.

    redislite's own atexit hook declines to shut down a server with more than
    one connection open, and any process that has issued concurrent queries —
    every daemon — has a pool by then. So the server outlives the daemon,
    reparented to init, holding the db file until reboot.
    """
    _OPEN_SERVERS.clear()
    events: list = []
    path = str(tmp_path / "graph.db")
    _remember_open_server(_client(events), path)
    _remember_open_server(_client(events), path)

    assert shutdown_embedded_servers() == 1
    # Every pool of ours closes before anyone is counted, with retries off:
    # the server answers SHUTDOWN by dropping the connection, and redis-py
    # would back off for seconds before accepting that.
    assert events == [
        ("retries", 0),
        ("disconnect",),
        ("retries", 0),
        ("disconnect",),
        ("shutdown", {"save": True, "now": True, "force": True}),
    ]
    # Idempotent: a second stop has nothing left to do.
    assert shutdown_embedded_servers() == 0


def test_shutdown_survives_a_server_that_is_already_gone(tmp_path) -> None:
    _OPEN_SERVERS.clear()

    def _boom(**_kwargs):
        raise ConnectionError("server already gone")

    _remember_open_server(_client([], shutdown=_boom), str(tmp_path / "gone.db"))

    assert shutdown_embedded_servers() == 0  # counted only what actually stopped
    assert _OPEN_SERVERS == {}


class _FakeDatabase:
    """Hands out one fake graph per name; no shared graph exists."""

    def __init__(self) -> None:
        self.graphs: dict[str, _FakeGraph] = {}

    def select_graph(self, name: str) -> _FakeGraph:
        graph = self.graphs.setdefault(name, _FakeGraph(raise_on_index=True))
        graph.client = SimpleNamespace(connection=SimpleNamespace(exists=lambda _: 0))
        return graph


def test_graph_provider_opens_one_indexed_graph_per_pot(monkeypatch) -> None:
    from potpie_context_engine.adapters.outbound.graph import falkordb_writer
    from potpie_context_engine.adapters.outbound.graph.falkordb_pots import (
        FalkorDBGraphProvider,
    )

    database = _FakeDatabase()
    monkeypatch.setattr(falkordb_writer, "build_falkordb_database", lambda _s: database)
    provider = FalkorDBGraphProvider(_FakeSettings(), ensure_indexes=True)

    first = provider.for_write("pot-a")
    assert provider.for_write("pot-a") is first
    assert provider("pot-a") is first
    assert provider.for_write("pot-b") is not first
    assert set(database.graphs) == {"g", "g:pot-a", "g:pot-b"}
    index_qs = [q for q, _ in first.queries if "CREATE" in q and "INDEX" in q]
    # Once per process, receipts included, and no vector index without embeddings.
    assert index_qs and len(index_qs) == len(set(index_qs))
    assert any("PotpieMutationReceipt" in q for q in index_qs)
    assert not any("group_id" in q or "pot_id" in q for q in index_qs)
    assert not any("VECTOR" in q for q in index_qs)

    # A pot short of 20,000 claims has no vector index, and its size is not
    # asked again by the very next write.
    first.claims = 19_999
    provider.for_write("pot-a", vector_dimensions=8)
    provider.for_write("pot-a", vector_dimensions=8)
    assert not [q for q, _ in first.queries if "VECTOR" in q]
    assert len([q for q in first.reads if "count(r)" in q]) == 1

    large = provider("pot-c")
    large.claims = 20_000
    provider.for_write("pot-c", vector_dimensions=8)
    provider.for_write("pot-c", vector_dimensions=8)
    vector_qs = [q for q, _ in large.queries if "VECTOR" in q]
    assert len(vector_qs) == 1 and "dimension:8" in vector_qs[0]


def test_graph_provider_rejects_a_pot_id_that_cannot_name_a_graph(monkeypatch) -> None:
    from potpie_context_engine.adapters.outbound.graph import falkordb_writer
    from potpie_context_engine.adapters.outbound.graph.falkordb_pots import (
        FalkorDBGraphProvider,
    )

    monkeypatch.setattr(
        falkordb_writer, "build_falkordb_database", lambda _s: _FakeDatabase()
    )
    with pytest.raises(ValueError, match="invalid pot_id"):
        FalkorDBGraphProvider(_FakeSettings())("")


class _LiteDatabase(_FakeDatabase):
    """A lite connection whose embedded server can be killed."""

    def __init__(self) -> None:
        super().__init__()
        self.alive = True

    def select_graph(self, name: str) -> _FakeGraph:
        graph = super().select_graph(name)
        graph.client = SimpleNamespace(ping=self._ping, exists=lambda _: 0)
        return graph

    def _ping(self) -> bool:
        from redis.exceptions import ConnectionError as RedisConnectionError

        if not self.alive:
            raise RedisConnectionError("Error 2 connecting to unix socket")
        return True


def test_concurrent_first_calls_build_one_connection(monkeypatch) -> None:
    import threading
    import time

    from potpie_context_engine.adapters.outbound.graph import falkordb_writer
    from potpie_context_engine.adapters.outbound.graph.falkordb_pots import (
        FalkorDBGraphProvider,
    )

    built: list[_LiteDatabase] = []

    def _build(_settings):
        time.sleep(0.05)  # spawning the embedded server takes a while
        built.append(_LiteDatabase())
        return built[-1]

    monkeypatch.setattr(falkordb_writer, "build_falkordb_database", _build)
    provider = FalkorDBGraphProvider(_FakeSettings(mode="lite"))
    start = threading.Barrier(8)
    handles: list[object] = []

    def _first_call(pot_id: str) -> None:
        start.wait()
        handles.append(provider(pot_id))

    threads = [
        threading.Thread(target=_first_call, args=(f"pot-{i % 2}",)) for i in range(8)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(built) == 1
    assert len({id(handle) for handle in handles}) == 2


def test_a_dead_embedded_server_is_replaced_on_the_next_call(monkeypatch) -> None:
    from potpie_context_engine.adapters.outbound.graph import falkordb_writer
    from potpie_context_engine.adapters.outbound.graph.falkordb_pots import (
        FalkorDBGraphProvider,
    )

    built: list[_LiteDatabase] = []
    monkeypatch.setattr(
        falkordb_writer,
        "build_falkordb_database",
        lambda _s: built.append(_LiteDatabase()) or built[-1],
    )
    provider = FalkorDBGraphProvider(_FakeSettings(mode="lite"))
    first = provider("pot-a")
    assert provider("pot-a") is first

    built[0].alive = False

    # Every pot's handle is replaced, not only the one asked for first.
    second = provider("pot-a")
    assert second is not first
    assert second is built[1].graphs["g:pot-a"]
    assert provider("pot-a") is second
    assert len(built) == 2


def test_index_failures_other_than_already_indexed_log_a_warning(caplog) -> None:
    import logging

    from potpie_context_engine.adapters.outbound.graph import falkordb_pots

    class _Graph:
        def __init__(self, message: str) -> None:
            self.message = message

        def query(self, _stmt: str) -> None:
            raise RuntimeError(self.message)

    with caplog.at_level(logging.DEBUG, logger=falkordb_pots.logger.name):
        falkordb_pots.create_index(_Graph("Attribute 'k' is already indexed"), "A")
        falkordb_pots.create_index(_Graph("out of memory"), "B")

    levels = {
        record.message.split(" (")[1][0]: record.levelno for record in caplog.records
    }
    assert levels == {"A": logging.DEBUG, "B": logging.WARNING}
