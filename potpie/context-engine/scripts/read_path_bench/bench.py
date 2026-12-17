"""Time the context engine's read path against a seeded FalkorDB.

Every operation goes through the engine's own entry points (``DefaultGraphService``,
the claim-query, inspection and analytics ports of ``FalkorDBGraphBackend``), so
the same script measures any revision of the engine.

Usage (from ``potpie/context-engine``, after ``seed.py``)::

    uv run python scripts/read_path_bench/bench.py --size 100k --graph pp \
        --all-pots --label patched --out /tmp/patched-100k.json

``--layout`` says how ``seed.py`` loaded the data. The engine keeps one graph
per pot, so it reads ``--layout per-pot`` data. To measure an engine from
before that change, check its ``src`` out and pass ``--layout shared``.

Per operation and pot it reports p50/p95 latency, FalkorDB round trips, server
execution time, reply bytes, rows returned, query-embedder calls, and the peak
Python allocation of one run.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import resource
import statistics
import sys
import time
import tracemalloc
from collections.abc import Callable
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import dataset  # noqa: E402

QUERY = "what changed about topic_7 recently"
SERVICE = "service:1"
ACTIVITY = "activity:github:acme/app:pr:3"


class Counters:
    """Round trips, rows and server time of every query a graph handle runs."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.queries = 0
        self.rows = 0
        self.server_ms = 0.0

    def install(self) -> None:
        from falkordb.graph import Graph

        counters = self

        def wrap(name: str) -> None:
            original = getattr(Graph, name)

            def counted(self, *args, **kwargs):
                result = original(self, *args, **kwargs)
                counters.queries += 1
                counters.rows += len(getattr(result, "result_set", None) or ())
                try:
                    counters.server_ms += float(result.run_time_ms or 0.0)
                except (AttributeError, IndexError, TypeError, ValueError):
                    pass
                return result

            setattr(Graph, name, counted)

        wrap("query")
        wrap("ro_query")


def check_layout(layout: str) -> None:
    """Stop when the seeded layout is not the one this engine reads.

    An engine with a graph per pot would copy each pot out of a shared graph
    on first use, and the run would time that copy instead of the reads.
    """
    per_pot_engine = (
        importlib.util.find_spec(
            "potpie_context_engine.adapters.outbound.graph.falkordb_pots"
        )
        is not None
    )
    if per_pot_engine != (layout == "per-pot"):
        raise SystemExit(
            f"this engine keeps {'one graph per pot' if per_pot_engine else 'every pot in one graph'}; "
            f"it cannot measure data seeded with --layout {layout}"
        )


def build(url: str, graph: str):
    """The engine's FalkorDB backend and services over the seeded data."""
    os.environ.update(
        CONTEXT_ENGINE_FALKORDB_URL=url,
        CONTEXT_ENGINE_FALKORDB_MODE="server",
        CONTEXT_GRAPH_ENABLED="1",
        CONTEXT_ENGINE_FALKORDB_GRAPH_NAME=graph,
    )
    from potpie_context_engine.adapters.outbound.graph.backends import build_backend
    from potpie_context_engine.application.services.graph_service import (
        DefaultGraphService,
    )
    from potpie_context_engine.core.mutation_plan_store import InMemoryGraphPlanStore
    from potpie_context_engine.core.workbench_service import GraphWorkbenchService

    embedder = dataset.TopicEmbedder()
    backend = build_backend("falkordb", embedder=embedder)
    service = DefaultGraphService(backend=backend)
    workbench = GraphWorkbenchService(
        backend=backend, plan_store=InMemoryGraphPlanStore()
    )
    return backend, service, workbench, embedder


def operations(backend, service, workbench) -> dict[str, Callable[[str], Any]]:
    from potpie_context_engine.core.ports.agent_context import (
        ResolveRequest,
        SearchRequest,
    )
    from potpie_context_engine.core.ports.claim_query import ClaimQueryFilter
    from potpie_context_engine.core.ports.graph_service import (
        GraphEntitySearchRequest,
        GraphReadRequest,
    )

    claims = backend.claim_query
    return {
        "resolve feature": lambda pot: service.resolve(
            ResolveRequest(pot_id=pot, task=QUERY, intent="feature")
        ),
        "resolve feature, service scope": lambda pot: service.resolve(
            ResolveRequest(
                pot_id=pot, task=QUERY, intent="feature", scope={"service": SERVICE}
            )
        ),
        "resolve debugging": lambda pot: service.resolve(
            ResolveRequest(pot_id=pot, task=QUERY, intent="debugging")
        ),
        "resolve review, no query": lambda pot: service.resolve(
            ResolveRequest(pot_id=pot, intent="review")
        ),
        "search": lambda pot: service.search(SearchRequest(pot_id=pot, query=QUERY)),
        "search named record (PR 42)": lambda pot: service.search(
            SearchRequest(pot_id=pot, query="PR 42")
        ),
        "search_entities": lambda pot: service.search_entities(
            GraphEntitySearchRequest(pot_id=pot, query=QUERY)
        ),
        "search_entities named record (PR 42)": lambda pot: service.search_entities(
            GraphEntitySearchRequest(pot_id=pot, query="PR 42")
        ),
        "read timeline": lambda pot: service.read(
            GraphReadRequest(pot_id=pot, subgraph="recent_changes", view="timeline")
        ),
        "read inspection slice": lambda pot: service.read(
            GraphReadRequest(
                pot_id=pot, subgraph="admin", view="inspection_slice", limit=50
            )
        ),
        "data_plane_status": lambda pot: service.data_plane_status(pot),
        "claims by predicate, limit 64": lambda pot: claims.find_claims(
            ClaimQueryFilter(pot_id=pot, predicate_in=("DECIDED", "AFFECTS"), limit=64)
        ),
        "claims by subject": lambda pot: claims.find_claims(
            ClaimQueryFilter(pot_id=pot, subject_key_in=(SERVICE,), limit=64)
        ),
        "claims by claim key": lambda pot: claims.find_claims(
            ClaimQueryFilter(pot_id=pot, claim_key_in=("claim:mentions:0",))
        ),
        "claims by predicate, no limit": lambda pot: claims.find_claims(
            ClaimQueryFilter(pot_id=pot, predicate_in=("POLICY_APPLIES_TO",))
        ),
        "claims ranked by query": lambda pot: claims.find_claims(
            ClaimQueryFilter(pot_id=pot, fact_query=QUERY, limit=20)
        ),
        "claims ranked by query, predicates": lambda pot: claims.find_claims(
            ClaimQueryFilter(
                pot_id=pot,
                fact_query=QUERY,
                predicate_in=("DECIDED", "AFFECTS"),
                subgraph_not_in=("knowledge",),
                limit=20,
            )
        ),
        "entity properties, 50 keys": lambda pot: claims.entity_properties_many(
            pot_id=pot,
            entity_keys=[dataset.entity_key("code", i) for i in range(50)],
        ),
        "neighborhood depth 1": lambda pot: backend.inspection.neighborhood(
            pot_id=pot, entity_key=ACTIVITY, depth=1
        ),
        "neighborhood depth 2": lambda pot: backend.inspection.neighborhood(
            pot_id=pot, entity_key=ACTIVITY, depth=2
        ),
        "neighborhood depth 1, hub, limit 50": lambda pot: (
            backend.inspection.neighborhood(
                pot_id=pot, entity_key=SERVICE, depth=1, limit=50
            )
        ),
        "slice": lambda pot: backend.inspection.slice(
            pot_id=pot, filter_=ClaimQueryFilter(pot_id=pot)
        ),
        "slice by predicate, limit 200": lambda pot: backend.inspection.slice(
            pot_id=pot,
            filter_=ClaimQueryFilter(
                pot_id=pot, predicate_in=("DEPENDS_ON",), limit=200
            ),
        ),
        "path": lambda pot: backend.inspection.path(
            pot_id=pot,
            from_key=ACTIVITY,
            to_key=dataset.entity_key("decision", 1),
            max_depth=4,
        ),
        "counts": lambda pot: dict(backend.analytics.counts(pot)),
        "freshness": lambda pot: dict(backend.analytics.freshness(pot)),
        "quality summary": lambda pot: workbench.quality(pot_id=pot, report="summary"),
    }


def signature(result: Any) -> dict[str, Any]:
    """What a result contains, for comparing two revisions of the engine."""
    items: list[str]
    if hasattr(result, "items") and hasattr(result, "coverage"):
        raw = result.items
        items = [
            f"{item.include}|{item.candidate_key}"
            if hasattr(item, "candidate_key")
            else str(
                item.get("key")
                or item.get("entity_key")
                or item.get("claim_key")
                or item.get("id")
            )
            for item in raw
        ]
    elif hasattr(result, "entities"):
        items = [entity.key for entity in result.entities]
    elif hasattr(result, "nodes") and hasattr(result, "edges"):
        items = sorted(node.key for node in result.nodes) + sorted(
            f"{e.from_key}|{e.predicate}|{e.to_key}|"
            f"{dict(e.properties).get('record_id', '')}"
            for e in result.edges
        )
        items.append(f"truncated={result.truncated}")
    elif hasattr(result, "findings"):
        items = [json.dumps(result.metrics, sort_keys=True, default=str)]
        items += sorted(f.finding_id for f in result.findings)
    elif hasattr(result, "counts"):
        items = [
            json.dumps(
                {"counts": dict(result.counts), "freshness": dict(result.freshness)},
                sort_keys=True,
            )
        ]
    elif isinstance(result, dict):
        items = [json.dumps(result, sort_keys=True, default=str)]
    elif isinstance(result, list):
        items = [getattr(row, "record_id", None) or str(row) for row in result]
    else:
        items = [repr(result)]
    ordered = hashlib.sha1("\n".join(items).encode()).hexdigest()[:12]
    unordered = hashlib.sha1("\n".join(sorted(items)).encode()).hexdigest()[:12]
    return {
        "count": len(items),
        "ordered": ordered,
        "set": unordered,
        "head": items[:5],
    }


def measure(
    run: Callable[[], Any],
    counters: Counters,
    embedder,
    connection,
    *,
    budget_s: float,
    max_runs: int,
    cold: Callable[[], None] | None = None,
) -> dict[str, Any]:
    counters.reset()
    embedder.calls = 0
    if cold is not None:
        cold()
    net_before = connection.info("stats")["total_net_output_bytes"]
    started = time.perf_counter()
    result = run()
    first = time.perf_counter() - started
    net = connection.info("stats")["total_net_output_bytes"] - net_before
    stats = {
        "round_trips": counters.queries,
        "rows": counters.rows,
        "server_ms": round(counters.server_ms, 2),
        "reply_kb": round(net / 1024, 1),
        "embed_calls": embedder.calls,
        "result": signature(result),
    }
    del result

    times = [first]
    deadline = time.perf_counter() + budget_s
    while len(times) < max_runs and (len(times) < 3 or time.perf_counter() < deadline):
        if len(times) >= 2 and first > budget_s:
            break
        started = time.perf_counter()
        run()
        times.append(time.perf_counter() - started)
    # The first run also pays for FalkorDB compiling the query; report it apart.
    steady = sorted(times[1:]) or times
    stats.update(
        runs=len(times),
        first_ms=round(first * 1000, 2),
        p50_ms=round(statistics.median(steady) * 1000, 2),
        p95_ms=round(steady[min(len(steady) - 1, int(len(steady) * 0.95))] * 1000, 2),
        min_ms=round(steady[0] * 1000, 2),
    )

    if first <= budget_s * 3:
        tracemalloc.start()
        try:
            run()
            stats["peak_alloc_mb"] = round(
                tracemalloc.get_traced_memory()[1] / 2**20, 2
            )
        finally:
            tracemalloc.stop()
    return stats


def forget_query_embeddings(backend) -> None:
    """Empty the reader's query-embedding cache, when this revision has one.

    The first run of each operation then reports the embedder calls of a
    question the process has not seen; later runs time the steady state.
    """
    cache = getattr(backend.claim_query, "_embeddings", None)
    if cache is not None:
        cache.clear()


def wait_for_indexes(graph, timeout_s: float = 1800.0) -> None:
    """Block until every index of ``graph`` has finished building."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        rows = graph.ro_query("CALL db.indexes() YIELD label, status").result_set
        if all(status == "OPERATIONAL" for _, status in rows):
            return
        time.sleep(0.5)
    raise TimeoutError(f"indexes of {graph.name} did not finish building")


def open_pot(backend, embedder, pot_id: str) -> None:
    """Give a seeded pot the indexes the engine creates when it writes one."""
    for_write = getattr(getattr(backend, "graph_provider", None), "for_write", None)
    if for_write is None:
        # An engine with one graph for every pot indexes it on first use.
        backend.analytics.counts(pot_id)
        return
    for_write(pot_id, vector_dimensions=embedder.dimensions)


def graph_memory(connection, name: str) -> dict[str, Any]:
    """FalkorDB's own account of one graph's memory, and the server's total."""
    usage = _reply_map(connection.execute_command("GRAPH.MEMORY", "USAGE", name))
    by_type = _reply_map(usage["amortized_edge_attributes_by_type_sz_mb"])
    return {
        "used_memory_mb": round(connection.info("memory")["used_memory"] / 2**20, 1),
        "graph_mb": usage["total_graph_sz_mb"],
        "indices_mb": usage["indices_sz_mb"],
        "edge_attributes_mb": by_type.get("RELATES_TO", 0),
    }


def _reply_map(reply) -> dict[str, Any]:
    """A reply of names and values: a map from FalkorDB 4.16, a flat list from 6."""
    pairs = reply.items() if isinstance(reply, dict) else zip(reply[::2], reply[1::2])
    return {
        (key.decode() if isinstance(key, bytes) else key): value for key, value in pairs
    }


def enable_token_index(graph, connection, pot_id: str) -> dict[str, Any]:
    """Enable a pot's exact-text token index; what it took and what it holds."""
    from potpie_context_engine.adapters.outbound.graph.falkordb_text_tokens import (
        enable_text_tokens,
    )

    before = graph_memory(connection, graph.name)
    started = time.perf_counter()
    report = enable_text_tokens(graph, pot_id)
    report["seconds"] = round(time.perf_counter() - started, 2)
    report["before"] = before
    report["after"] = graph_memory(connection, graph.name)
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="redis://127.0.0.1:56379")
    parser.add_argument("--graph", default="bench")
    parser.add_argument("--size", choices=sorted(dataset.SIZES), default="100k")
    parser.add_argument("--layout", choices=("shared", "per-pot"), default="per-pot")
    parser.add_argument("--label", default="run")
    parser.add_argument("--out", default=None)
    parser.add_argument("--only", default=None, help="substring of operation names")
    parser.add_argument("--pots", default=None, help="comma-separated fact counts")
    parser.add_argument(
        "--skip",
        action="append",
        default=[],
        metavar="NAME@FACTS",
        help="leave out an operation on pots of at least this many facts, "
        "for reads that would exhaust memory; repeatable",
    )
    parser.add_argument(
        "--provision",
        action="store_true",
        help="run backend.provision() first, as `potpie setup` does",
    )
    parser.add_argument(
        "--all-pots",
        action="store_true",
        help="per-pot layout: open every pot first, so each graph has the "
        "engine's indexes and the FalkorDB memory reported covers the layout",
    )
    parser.add_argument(
        "--text-tokens",
        action="store_true",
        help="per-pot layout: give each measured pot the exact-text token "
        "index first (prototype), and report what building it cost",
    )
    parser.add_argument("--budget", type=float, default=4.0)
    parser.add_argument("--max-runs", type=int, default=40)
    args = parser.parse_args()

    counters = Counters()
    counters.install()
    check_layout(args.layout)
    backend, service, workbench, embedder = build(args.url, args.graph)

    from falkordb import FalkorDB

    db = FalkorDB.from_url(args.url, socket_timeout=dataset.SOCKET_TIMEOUT_S)
    connection = db.connection
    sizes = [facts for facts, _ in dataset.SIZES[args.size]]
    if args.pots:
        sizes = [int(value) for value in args.pots.split(",")]
    if args.provision:
        print("provision:", backend.provision().detail, flush=True)
    if args.all_pots and args.layout == "per-pot":
        for pot in dataset.pots(args.size):
            open_pot(backend, embedder, pot.pot_id)
        for pot in dataset.pots(args.size):
            wait_for_indexes(db.select_graph(f"{args.graph}:{pot.pot_id}"))
    for facts in sizes:
        open_pot(backend, embedder, f"pot-{facts}-0000")
        name = args.graph
        if args.layout == "per-pot":
            name = f"{args.graph}:pot-{facts}-0000"
        wait_for_indexes(db.select_graph(name))
    token_indexes = {}
    if args.text_tokens:
        if args.layout != "per-pot":
            parser.error("--text-tokens needs the per-pot layout")
        for facts in sizes:
            token_indexes[str(facts)] = enable_token_index(
                db.select_graph(f"{args.graph}:pot-{facts}-0000"),
                connection,
                f"pot-{facts}-0000",
            )
            print("token index", facts, json.dumps(token_indexes[str(facts)]))
    results: dict[str, dict[str, Any]] = {}
    for name, op in operations(backend, service, workbench).items():
        if args.only and args.only not in name:
            continue
        for facts in sorted(sizes):
            if any(
                name == skipped and facts >= int(floor)
                for skipped, _, floor in (item.rpartition("@") for item in args.skip)
            ):
                continue
            pot_id = f"pot-{facts}-0000"
            try:
                stats = measure(
                    lambda: op(pot_id),
                    counters,
                    embedder,
                    connection,
                    budget_s=args.budget,
                    max_runs=args.max_runs,
                    cold=lambda: forget_query_embeddings(backend),
                )
            except Exception as exc:  # noqa: BLE001
                stats = {"error": f"{type(exc).__name__}: {exc}"[:300]}
            results.setdefault(name, {})[str(facts)] = stats
            print(
                f"{name:38s} {facts:>7d}  "
                + (
                    stats["error"]
                    if "error" in stats
                    else f"p50 {stats['p50_ms']:>9.2f} ms  trips {stats['round_trips']:>3d}"
                    f"  rows {stats['rows']:>7d}  reply {stats['reply_kb']:>9.1f} KB"
                    f"  embeds {stats['embed_calls']}"
                    f"  alloc {stats.get('peak_alloc_mb', float('nan')):.1f} MB"
                    f"  n={stats['result']['count']}"
                ),
                flush=True,
            )
    memory = connection.info("memory")
    report = {
        "label": args.label,
        "size": args.size,
        "layout": args.layout,
        "falkordb_used_memory_mb": round(memory["used_memory"] / 2**20, 1),
        "client_max_rss_mb": round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1
        ),
        "operations": results,
    }
    if token_indexes:
        report["token_indexes"] = token_indexes
    print(
        f"FalkorDB {report['falkordb_used_memory_mb']} MB, "
        f"client peak RSS {report['client_max_rss_mb']} MB"
    )
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
