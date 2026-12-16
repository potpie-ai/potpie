"""Load the benchmark dataset into FalkorDB.

Two layouts:

``per-pot``  one graph per pot, named ``<graph>:<pot_id>``, as the engine
             stores pots.
``shared``   every pot in one graph, as the engine stored pots before. Use it
             to measure such an engine, or the copy of its pots to their own
             graphs.

Usage (from ``potpie/context-engine``)::

    uv run python scripts/read_path_bench/seed.py --size 100k --graph pp
    uv run python scripts/read_path_bench/seed.py --size 100k --layout shared
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import dataset  # noqa: E402

BATCH = 500

_ENTITY_INDEX = "CREATE INDEX FOR (n:Entity) ON (n.group_id, n.entity_key)"
_POT_ENTITY_INDEX = "CREATE INDEX FOR (n:Entity) ON (n.entity_key)"

_CREATE_EDGES = (
    "UNWIND $rows AS row "
    "MATCH (a:Entity {group_id: $gid, entity_key: row.s}), "
    "(b:Entity {group_id: $gid, entity_key: row.o}) "
    "CREATE (a)-[r:RELATES_TO]->(b) SET r = row.props, "
    "r.fact_embedding = vecf32(row.emb)"
)


def graph_name(base: str, layout: str, pot_id: str) -> str:
    return base if layout == "shared" else f"{base}:{pot_id}"


def _query(graph, cypher: str, params: dict | None = None) -> None:
    graph.query(cypher, params=params, timeout=0)


def _create_index(graph, statement: str) -> None:
    try:
        _query(graph, statement)
    except Exception as exc:  # noqa: BLE001
        if "already indexed" not in str(exc).lower():
            raise


def pot_exists(db, base: str, layout: str, pot_id: str) -> bool:
    """Whether the pot already holds data in this layout."""
    name = graph_name(base, layout, pot_id)
    if layout == "per-pot":
        return bool(db.connection.exists(name))
    if not db.connection.exists(name):
        return False
    rows = (
        db.select_graph(name)
        .ro_query(
            "MATCH (v:PotpieRevision {pot_id: $pot}) RETURN count(v)", {"pot": pot_id}
        )
        .result_set
    )
    return bool(rows and rows[0][0])


def seed_pot(db, base: str, layout: str, pot: dataset.Pot) -> int:
    """Load one pot, which must not exist yet: loading twice duplicates it."""
    graph = db.select_graph(graph_name(base, layout, pot.pot_id))
    # The loader finds each claim's endpoints by key. A pot's own graph has
    # no use for an index on the pot id.
    _create_index(graph, _ENTITY_INDEX if layout == "shared" else _POT_ENTITY_INDEX)
    _query(
        graph,
        "CREATE (v:PotpieRevision {pot_id: $pot, version: 1})",
        {"pot": pot.pot_id},
    )
    by_label: dict[str, list[dict]] = defaultdict(list)
    for label, _, props in dataset.entities(pot):
        by_label[label].append(props)
    for label, rows in by_label.items():
        for start in range(0, len(rows), 2000):
            _query(
                graph,
                f"UNWIND $rows AS row CREATE (n:Entity:{label}) SET n = row",
                {"rows": rows[start : start + 2000]},
            )
    for start in range(0, pot.facts, BATCH):
        rows = list(dataset.edges(pot, start=start, stop=min(pot.facts, start + BATCH)))
        vectors = dataset.embeddings(rows).round(5).tolist()
        _query(
            graph,
            _CREATE_EDGES,
            {
                "gid": pot.pot_id,
                "rows": [
                    {"s": r["subject"], "o": r["object"], "props": r["props"], "emb": v}
                    for r, v in zip(rows, vectors)
                ],
            },
        )
    return pot.facts


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="redis://127.0.0.1:56379")
    parser.add_argument("--graph", default="bench")
    parser.add_argument("--size", choices=sorted(dataset.SIZES), default="100k")
    parser.add_argument("--layout", choices=("shared", "per-pot"), default="per-pot")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--pots",
        default=None,
        help="comma-separated fact counts: load only the first pot of each "
        "size, which is the pot bench.py measures",
    )
    args = parser.parse_args()

    from falkordb import FalkorDB

    db = FalkorDB.from_url(args.url, socket_timeout=dataset.SOCKET_TIMEOUT_S)
    pots = dataset.pots(args.size)
    if args.pots:
        wanted = {f"pot-{int(value)}-0000" for value in args.pots.split(",")}
        pots = [pot for pot in pots if pot.pot_id in wanted]
        if len(pots) != len(wanted):
            raise SystemExit(f"--size {args.size} has no pot for some of --pots")
    # A second load would duplicate every entity and multiply the claims, while
    # the report would still count one load.
    present = [
        p.pot_id for p in pots if pot_exists(db, args.graph, args.layout, p.pot_id)
    ]
    if present:
        raise SystemExit(
            f"{len(present)} pots of this dataset already exist under {args.graph!r}, "
            f"such as {present[0]!r}. Use another --graph, or delete the old one "
            "first (see README.md)."
        )
    started = time.monotonic()
    done = 0
    # A shared graph serialises its writers, so more workers only add queueing.
    workers = 1 if args.layout == "shared" else args.workers
    with ThreadPoolExecutor(workers) as pool:
        for facts in pool.map(
            lambda pot: seed_pot(db, args.graph, args.layout, pot), pots
        ):
            done += facts
            if done % 20_000 < facts:
                rate = done / (time.monotonic() - started)
                print(f"{done} facts, {rate:.0f}/s", flush=True)
    info = db.connection.info("memory")
    print(
        json.dumps(
            {
                "layout": args.layout,
                "size": args.size,
                "pots": len(pots),
                "facts": done,
                "seconds": round(time.monotonic() - started, 1),
                "used_memory_mb": round(info["used_memory"] / 2**20, 1),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
