"""Print GRAPH.PROFILE for the Cypher the read path sends.

It records every query one engine operation runs, then replays each with
``GRAPH.PROFILE`` and prints the operators with their record counts and times.

Usage (from ``potpie/context-engine``)::

    uv run python scripts/read_path_bench/profile_plans.py --graph pp \
        --pot 30000 --only "claims by predicate"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bench  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="redis://127.0.0.1:56379")
    parser.add_argument("--graph", default="bench")
    parser.add_argument("--layout", choices=("shared", "per-pot"), default="per-pot")
    parser.add_argument("--pot", type=int, default=30000)
    parser.add_argument("--only", default=None, help="substring of operation names")
    args = parser.parse_args()

    from falkordb.graph import Graph

    recorded: list[tuple[Graph, str, dict]] = []
    for name in ("query", "ro_query"):
        original = getattr(Graph, name)

        def recording(self, q, params=None, *a, _original=original, **kw):
            recorded.append((self, q, dict(params or {})))
            return _original(self, q, params, *a, **kw)

        setattr(Graph, name, recording)

    bench.check_layout(args.layout)
    backend, service, workbench, _ = bench.build(args.url, args.graph)
    pot_id = f"pot-{args.pot}-0000"
    for name, op in bench.operations(backend, service, workbench).items():
        if args.only and args.only not in name:
            continue
        recorded.clear()
        try:
            op(pot_id)
        except Exception as exc:  # noqa: BLE001
            print(f"== {name}: {type(exc).__name__}: {exc}")
            continue
        queries = list(recorded)
        print(f"== {name} on {pot_id}: {len(queries)} queries")
        for index, (graph, cypher, params) in enumerate(queries, 1):
            shown = {
                key: (f"<{len(value)} values>" if isinstance(value, list) else value)
                for key, value in params.items()
                if value is not None
            }
            print(f"-- query {index} on graph {graph.name}")
            print("   " + " ".join(cypher.split())[:700])
            print(f"   params: {shown}")
            try:
                plan = graph.execute_command(
                    "GRAPH.PROFILE",
                    graph.name,
                    graph._build_params_header(params) + cypher,
                )
            except Exception as exc:  # noqa: BLE001
                print(f"   profile failed: {exc}")
                continue
            for line in plan:
                text = line.decode() if isinstance(line, bytes) else str(line)
                print("   | " + text[:260])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
