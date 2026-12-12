"""Measure what readers of one pot pay while another pot is being written.

FalkorDB holds one read/write lock per graph: a write query blocks every
reader of its graph until it commits. With every pot in one graph, one pot's
ingestion stalls all pots' reads. With a graph per pot the lock is per pot.

The script times a read against ``--pot`` from ``--readers`` threads, first
alone, then while a writer loads a fresh pot of ``--write-facts`` claims in
batches from a second process, and reports both latency distributions.

Each run writes a pot of its own, ``pot-writer-<random hex>``, so it never
touches existing data and concurrent runs do not collide. The run deletes only
that pot afterwards, also when the writer fails or the run is interrupted.

Usage (from ``potpie/context-engine``)::

    uv run python scripts/read_path_bench/contention.py --graph pp

``--layout shared`` measures an engine from before the graph per pot; see
``bench.py``.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bench  # noqa: E402
import dataset  # noqa: E402
import seed  # noqa: E402


def new_writer_pot() -> str:
    return f"pot-writer-{uuid.uuid4().hex[:12]}"


def _percentile(values: list[float], share: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(len(ordered) * share))]


def _summary(
    latencies: list[float], failures: list[str], seconds: float
) -> dict[str, object]:
    out: dict[str, object] = {
        "reads": len(latencies),
        "reads_per_s": round(len(latencies) / seconds, 1),
        "failed_reads": len(failures),
    }
    if latencies:
        out.update(
            p50_ms=round(statistics.median(latencies) * 1000, 2),
            p99_ms=round(_percentile(latencies, 0.99) * 1000, 2),
            max_ms=round(max(latencies) * 1000, 2),
        )
    if failures:
        out["first_failure"] = failures[0]
    return out


def read_phase(op, pot_id: str, readers: int, until) -> dict[str, object]:
    """Run ``op`` from ``readers`` threads until ``until()`` is true.

    A read that raises, such as one that waits past the engine's socket
    timeout, counts as a failed read and the thread goes on.
    """
    latencies: list[list[float]] = [[] for _ in range(readers)]
    failures: list[str] = []

    def loop(mine: list[float]) -> None:
        while not until():
            started = time.perf_counter()
            try:
                op(pot_id)
            except Exception as exc:  # noqa: BLE001 - the failure is the finding
                waited = time.perf_counter() - started
                failures.append(f"{type(exc).__name__} after {waited:.1f} s: {exc}")
                continue
            mine.append(time.perf_counter() - started)

    threads = [threading.Thread(target=loop, args=(mine,)) for mine in latencies]
    started = time.perf_counter()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    seconds = time.perf_counter() - started
    return _summary([value for mine in latencies for value in mine], failures, seconds)


def drop_writer_pot(db, base: str, layout: str, pot_id: str) -> None:
    graph = db.select_graph(seed.graph_name(base, layout, pot_id))
    if layout == "per-pot":
        try:
            graph.delete()
        except Exception:  # noqa: BLE001 - nothing to delete
            pass
        return
    for cypher in (
        "MATCH (n:Entity {group_id: $gid}) DETACH DELETE n",
        "MATCH (v:PotpieRevision {pot_id: $gid}) DELETE v",
    ):
        graph.query(cypher, params={"gid": pot_id}, timeout=0)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="redis://127.0.0.1:56379")
    parser.add_argument("--graph", default="bench")
    parser.add_argument("--layout", choices=("shared", "per-pot"), default="per-pot")
    parser.add_argument("--pot", default="pot-30000-0000")
    parser.add_argument("--op", default="claims by subject")
    parser.add_argument("--readers", type=int, default=2)
    parser.add_argument("--write-facts", type=int, default=20_000)
    parser.add_argument("--idle-seconds", type=float, default=5.0)
    parser.add_argument("--out", default=None)
    parser.add_argument("--write-only", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--writer-pot", help=argparse.SUPPRESS)
    args = parser.parse_args()

    from falkordb import FalkorDB

    if args.write_only:
        seed.seed_pot(
            FalkorDB.from_url(args.url, socket_timeout=dataset.SOCKET_TIMEOUT_S),
            args.graph,
            args.layout,
            dataset.Pot(args.writer_pot, args.write_facts),
        )
        return 0

    bench.check_layout(args.layout)
    backend, service, workbench, _ = bench.build(args.url, args.graph)
    op = bench.operations(backend, service, workbench)[args.op]
    db = FalkorDB.from_url(args.url, socket_timeout=dataset.SOCKET_TIMEOUT_S)
    writer_pot = new_writer_pot()
    if seed.pot_exists(db, args.graph, args.layout, writer_pot):
        # Never write to, or delete, a pot this run did not create.
        raise SystemExit(f"writer pot {writer_pot} already exists; run again")
    op(args.pot)

    deadline = time.perf_counter() + args.idle_seconds
    alone = read_phase(
        op, args.pot, args.readers, lambda: time.perf_counter() > deadline
    )

    # The writer runs in its own process, so it competes with the readers for
    # FalkorDB only, not for this interpreter.
    started = time.perf_counter()
    writer = subprocess.Popen(
        [
            sys.executable,
            __file__,
            "--write-only",
            *("--url", args.url, "--graph", args.graph, "--layout", args.layout),
            *("--write-facts", str(args.write_facts), "--writer-pot", writer_pot),
        ]
    )
    try:
        contended = read_phase(
            op, args.pot, args.readers, lambda: writer.poll() is not None
        )
        write_seconds = time.perf_counter() - started
    finally:
        # Stop a writer the run left running before deleting what it wrote,
        # so the delete sees every batch, partial loads included.
        if writer.poll() is None:
            writer.terminate()
        writer.wait()
        drop_writer_pot(db, args.graph, args.layout, writer_pot)
    if writer.returncode:
        raise SystemExit(f"writer failed with {writer.returncode}")

    report = {
        "layout": args.layout,
        "op": args.op,
        "pot": args.pot,
        "readers": args.readers,
        "write_facts": args.write_facts,
        "write_seconds": round(write_seconds, 1),
        "alone": alone,
        "while_writing": contended,
    }
    print(json.dumps(report, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
