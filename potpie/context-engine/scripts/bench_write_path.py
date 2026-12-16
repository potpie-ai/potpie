#!/usr/bin/env python3
"""Benchmark the FalkorDB write path: many pots, concurrent writers, growing graphs.

Drives ``backend.mutation.apply_async`` against a FalkorDB server and reports
throughput, latency, failures, client CPU and memory, and FalkorDB CPU and
memory. See WRITE_PATH_BENCHMARK.md beside this file for how to run it.
"""

from __future__ import annotations

import argparse
import asyncio
import cProfile
import json
import multiprocessing
import os
import pstats
import random
import resource
import statistics
import sys
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def _parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--url", default="redis://127.0.0.1:56379")
    p.add_argument("--engine-src", help="benchmark another checkout's src directory")
    p.add_argument("--label", default="run")
    p.add_argument("--pots", type=int, default=100)
    p.add_argument("--writers", type=int, default=16, help="concurrent writers, total")
    p.add_argument("--processes", type=int, default=1, help="client processes")
    p.add_argument("--writes", type=int, default=600, help="writes, total")
    p.add_argument("--entities", type=int, default=10, help="entity upserts per write")
    p.add_argument("--claims", type=int, default=10, help="claim upserts per write")
    p.add_argument("--update-ratio", type=float, default=0.3)
    p.add_argument("--preload", type=int, default=0, help="entities per pot first")
    p.add_argument("--no-journal", action="store_true")
    p.add_argument(
        "--text-tokens",
        action="store_true",
        help="give each pot the exact-text token index first (prototype)",
    )
    p.add_argument(
        "--records",
        action="store_true",
        help="claims name a pull request in their fact, URL and source ref",
    )
    p.add_argument("--embedder", choices=("none", "hash"), default="none")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--timeout", type=float, default=300.0, help="seconds per phase")
    p.add_argument("--profile", help="write cProfile stats of one writer here")
    p.add_argument("--json", help="append the result as one JSON line here")
    p.add_argument("--keep", action="store_true", help="leave the graphs in place")
    return p.parse_args(argv)


class _Settings:
    """Server-mode settings for one benchmark namespace."""

    def __init__(self, url, name):
        self._url, self._name = url, name

    def is_enabled(self):
        return True

    def falkordb_mode(self):
        return "server"

    def falkordb_url(self):
        return self._url

    def falkordb_graph_name(self):
        return self._name


class _HashEmbedder:
    """A deterministic embedder with no model, to exercise the vector write."""

    dimensions = 64

    def embed(self, text):
        rng = random.Random(text)
        return [rng.uniform(-1, 1) for _ in range(self.dimensions)]

    def embed_many(self, texts):
        return [self.embed(text) for text in texts]


def _backend(args, name):
    from potpie_context_engine.adapters.outbound.graph.backends.falkordb_backend import (
        FalkorDBGraphBackend,
    )

    embedder = _HashEmbedder() if args.embedder == "hash" else None
    return FalkorDBGraphBackend(_Settings(args.url, name), embedder=embedder)


class _Workload:
    """Deterministic batches: new and updated services with DEPENDS_ON claims."""

    def __init__(self, args, seed):
        self.args, self.rng = args, random.Random(seed)
        # Keys an update may pick: the preloaded ones, then those this
        # process's writes created, added only once the write landed.
        self.written = {pot: [] for pot in range(args.pots)}
        self._written = {pot: set() for pot in range(args.pots)}
        self.tag = f"{seed:x}"

    def remember(self, pot, batch):
        """Make a landed batch's new entities eligible for updates."""
        for upsert in batch.entity_upserts:
            key = upsert.entity_key
            if not key.startswith("service:pre-") and key not in self._written[pot]:
                self._written[pot].add(key)
                self.written[pot].append(key)

    def batch(self, pot, entities=None, claims=None):
        from potpie_context_engine.core.graph_mutations import EdgeUpsert, EntityUpsert
        from potpie_context_engine.core.reconciliation import MutationBatch

        entities = self.args.entities if entities is None else entities
        claims = self.args.claims if claims is None else claims
        keys = []
        written = self.written[pot]
        known = self.args.preload + len(written)
        for _ in range(entities):
            if known and self.rng.random() < self.args.update_ratio:
                pick = self.rng.randrange(known)
                keys.append(
                    f"service:pre-{pick}"
                    if pick < self.args.preload
                    else written[pick - self.args.preload]
                )
            else:
                keys.append(f"service:{self.tag}-{uuid.uuid4().hex[:12]}")
        keys = list(dict.fromkeys(keys))
        upserts = [
            EntityUpsert(
                key,
                ("Entity", "Service"),
                {"summary": f"{key} handles requests {self.rng.random():.6f}"},
            )
            for key in keys
        ]
        edges = []
        for i in range(claims if len(keys) > 1 else 0):
            source_ref = f"bench:{self.tag}"
            fact = f"{keys[i % len(keys)]} calls {keys[(i + 1) % len(keys)]}"
            if self.args.records:
                # Three mentions of one pull request, as a GitHub event has.
                number = self.rng.randrange(1, 100_000)
                source_ref = f"github:acme/app:pr:{number}"
                fact += (
                    f", changed in PR #{number} "
                    f"(https://github.com/acme/app/pull/{number})"
                )
            edges.append(
                EdgeUpsert(
                    "DEPENDS_ON",
                    keys[i % len(keys)],
                    keys[(i + 1) % len(keys)],
                    {
                        "claim_key": f"dep:{uuid.uuid4().hex[:16]}",
                        "source_ref": source_ref,
                        "source_system": "bench",
                        "truth": "authoritative_fact",
                        "fact": fact,
                    },
                )
            )
        return MutationBatch(entity_upserts=upserts, edge_upserts=edges)

    def preload_batch(self, start, count):
        from potpie_context_engine.core.graph_mutations import EntityUpsert
        from potpie_context_engine.core.reconciliation import MutationBatch

        return MutationBatch(
            entity_upserts=[
                EntityUpsert(
                    f"service:pre-{i}",
                    ("Entity", "Service"),
                    {"summary": f"preloaded service {i}"},
                )
                for i in range(start, start + count)
            ]
        )


def _pot(namespace, index):
    return f"{namespace}-pot-{index}"


def _prepare(args, namespace):
    """Provision, preload and activate the journal, outside the measured window."""
    backend = _backend(args, namespace)
    result = backend.provision()
    if not result.ok:
        raise SystemExit(f"provision failed: {result.detail}")
    workload = _Workload(args, args.seed)
    started = time.perf_counter()
    for index in range(args.pots):
        pot = _pot(namespace, index)
        for start in range(0, args.preload, 500):
            backend.mutation.apply(
                workload.preload_batch(start, min(500, args.preload - start)),
                expected_pot_id=pot,
            )
        if not args.no_journal:
            backend.journal.activate(pot_id=pot, rollback_enabled=True)
        if args.text_tokens:
            from potpie_context_engine.adapters.outbound.graph import (
                falkordb_atomic,
                falkordb_text_tokens,
            )

            graph = backend.graph_provider.for_write(pot)
            falkordb_atomic._ensure_state(graph, pot)
            falkordb_text_tokens.enable_text_tokens(graph, pot)
    return time.perf_counter() - started


def _worker(args, namespace, worker, writers, writes, queue):
    """One client process: ``writers`` concurrent writers sharing ``writes``."""
    if args.engine_src:
        sys.path.insert(0, args.engine_src)
    backend = _backend(args, namespace)
    workload = _Workload(args, args.seed * 1000 + worker)
    rng = random.Random(args.seed * 7919 + worker)
    latencies, errors = [], Counter()
    remaining = iter(range(writes))
    deadline = time.monotonic() + args.timeout
    profiler = cProfile.Profile() if args.profile and worker == 0 else None

    async def writer():
        for _ in remaining:
            if time.monotonic() > deadline:
                errors["timeout: run exceeded --timeout"] += 1
                continue
            index = rng.randrange(args.pots)
            batch = workload.batch(index)
            started = time.perf_counter()
            try:
                await backend.mutation.apply_async(
                    batch, expected_pot_id=_pot(namespace, index)
                )
            except Exception as exc:  # noqa: BLE001 - every failure is a result
                errors[f"{type(exc).__name__}: {str(exc)[:80]}"] += 1
            else:
                # Wall-clock completion time orders samples across processes.
                latencies.append((time.time(), time.perf_counter() - started))
                workload.remember(index, batch)

    async def main():
        asyncio.get_running_loop().set_default_executor(
            ThreadPoolExecutor(max_workers=max(8, writers))
        )
        await asyncio.gather(*(writer() for _ in range(writers)))

    cpu_before = time.process_time()
    if profiler:
        profiler.enable()
    asyncio.run(main())
    if profiler:
        profiler.disable()
        profiler.dump_stats(args.profile)
    queue.put(
        {
            "latencies": latencies,
            "errors": dict(errors),
            "cpu": time.process_time() - cpu_before,
            "rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        }
    )


def _server(url):
    import redis

    client = redis.Redis.from_url(url)
    info = client.info()
    return {
        "memory": info["used_memory"],
        "cpu": info["used_cpu_user"] + info["used_cpu_sys"],
        "commands": info["total_commands_processed"],
    }


def _drop(url, namespace):
    import redis

    client = redis.Redis.from_url(url)
    for key in client.scan_iter(match=f"{namespace}*", count=1000):
        client.delete(key)


def _collect(workers, queue, args, namespace):
    """Each worker's result, or exit when a worker died without one."""
    from queue import Empty

    parts = []
    while len(parts) < len(workers):
        try:
            parts.append(queue.get(timeout=1))
            continue
        except Empty:
            pass
        # A worker that exits flushes its result first, so once every worker
        # has exited, an empty queue means a result will never arrive.
        failed = [p.exitcode for p in workers if p.exitcode not in (None, 0)]
        if not failed and all(p.exitcode is not None for p in workers):
            # A worker may have exited after the wait above gave up.
            try:
                while len(parts) < len(workers):
                    parts.append(queue.get(timeout=1))
            except Empty:
                pass
            if len(parts) == len(workers):
                break
        if failed or all(p.exitcode is not None for p in workers):
            for process in workers:
                if process.is_alive():
                    process.terminate()
                process.join()
            if not args.keep:
                _drop(args.url, namespace)
            raise SystemExit(f"a benchmark worker exited without a result: {failed}")
    return parts


def _percentile(values, fraction):
    return values[min(len(values) - 1, int(len(values) * fraction))] * 1000


def run(args):
    if args.engine_src:
        sys.path.insert(0, args.engine_src)
    namespace = f"bench_{uuid.uuid4().hex[:8]}"
    empty = _server(args.url)
    prepare_s = _prepare(args, namespace)
    before = _server(args.url)
    queue = multiprocessing.get_context("spawn").Queue()
    share = [args.writes // args.processes] * args.processes
    share[0] += args.writes - sum(share)
    # Spread the writers so the processes run exactly --writers between them.
    writers = [
        args.writers // args.processes + (i < args.writers % args.processes)
        for i in range(args.processes)
    ]
    workers = [
        multiprocessing.get_context("spawn").Process(
            target=_worker, args=(args, namespace, i, writers[i], share[i], queue)
        )
        for i in range(args.processes)
    ]
    started = time.perf_counter()
    for process in workers:
        process.start()
    parts = _collect(workers, queue, args, namespace)
    elapsed = time.perf_counter() - started
    for process in workers:
        process.join()
    after = _server(args.url)
    timed = sorted(sample for part in parts for sample in part["latencies"])
    latencies = sorted(latency for _, latency in timed)
    in_order = [latency for _, latency in timed]
    errors = Counter()
    for part in parts:
        errors.update(part["errors"])
    ok = len(latencies)
    tenth = max(1, len(in_order) // 10)
    result = {
        "label": args.label,
        "pots": args.pots,
        "writers": args.writers,
        "processes": args.processes,
        "writes": args.writes,
        "facts_per_write": args.entities + args.claims,
        "preload": args.preload,
        "journal": not args.no_journal,
        "embedder": args.embedder,
        "text_tokens": args.text_tokens,
        "records": args.records,
        "ok": ok,
        "failed": sum(errors.values()),
        "errors": dict(errors.most_common(3)),
        "elapsed_s": round(elapsed, 2),
        "writes_per_s": round(ok / elapsed, 1),
        "p50_ms": round(_percentile(latencies, 0.50), 2) if ok else None,
        "p95_ms": round(_percentile(latencies, 0.95), 2) if ok else None,
        "p99_ms": round(_percentile(latencies, 0.99), 2) if ok else None,
        "first_tenth_p50_ms": round(statistics.median(in_order[:tenth]) * 1000, 2)
        if ok
        else None,
        "last_tenth_p50_ms": round(statistics.median(in_order[-tenth:]) * 1000, 2)
        if ok
        else None,
        "client_cpu_ms_per_ok": round(sum(p["cpu"] for p in parts) / ok * 1000, 2)
        if ok
        else None,
        "client_peak_rss_mb": round(max(p["rss_kb"] for p in parts) / 1024, 1),
        "server_cpu_ms_per_ok": round((after["cpu"] - before["cpu"]) / ok * 1000, 2)
        if ok
        else None,
        "server_commands_per_ok": round(
            (after["commands"] - before["commands"]) / ok, 1
        )
        if ok
        else None,
        "server_kb_per_ok": round((after["memory"] - before["memory"]) / ok / 1024, 1)
        if ok
        else None,
        "server_kb_per_empty_pot": round(
            (before["memory"] - empty["memory"]) / args.pots / 1024, 1
        )
        if not args.preload
        else None,
        "server_mb_total": round((after["memory"] - empty["memory"]) / 2**20, 1),
        "prepare_s": round(prepare_s, 2),
    }
    if not args.keep:
        _drop(args.url, namespace)
    if args.profile:
        stats = pstats.Stats(args.profile)
        stats.sort_stats("cumulative").print_stats(35)
    return result


def main(argv=None):
    args = _parse(argv)
    if not 1 <= args.processes <= args.writers:
        raise SystemExit("--processes must be between 1 and --writers")
    if args.engine_src:
        args.engine_src = str(Path(args.engine_src).resolve())
    else:
        os.environ.setdefault("CONTEXT_ENGINE_EMBEDDER", "none")
    result = run(args)
    print(json.dumps(result, indent=2))
    if args.json:
        with open(args.json, "a") as handle:
            handle.write(json.dumps(result) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
