"""Measure a release of ``potpie`` on a pot of a given size.

Fills a throwaway home with synthetic claims, then runs each command as its own
process, the way an agent does. It works with the native programs and with the
Python releases, so it can compare the two::

    python scripts/benchmark_cli.py target/release/potpie --claims 10000
    python scripts/benchmark_cli.py old/bin/potpie --claims 10000

Prints one JSON object. Times are in milliseconds, and include the start of the
process. Embeddings are the built-in hashing ones.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import random
import subprocess
import tempfile
from time import perf_counter

WORDS = (
    "gateway retry budget cache queue token search index export import webhook "
    "tenant invoice refund ledger shard replica cursor schema payload quota "
    "timeout batch stream"
).split()


def service(number: int) -> str:
    return f"{WORDS[number % len(WORDS)]}-{number}"


def operations(count: int, services: int):
    """``count`` different calls between ``services`` services."""
    chance = random.Random(7)
    seen: set[tuple[int, int]] = set()
    while len(seen) < count:
        pair = chance.randrange(services), chance.randrange(services)
        if pair[0] == pair[1] or pair in seen:
            continue
        seen.add(pair)
        caller, called = map(service, pair)
        reason = " ".join(chance.choice(WORDS) for _ in range(3))
        yield {
            "op": "link_entities",
            "subject": f"service:{caller}",
            "predicate": "DEPENDS_ON",
            "object": f"service:{called}",
            "truth": "agent_claim",
            "description": f"{caller} calls {called} for {reason}",
        }


def percentiles(times: list[float]) -> dict[str, int]:
    times = sorted(times)
    at = {"p50": 0.5, "p95": 0.95, "p99": 0.99}
    return {
        name: round(times[min(len(times) - 1, int(part * len(times)))])
        for name, part in at.items()
    }


def measure(potpie: Path, claims: int, runs: int, root: Path) -> dict:
    home, repo = root / "h", root / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", repo], check=True)
    kept = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(("POTPIE_", "CONTEXT_ENGINE_"))
    }
    env = {
        **kept,
        "HOME": str(root),
        "CONTEXT_ENGINE_HOME": str(home),
        "CONTEXT_ENGINE_EMBEDDER": "local",
        "POTPIE_TELEMETRY_DISABLED": "1",
        "PATH": os.pathsep.join((str(potpie.parent), os.environ["PATH"])),
    }

    def run(*args: str) -> float:
        start = perf_counter()
        done = subprocess.run(
            [potpie, "--json", *args],
            check=False,
            cwd=repo,
            env=env,
            capture_output=True,
            text=True,
        )
        took = perf_counter() - start
        if done.returncode:
            raise SystemExit(f"{args}: {(done.stdout + done.stderr)[-800:]}")
        return took * 1000

    services = max(50, claims // 20)

    def words(run_number: int) -> str:
        more = (WORDS[run_number * step % len(WORDS)] for step in (7, 3))
        return " ".join((service(run_number % services), *more))

    commands = {
        "status": lambda i: ("status",),
        "search": lambda i: ("search", words(i)),
        "resolve": lambda i: ("resolve", f"fix the {words(i)}"),
        "neighborhood": lambda i: (
            *("graph", "neighborhood", "--entity"),
            f"service:{service(i % services)}",
        ),
        "record": lambda i: (
            *("record", "--type", "preference", "--detail", "policy_kind=style"),
            *("--summary", f"prefer {words(i)} rule {i}"),
        ),
    }

    run("setup", "--repo", ".", "--yes", "--embeddings", "local")
    try:
        file = root / "claims.ndjson"
        with file.open("w") as lines:
            for operation in operations(claims, services):
                lines.write(json.dumps(operation) + "\n")
        bulk = ("graph", "bulk", "apply", "--chunk-size", "500", "--file", str(file))
        found: dict = {"claims": claims, "load_s": round(run(*bulk) / 1000, 1)}
        for name, command in commands.items():
            run(*command(runs))
            found[name] = percentiles([run(*command(i)) for i in range(runs)])
        with ThreadPoolExecutor(8) as pool:
            times = pool.map(lambda i: run(*commands["search"](i)), range(runs * 2))
            found["search, 8 at once"] = percentiles(list(times))
        pid = (home / "daemon.pid").read_text().strip()
        memory = subprocess.run(
            ["ps", "-o", "rss=", "-p", pid], capture_output=True, text=True, check=True
        )
        found["daemon_memory_mb"] = int(memory.stdout) // 1024
        disk = subprocess.run(
            ["du", "-sk", home], capture_output=True, text=True, check=True
        )
        found["disk_mb"] = int(disk.stdout.split()[0]) // 1024
    finally:
        subprocess.run(
            [potpie, "daemon", "stop"],
            check=False,
            cwd=repo,
            env=env,
            capture_output=True,
        )
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("potpie", type=Path)
    parser.add_argument("--claims", type=int, default=10_000)
    parser.add_argument("--runs", type=int, default=60)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="pb-", dir="/tmp") as root:
        found = measure(args.potpie.absolute(), args.claims, args.runs, Path(root))
    print(json.dumps(found))


if __name__ == "__main__":
    main()
