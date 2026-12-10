"""Measure what one ``potpie`` invocation costs against a running local daemon.

Each command runs as its own process, the way an agent harness runs it, in a
throwaway home with a detached daemon and an empty pot. The report gives the
median wall time and the peak resident memory of the CLI process per command,
and the resident memory of the idle daemon.

    uv run python scripts/benchmark_cli.py --runs 15
    uv run python scripts/benchmark_cli.py --json > after.json
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import resource
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

#: The commands an agent or a person runs most, by label. ``{run}`` becomes the
#: run number, so each ``record`` writes a new record instead of a duplicate.
COMMANDS: dict[str, tuple[str, ...]] = {
    "version": ("--version",),
    "help": ("--help",),
    "code help": ("code", "--help"),
    "daemon status": ("--json", "daemon", "status"),
    "search": ("--json", "search", "retry policy"),
    "resolve": ("--json", "resolve", "fix the retry policy"),
    "record": (
        "--json",
        "record",
        "--type",
        "preference",
        "--summary",
        "prefer tabs in makefiles, rule {run}",
        "--detail",
        "policy_kind=style",
    ),
    "graph catalog": ("--json", "graph", "catalog"),
    "status": ("--json", "status"),
    "pot list": ("--json", "pot", "list"),
}


#: ``ru_maxrss`` is in bytes on macOS and KiB on Linux.
RSS_UNITS_PER_MIB = 1024**2 if sys.platform == "darwin" else 1024


def run_once(command: list[str], env: dict[str, str], cwd: Path) -> tuple[float, int]:
    """``(wall seconds, peak RSS in KiB)`` of one finished child process."""
    started = perf_counter()
    child = subprocess.Popen(  # noqa: S603 - the benchmark's own command line
        command,
        env=env,
        cwd=cwd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    _pid, status, usage = os.wait4(child.pid, 0)
    elapsed = perf_counter() - started
    child.returncode = os.waitstatus_to_exitcode(status)
    if child.returncode != 0:
        # A command that fails early would report a time nobody should trust.
        raise SystemExit(f"{' '.join(command)} exited {child.returncode}")
    return elapsed, usage.ru_maxrss


def resident_kib(pid: int) -> int | None:
    try:
        status = Path(f"/proc/{pid}/status").read_text()
    except OSError:
        return None
    for line in status.splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1])
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=int, default=11)
    parser.add_argument("--json", action="store_true", help="Print JSON only.")
    arguments = parser.parse_args()

    potpie = [sys.executable, "-m", "potpie.cli.main"]
    with TemporaryDirectory(prefix="potpie-bench-") as scratch:
        root = Path(scratch)
        repo = root / "repo"
        repo.mkdir()
        env = {
            **os.environ,
            "CONTEXT_ENGINE_HOME": str(root / "home"),
            "HOME": str(root / "user"),
            "NO_COLOR": "1",
        }
        env.pop("CONTEXT_ENGINE_HOST_MODE", None)
        (root / "user").mkdir()
        report: dict[str, object] = {}
        commands: dict[str, dict[str, float]] = {}
        # From setup on, a daemon may be running; stop it on any failure
        # before the temporary home is removed.
        try:
            setup_started = perf_counter()
            subprocess.run(  # noqa: S603
                [*potpie, "--json", "setup", "--yes", "--embeddings", "none"],
                env=env,
                cwd=repo,
                check=False,
                capture_output=True,
            )
            report["setup_seconds"] = round(perf_counter() - setup_started, 3)
            status = subprocess.run(  # noqa: S603
                [*potpie, "--json", "daemon", "status"],
                env=env,
                cwd=repo,
                check=True,
                capture_output=True,
                text=True,
            )
            daemon_pid = int(json.loads(status.stdout)["pid"])
            for label, template in COMMANDS.items():
                # Run 0 warms the page cache and is not counted.
                samples = [
                    run_once(
                        [*potpie, *(part.format(run=run) for part in template)],
                        env,
                        repo,
                    )
                    for run in range(arguments.runs + 1)
                ][1:]
                commands[label] = {
                    "median_ms": round(median(wall for wall, _rss in samples) * 1000),
                    "min_ms": round(min(wall for wall, _rss in samples) * 1000),
                    "peak_rss_mib": round(
                        median(rss for _wall, rss in samples) / RSS_UNITS_PER_MIB, 1
                    ),
                }
            report["commands"] = commands
            daemon_kib = resident_kib(daemon_pid)
            report["daemon_rss_mib"] = (
                round(daemon_kib / 1024, 1) if daemon_kib is not None else None
            )
        finally:
            subprocess.run(  # noqa: S603
                [*potpie, "daemon", "stop"],
                env=env,
                cwd=repo,
                check=False,
                capture_output=True,
            )

    if arguments.json:
        print(json.dumps(report, indent=2))
        return
    print(f"{'command':<16}{'median':>10}{'min':>10}{'peak RSS':>12}")
    for label, row in commands.items():
        print(
            f"{label:<16}{row['median_ms']:>8} ms{row['min_ms']:>7} ms"
            f"{row['peak_rss_mib']:>8} MiB"
        )
    print(f"setup (first run, starts the daemon): {report['setup_seconds']} s")
    daemon_rss = report["daemon_rss_mib"]
    print(
        f"daemon RSS: {daemon_rss} MiB"
        if daemon_rss is not None
        else "daemon RSS: unavailable"
    )


if __name__ == "__main__":
    # ``resource`` keeps the child accounting on POSIX; the benchmark has no
    # Windows equivalent of ``wait4``.
    if not hasattr(resource, "getrusage") or not hasattr(os, "wait4"):
        raise SystemExit("this benchmark needs a POSIX host")
    main()
