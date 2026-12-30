"""Upgrade a home written by each published Potpie release to the native one.

For every Python release since 2.0.0, in a fresh home:

1. install that release, with its dependencies frozen at its release date;
2. run ``setup``, record a learning, and leave a graph plan proposed but not
   committed, as a user mid-task would;
3. stop that release's daemon, or, with ``--old-daemon-running``, let the native
   ``daemon stop`` do it;
4. check that every native command except ``setup`` refuses the home, and that
   ``setup`` upgrades it, and keeps the backup because of a file that no upgrade
   can read;
5. put the backup back, let the old release read and write again, upgrade a copy
   without that file, whose backup is then deleted, and upgrade the home once
   more;
6. check that the native release reads the old learning, writes a new one, and
   refuses the old plan and a restore that would lose the new write;
7. check that a damaged backup, a lost catalog and a lost ``format.json`` stop
   it before it changes anything.

Usage::

    python -I scripts/test_upgrades.py --native <folder with the programs>
        --work <dir> [--backend falkordb|embedded|ladybug]
        [--from 2.0.1 ...] [--old-daemon-running]

A release's venv is reused when ``<work>/venvs/<version>`` already exists.
Exits non-zero when any step of any upgrade fails.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path

FIRST_RELEASE = (2, 0, 0)
# Backends an older release did not offer are skipped for it, not failed.
BACKEND_SINCE = {"falkordb": (2, 0, 0), "embedded": (2, 0, 0), "ladybug": (2, 0, 2)}
TIMEOUT_S = 300


def _version(text: str) -> tuple[int, ...] | None:
    parts = text.split(".")
    return tuple(map(int, parts)) if all(p.isdigit() for p in parts) else None


def published_releases() -> dict[str, str]:
    """Final releases since 2.0.0, each with the day after its upload."""
    with urllib.request.urlopen("https://pypi.org/pypi/potpie/json", timeout=60) as r:
        releases = json.load(r)["releases"]
    found = {}
    for text, files in releases.items():
        version = _version(text)
        if version is None or version < FIRST_RELEASE or not files:
            continue
        uploaded = min(dt.datetime.fromisoformat(f["upload_time"]) for f in files)
        found[text] = (uploaded + dt.timedelta(days=1)).date().isoformat()
    return dict(sorted(found.items(), key=lambda item: _version(item[0])))


def install(version: str, frozen_at: str, venvs: Path, backend: str | None) -> Path:
    # Linux installs leave Ladybug out; a user picking it adds the engine's
    # extra, which pins the Ladybug storage version that release reads.
    ladybug = backend == "ladybug"
    extras = ["potpie-context-engine[ladybug]"] if ladybug else []
    venv = venvs / (f"{version}-ladybug" if ladybug else version)
    potpie = venv / ("Scripts/potpie.exe" if os.name == "nt" else "bin/potpie")
    if potpie.exists():
        return potpie
    subprocess.run(["uv", "venv", "-q", "--python", sys.executable, venv], check=True)
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "-q",
            # As a user gets it: not with this repository's dependency overrides.
            "--no-config",
            "--python",
            venv,
            "--exclude-newer",
            frozen_at,
            # Older releases pull in torch; the CUDA build alone is gigabytes.
            "--torch-backend",
            "cpu",
            f"potpie=={version}",
            *extras,
        ],
        check=True,
    )
    return potpie


class Upgrade:
    def __init__(
        self,
        label: str,
        work: Path,
        backend: str | None,
        *,
        old_daemon_running: bool,
    ) -> None:
        self.label = label
        self.old_daemon_running = old_daemon_running
        root = work / "homes" / (label + ("-running" if old_daemon_running else ""))
        shutil.rmtree(root, ignore_errors=True)
        self.repo = root / "repo"
        self.home = root / "user" / ".potpie"
        self.repo.mkdir(parents=True)
        self.home.parent.mkdir(parents=True)
        self.env = {
            **os.environ,
            "HOME": str(self.home.parent),
            "USERPROFILE": str(self.home.parent),
            "CONTEXT_ENGINE_HOME": str(self.home),
            "CONTEXT_ENGINE_EMBEDDER": "local",
        }
        self.backend = backend
        self.failures: list[str] = []
        git = ["git", "-C", str(self.repo)]
        subprocess.run([*git, "init", "-q"], check=True)
        (self.repo / "README.md").write_text("# widget\n", encoding="utf-8")
        subprocess.run([*git, "add", "."], check=True)
        subprocess.run(
            [
                *git,
                "-c",
                "user.name=ci",
                "-c",
                "user.email=ci@example.com",
                "commit",
                "-qm",
                "init",
            ],
            check=True,
        )

    def run(self, potpie: Path, step: str, *args: str, stdin: str | None = None):
        # Setup checks that this release's potpie is on PATH, as an install puts it.
        path = os.pathsep.join((str(potpie.parent), os.environ.get("PATH", "")))
        done = subprocess.run(
            [str(potpie), *args],
            cwd=self.repo,
            env={**self.env, "PATH": path},
            input=stdin,
            capture_output=True,
            text=True,
            timeout=TIMEOUT_S,
        )
        print(f"[{self.label}] {step}: exit {done.returncode}", flush=True)
        if done.returncode:
            tail = (done.stdout + done.stderr).strip().splitlines()[-15:]
            self.failures.append(f"{step} exited {done.returncode}")
            print("    " + "\n    ".join(tail), flush=True)
        return done

    def run_quietly(self, potpie: Path, step: str, *args: str, stdin: str):
        """Run a step whose failure the caller handles."""
        before = len(self.failures)
        done = self.run(potpie, step, *args, stdin=stdin)
        # In place, because a caller can hold the list already.
        del self.failures[before:]
        return done

    def check(self, step: str, ok: bool, detail: str = "") -> None:
        print(
            f"[{self.label}] {step}: {'ok' if ok else 'FAILED ' + detail}", flush=True
        )
        if not ok:
            self.failures.append(f"{step} {detail}".strip())

    def json_of(self, done) -> dict:
        try:
            parsed = json.loads(done.stdout)
        except ValueError:
            return {}
        return parsed if isinstance(parsed, dict) else {}

    def search(self, potpie: Path, step: str) -> str:
        done = self.run(
            potpie,
            step,
            *_SEARCH,
            "--include",
            "prior_bugs",
        )
        return done.stdout


def write_with(old: Path, case: Upgrade) -> tuple[str | None, str | None]:
    """Use the old release, and return its pot and a plan that stays open."""
    setup = ["setup", "--repo", ".", "--yes", "--embeddings", "local"]
    if case.backend:
        setup += ["--backend", case.backend]
    case.run_quietly(old, "old: telemetry off", "telemetry", "disable", stdin="")
    if case.run(old, "old: setup", *setup).returncode:
        return None, None
    case.run(
        old,
        "old: record",
        "record",
        "--type",
        "fix",
        "--summary",
        "Upgrade marker alpha: the old release wrote this",
    )
    pots = case.json_of(case.run(old, "old: pot list", "--json", "pot", "list"))
    pot_id = next(
        (p.get("id") or p.get("pot_id") for p in _rows(pots) if p.get("active")),
        None,
    )
    plan_id = None
    if pot_id:
        # 2.0.2 takes the pot from --pot only; earlier releases from the body.
        for body in (_mutation(None), _mutation(pot_id)):
            proposed = case.json_of(
                case.run_quietly(
                    old,
                    "old: graph propose",
                    "--json",
                    "graph",
                    "propose",
                    "--pot",
                    pot_id,
                    "--ttl",
                    "2d",
                    stdin=json.dumps(body),
                )
            )
            if plan_id := _find(proposed, "plan_id"):
                break
    case.check("old: plan proposed", plan_id is not None, "(no plan id)")
    return pot_id, plan_id


def upgrade(old: Path, new: Path, case: Upgrade) -> list[str]:
    pot_id, plan_id = write_with(old, case)
    if case.failures or pot_id is None or plan_id is None:
        return case.failures
    reader = old.parent / ("python.exe" if os.name == "nt" else "python")
    setup = ["--json", "setup", "--repo", ".", "--reader", str(reader)]
    setup += ["--agent", "default"]

    def refused(step: str, code: str, *args: str) -> None:
        _refused(new, case, step, code, *args)

    if case.old_daemon_running:
        old_pid = _recorded_pid(case.home)
        case.check("old: daemon still running", _alive(old_pid), f"({old_pid})")
        refused("setup with the old daemon", "potpie daemon stop", *setup)
        _stop_daemon(new, case)
        case.check("new: old daemon stopped", not _alive(old_pid), f"({old_pid})")
    else:
        case.run_quietly(old, "old: daemon stop", "daemon", "stop", stdin="")
        refused("a command before setup", "home_needs_upgrade", *_SEARCH)

    # Nobody can convert it, so it is only in the backup and keeps it.
    own = case.home / "context_graph" / _OWN_NOTES
    own.parent.mkdir(exist_ok=True)
    own.write_text("written by hand\n", encoding="utf-8")
    done = case.run(new, "new: setup", *setup)
    if done.returncode:
        return case.failures
    case.check("new: setup names what only the backup has", own.name in done.stdout)
    if go_back(old, new, case) or upgrade_copy(new, case, setup):
        return case.failures
    if case.run(new, "new: setup again", *setup).returncode:
        return case.failures
    kept = case.search(new, "new: search")
    case.check(
        "new: reads what the old release wrote",
        "alpha" in kept and "gamma" in kept,
        "(alpha or gamma missing)",
    )
    commit = ["--json", "graph", "commit", plan_id, "--pot", pot_id]
    refused("the old plan", "conflict", *commit)
    beta = "Upgrade marker beta: the new release wrote this"
    case.run(new, "new: record", "record", "--type", "fix", "--summary", beta)
    found = case.search(new, "new: search again")
    case.check(
        "new: reads both learnings",
        "alpha" in found and "beta" in found,
        "(alpha or beta missing)",
    )
    marker = json.loads((case.home / "format.json").read_text(encoding="utf-8"))
    case.check("new: home has format 5", marker["format"] == 5, f"({marker})")
    case.run(new, "new: daemon stop", "daemon", "stop")
    refused("a restore that would lose a write", "home_has_new_writes", *_RESTORE)
    with _hidden(case.home / "pots.json"):
        refused("a restore without the catalog", "catalog_incomplete", *_RESTORE)
    with _hidden(case.home / "format.json"):
        refused("setup without the marker", "is lost or older than its data", *setup)
    found = case.search(new, "new: search after the refusals")
    case.check("new: still has both", "alpha" in found and "beta" in found, "(lost)")
    return case.failures


def _stop_daemon(new: Path, case: Upgrade) -> None:
    """Stop the daemon of the home that ``case`` uses, and wait for it to go."""
    pid = _recorded_pid(Path(case.env["CONTEXT_ENGINE_HOME"]))
    stopped = case.run_quietly(new, "new: daemon stop", "daemon", "stop", stdin="")
    if stopped.returncode and _is_old_daemon(pid):
        # 2.0.0 speaks another protocol. A person ends it.
        _end_process(pid)
    deadline = time.monotonic() + 30
    while _alive(pid) and time.monotonic() < deadline:
        time.sleep(0.2)


def _refused(new: Path, case: Upgrade, step: str, code: str, *args: str) -> None:
    done = case.run_quietly(new, f"new: {step}", *args, stdin="")
    case.check(
        f"new: {step} is refused",
        done.returncode != 0 and code in done.stdout,
        f"({code} missing: {(done.stdout + done.stderr).strip()[-300:]})",
    )


@contextlib.contextmanager
def _hidden(path: Path) -> Iterator[None]:
    """Takes a file away, and puts it back over what is there then."""
    aside = path.with_name(path.name + ".aside")
    path.rename(aside)
    try:
        yield
    finally:
        aside.replace(path)


def upgrade_copy(new: Path, case: Upgrade, setup: list[str]) -> list[str]:
    """Upgrade a copy that has nothing of its own, whose backup then goes."""
    copy = case.home.with_name("copy")
    env = case.env
    case.env = {**env, "CONTEXT_ENGINE_HOME": str(copy)}
    try:
        _copy_home(case.home, copy)
        server = _graph_server_pid(case.home)
        if _alive(server):
            # 2.0.0 leaves it behind, and only it has the last writes.
            _refused(new, case, "a copy without them", "is a copy of it", *setup)
            case.check("new: the graph server still runs", _alive(server))
            _end_process(server)
            _copy_home(case.home, copy)
        graph = copy / "context_graph" / "falkordb.db"
        if case.backend in (None, "falkordb") and graph.exists():
            reader = setup[setup.index("--reader") + 1]
            subprocess.run([reader, "-I", "-c", _ADD_NODE, graph], check=True)
            done = case.run(new, "new: setup of a graph with a node of its own", *setup)
            case.check("new: setup names that node", "(OwnNote)" in done.stdout)
            case.check("new: its backup stays", (copy / "backups").exists())
            _stop_daemon(new, case)
            _copy_home(case.home, copy)
        if case.run(new, "new: setup of a copy", *setup).returncode:
            return case.failures
        case.check("new: the copy has no backup", not (copy / "backups").exists())
        found = case.search(new, "new: search in the copy")
        case.check(
            "new: the copy has both learnings",
            "alpha" in found and "gamma" in found,
            "(alpha or gamma missing)",
        )
        case.run_quietly(new, "new: daemon stop", "daemon", "stop", stdin="")
        _refused(new, case, "a restore without a backup", "no_backup", *_RESTORE)
    finally:
        _stop_daemon(new, case)
        case.env = env
        shutil.rmtree(copy, ignore_errors=True)
    return case.failures


def _copy_home(home: Path, copy: Path) -> None:
    shutil.rmtree(copy, ignore_errors=True)
    shutil.copytree(home, copy, symlinks=True, ignore=_not_copied)


def _not_copied(folder: str, names: list[str]) -> set[str]:
    """Sockets, which nobody can copy, and what only a backup would have."""
    own = {"backups", _OWN_NOTES}
    return {one for one in names if one in own or (Path(folder) / one).is_socket()}


def _graph_server_pid(home: Path) -> int | None:
    settings = home / "context_graph" / "falkordb.db.settings"
    try:
        pid_file = json.loads(settings.read_text(encoding="utf-8"))["pidfile"]
        return int(Path(pid_file).read_text(encoding="utf-8").strip())
    except (OSError, ValueError, KeyError):
        return None


def go_back(old: Path, new: Path, case: Upgrade) -> list[str]:
    """Undo the upgrade, and use the old release as if it never happened."""
    case.run_quietly(new, "new: daemon stop", "daemon", "stop", stdin="")
    backup = [one for one in (case.home / "backups").rglob("*") if one.is_file()]
    with _hidden(max(backup, key=lambda one: one.stat().st_size)):
        _refused(new, case, "a restore from half a backup", "backup_damaged", *_RESTORE)
    case.run(new, "new: restore", *_RESTORE)
    if case.backend:
        # 2.0.0 to 2.0.2 forget the backend of `setup` when their daemon stops.
        case.env["CONTEXT_ENGINE_BACKEND"] = case.backend
    # They also do not start a daemon for a command.
    case.run_quietly(old, "old again: daemon start", "daemon", "start", stdin="")
    case.check(
        "old again: reads its learning",
        "alpha" in case.search(old, "old again: search"),
        "(alpha not found)",
    )
    gamma = "Upgrade marker gamma: the old release wrote this after going back"
    case.run(old, "old again: record", "record", "--type", "fix", "--summary", gamma)
    case.run_quietly(old, "old again: daemon stop", "daemon", "stop", stdin="")
    case.env.pop("CONTEXT_ENGINE_BACKEND", None)
    return case.failures


_OWN_NOTES = "own-notes.txt"
# A node of a kind that no release writes.
_ADD_NODE = """
import os, sys
from redislite.falkordb_client import FalkorDB
path = sys.argv[1]
log = os.path.isdir(os.path.join(os.path.dirname(path), "appendonlydir"))
database = FalkorDB(path, serverconfig={"appendonly": "yes"} if log else {})
name = database.client.execute_command("GRAPH.LIST")[0]
name = name.decode() if isinstance(name, bytes) else name
database.select_graph(name).query("CREATE (:OwnNote {text: 'by hand'})")
database.client.shutdown(save=True)
"""
_RESTORE = ("--json", "setup", "--restore-backup")
_SEARCH = ("--json", "search", "Upgrade marker")


def _recorded_pid(home: Path) -> int | None:
    try:
        return int((home / "daemon.pid").read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def _alive(pid: int | None) -> bool:
    if pid is None:
        return False
    if os.name == "nt":
        found = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
            capture_output=True,
            text=True,
            check=False,
        )
        return str(pid) in found.stdout
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # A zombie of ours would read as alive; the daemon is not our child.
    return True


def _is_old_daemon(pid: int | None) -> bool:
    """Whether ``pid`` is still a 2.0.0 daemon, by its command line."""
    if pid is None or not _alive(pid):
        return False
    if os.name == "nt":
        found = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                f"(Get-CimInstance Win32_Process -Filter 'ProcessId={pid}').CommandLine",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    else:
        found = subprocess.run(
            ["ps", "-o", "command=", "-p", str(pid)],
            capture_output=True,
            text=True,
            check=False,
        )
    return "host.daemon_main" in found.stdout


def _end_process(pid: int | None) -> None:
    """End a process as a person would, then wait for it to go."""
    if pid is None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], check=False)
    else:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            return
    deadline = time.monotonic() + 60
    while _alive(pid) and time.monotonic() < deadline:
        time.sleep(0.2)


def _rows(payload: dict) -> list[dict]:
    result = payload.get("result", payload)
    rows = result.get("pots", result) if isinstance(result, dict) else result
    return [r for r in rows if isinstance(r, dict)] if isinstance(rows, list) else []


def _find(payload, key: str):
    if isinstance(payload, dict):
        if isinstance(payload.get(key), str):
            return payload[key]
        values = payload.values()
    elif isinstance(payload, list):
        values = payload
    else:
        return None
    for value in values:
        if (found := _find(value, key)) is not None:
            return found
    return None


def _mutation(pot_id: str | None) -> dict:
    repo = {"key": "repo:github.com/acme/widget", "type": "Repository"}
    evidence = [
        {"source_ref": "repo:acme/widget#README", "authority": "repository_metadata"}
    ]
    return {
        **({"pot_id": pot_id} if pot_id else {}),
        "idempotency_key": "upgrade-test:acme/widget:v1",
        "created_by": {"surface": "cli", "harness": "ci"},
        "operations": [
            {
                "op": "upsert_entity",
                "subject": {
                    **repo,
                    "name": "widget",
                    "summary": "Upgrade marker plan",
                    "description": "Upgrade marker plan",
                },
            },
            {
                "op": "assert_claim",
                "subject": repo,
                "predicate": "PROVIDES",
                "object": {
                    "key": "feature:checkout",
                    "type": "Feature",
                    "name": "checkout",
                    "summary": "Upgrade marker plan",
                    "description": "Upgrade marker plan",
                },
                "truth": "source_observation",
                "confidence": 0.9,
                "description": "Upgrade marker plan",
                "evidence": evidence,
            },
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--native",
        type=Path,
        required=True,
        help="folder with the native programs under test",
    )
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--backend", choices=sorted(BACKEND_SINCE))
    parser.add_argument(
        "--from",
        dest="versions",
        nargs="*",
        help="releases to upgrade from (default: all since 2.0.0)",
    )
    parser.add_argument(
        "--old-daemon-running",
        action="store_true",
        help=(
            "leave the old release's daemon running for the native release to "
            "stop, instead of stopping it first"
        ),
    )
    args = parser.parse_args()
    name = "potpie.exe" if os.name == "nt" else "potpie"
    new = args.native.resolve() / name
    releases = published_releases()
    versions = args.versions or list(releases)
    since = BACKEND_SINCE.get(args.backend or "falkordb", FIRST_RELEASE)
    failed: dict[str, list[str]] = {}
    ran = 0
    for version in versions:
        old_version = _version(version)
        if old_version is None or old_version < since:
            print(f"[{version}] skipped: no {args.backend} backend", flush=True)
            continue
        ran += 1
        old = install(version, releases[version], args.work / "venvs", args.backend)
        label = f"{version}-{args.backend or 'default'}"
        case = Upgrade(
            label,
            args.work,
            args.backend,
            old_daemon_running=args.old_daemon_running,
        )
        try:
            failures = upgrade(old, new, case)
        finally:
            _stop_daemon(new, case)
        if failures:
            failed[label] = failures
    for label, failures in failed.items():
        print(f"FAILED upgrade from {label}: {'; '.join(failures)}")
    print(f"{ran - len(failed)} of {ran} upgrades passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
