"""Upgrade a home written by each published Potpie release to the code under test.

For every final release since 2.0.0, in a fresh home:

1. install that release, with its dependencies frozen at its release date;
2. run ``setup``, record a learning, and leave a graph plan proposed but not
   committed, as a user mid-task would;
3. stop that release's daemon and start the new one, which upgrades the home,
   or, with ``--old-daemon-running``, leave it running for the new release's
   first command to replace (or keep until ``daemon restart`` when compatible
   or the same release), as an in-place upgrade does;
4. check the new release reads the old learning, writes a new one, and stamps
   the home with its format. The plan is not committed: a plan an older release
   proposed may be refused, and proposing it again is the expected recovery.

Usage::

    python -I scripts/test_upgrades.py --new <python of a venv with the new
        potpie> --work <dir> [--backend falkordb|embedded|ladybug]
        [--from 2.0.1 ...] [--old-daemon-running]

With ``--native <folder with potpie and potpie-daemon>`` instead of ``--new``,
the code under test is the native release. There, only ``setup`` upgrades a home,
and everything else refuses until then.

A release's venv is reused when ``<work>/venvs/<version>`` already exists.
Exits non-zero when any step of any upgrade fails.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

FIRST_RELEASE = (2, 0, 0)
# Backends an older release did not offer are skipped for it, not failed.
BACKEND_SINCE = {"falkordb": (2, 0, 0), "embedded": (2, 0, 0), "ladybug": (2, 0, 2)}
TIMEOUT_S = 300
_INCOMPATIBLE_ERROR_CODES = frozenset(
    {"operation_catalog_mismatch", "protocol_version_incompatible"}
)


def _version(text: str) -> tuple[int, ...] | None:
    parts = text.split(".")
    return tuple(map(int, parts)) if all(p.isdigit() for p in parts) else None


def _installed_version(python: Path) -> tuple[int, ...] | None:
    done = subprocess.run(
        [
            str(python),
            "-c",
            "from importlib.metadata import version; print(version('potpie'))",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    match = re.match(r"\d+(?:\.\d+)*", done.stdout.strip())
    return tuple(map(int, match.group().split("."))) if match else None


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
        old_daemon_running: bool = False,
        old_version: tuple[int, ...] | None = None,
        new_version: tuple[int, ...] | None = None,
    ) -> None:
        self.label = label
        self.old_daemon_running = old_daemon_running
        self.old_version = old_version
        self.new_version = new_version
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
        failures = list(self.failures)
        done = self.run(potpie, step, *args, stdin=stdin)
        self.failures = failures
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
    write_with(old, case)
    if case.failures:
        return case.failures
    if case.old_daemon_running:
        # As an in-place upgrade leaves it: the new release's first command
        # finds the old daemon and has to replace it, or say how.
        replace_running_daemon(old, new, case)
    else:
        # Not fatal: 2.0.1's stop sometimes times out after the daemon is gone.
        # A daemon still running makes the new release's start fail instead.
        case.run_quietly(old, "old: daemon stop", "daemon", "stop", stdin="")
        case.run(new, "new: daemon start", "daemon", "start")
    case.check(
        "new: reads old learning",
        "alpha" in case.search(new, "new: search"),
        "(alpha not found)",
    )
    case.run(
        new,
        "new: record",
        "record",
        "--type",
        "fix",
        "--summary",
        "Upgrade marker beta: the new release wrote this",
    )
    found = case.search(new, "new: search again")
    case.check(
        "new: reads both learnings",
        "alpha" in found and "beta" in found,
        "(alpha or beta missing)",
    )
    marker = case.home / "format.json"
    case.check("new: home stamped", marker.exists(), "(no format.json)")
    case.run(new, "new: daemon stop", "daemon", "stop")
    return case.failures


def upgrade_to_native(old: Path, new: Path, case: Upgrade) -> list[str]:
    pot_id, plan_id = write_with(old, case)
    if case.failures or pot_id is None or plan_id is None:
        return case.failures
    reader = old.parent / ("python.exe" if os.name == "nt" else "python")
    setup = ["--json", "setup", "--repo", ".", "--reader", str(reader)]
    setup += ["--agent", "default"]

    def refused(step: str, code: str, *args: str) -> None:
        done = case.run_quietly(new, f"new: {step}", *args, stdin="")
        case.check(
            f"new: {step} is refused",
            done.returncode != 0 and code in done.stdout,
            f"({code} missing: {(done.stdout + done.stderr).strip()[-300:]})",
        )

    if case.old_daemon_running:
        old_pid = _recorded_pid(case.home)
        case.check("old: daemon still running", _alive(old_pid), f"({old_pid})")
        refused("setup with the old daemon", "potpie daemon stop", *setup)
        stopped = case.run_quietly(new, "new: daemon stop", "daemon", "stop", stdin="")
        if stopped.returncode and _is_old_daemon(old_pid):
            # 2.0.0 speaks another protocol. A person ends it.
            _end_process(old_pid)
        deadline = time.monotonic() + 30
        while _alive(old_pid) and time.monotonic() < deadline:
            time.sleep(0.2)
        case.check("new: old daemon stopped", not _alive(old_pid), f"({old_pid})")
    else:
        case.run_quietly(old, "old: daemon stop", "daemon", "stop", stdin="")
        refused("a command before setup", "home_needs_upgrade", *_SEARCH)

    if case.run(new, "new: setup", *setup).returncode:
        return case.failures
    case.check(
        "new: reads old learning",
        "alpha" in case.search(new, "new: search"),
        "(alpha not found)",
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
    case.check("new: home has format 4", marker["format"] == 4, f"({marker})")
    case.run(new, "new: daemon stop", "daemon", "stop")
    refused(
        "a restore that would lose a write",
        "home_has_new_writes",
        "--json",
        "setup",
        "--restore-backup",
    )
    return case.failures


_SEARCH = ("--json", "search", "Upgrade marker")


def replace_running_daemon(old: Path, new: Path, case: Upgrade) -> None:
    """The new release's first command meets the old release's daemon.

    It replaces an incompatible older daemon automatically. One from 2.0.0 it
    cannot stop: it must say so, name the process, and leave that daemon's
    records alone, and after the person ends that process the next command must
    work. A compatible daemon, or an incompatible one from the same or newer
    release, is left alone until ``potpie daemon restart`` replaces it.
    """
    old_pid = _recorded_pid(case.home)
    # Without a live old daemon, a fresh one would read as a replacement.
    case.check(
        "old: daemon still running",
        old_pid is not None and _alive(old_pid),
        f"(recorded pid {old_pid})",
    )
    if old_pid is None or not _alive(old_pid):
        return
    is_legacy = case.label.startswith("2.0.0")
    compatible_before = False
    if not is_legacy:
        before_done = case.run_quietly(
            new,
            "new: daemon status before search",
            "--json",
            "daemon",
            "status",
            stdin="",
        )
        before = case.json_of(before_done)
        before = before.get("result", before)
        if not isinstance(before, dict):
            before = {}
        compatible_before = (
            before_done.returncode == 0
            and bool(before.get("ready"))
            and before.get("compatible") is True
            and before.get("pid") == old_pid
        )
    first = case.run_quietly(
        new, "new: first command", "--json", "search", "Upgrade marker", stdin=""
    )
    if is_legacy:
        said = first.stdout + first.stderr
        named = (
            first.returncode != 0
            and "2.0.0" in said
            and str(old_pid) in said
            and _recorded_pid(case.home) == old_pid
        )
        case.check(
            "new: names the 2.0.0 daemon",
            named,
            f"(exit {first.returncode}: {said.strip()[-300:]})",
        )
        # Only the daemon this case started, and only once it was named: a
        # PID read earlier may belong to another process by now.
        if not named:
            return
        if not _is_old_daemon(old_pid):
            case.failures.append(f"new: 2.0.0 daemon {old_pid} gone before ending it")
            return
        _end_process(old_pid)
        case.run(new, "new: command after ending it", "search", "Upgrade marker")
    elif first.returncode:
        same_or_newer = (
            case.old_version is not None
            and case.new_version is not None
            and case.old_version >= case.new_version
        )
        if same_or_newer and not compatible_before:
            payload = case.json_of(first)
            error = (
                payload.get("error")
                if isinstance(payload.get("error"), dict)
                else payload
            )
            code = error.get("code") if isinstance(error, dict) else None
            detail = error.get("detail") if isinstance(error, dict) else None
            next_action = (
                payload.get("recommended_next_action")
                or (
                    error.get("recommended_next_action")
                    if isinstance(error, dict)
                    else None
                )
                or ""
            )
            guidance = " ".join(str(next_action).split())
            asked = (
                code in _INCOMPATIBLE_ERROR_CODES
                and "potpie daemon restart" in guidance
                and str(old_pid) in guidance
                and isinstance(detail, dict)
                and detail.get("pid") == old_pid
                and _recorded_pid(case.home) == old_pid
                and _alive(old_pid)
            )
            case.check(
                "new: asks to restart same-version daemon",
                asked,
                f"(exit {first.returncode}: {(first.stdout + first.stderr).strip()[-300:]})",
            )
            if not asked:
                return
            case.run(new, "new: daemon restart", "daemon", "restart")
        else:
            case.failures.append(f"new: first command exited {first.returncode}")
            print("    " + (first.stdout + first.stderr).strip()[-1500:], flush=True)
    status = case.json_of(
        case.run(new, "new: daemon status", "--json", "daemon", "status")
    )
    status = status.get("result", status)
    if compatible_before:
        kept = (
            first.returncode == 0
            and bool(status.get("ready"))
            and status.get("compatible") is True
            and status.get("pid") == old_pid
            and _alive(old_pid)
        )
        case.check(
            "new: compatible daemon kept",
            kept,
            f"(exit {first.returncode}, status {status}, old pid {old_pid} alive: {_alive(old_pid)})",
        )
        if not kept:
            return
        case.run(new, "new: daemon restart", "daemon", "restart")
        status = case.json_of(
            case.run(new, "new: daemon status", "--json", "daemon", "status")
        )
        status = status.get("result", status)
    case.check(
        "new: old daemon replaced",
        bool(status.get("ready"))
        and status.get("pid") != old_pid
        and not _alive(old_pid),
        f"(status {status}, old pid {old_pid} alive: {_alive(old_pid)})",
    )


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
    under_test = parser.add_mutually_exclusive_group(required=True)
    under_test.add_argument(
        "--new", type=Path, help="python of a venv with the potpie under test"
    )
    under_test.add_argument(
        "--native", type=Path, help="folder with the native programs under test"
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
            "leave the old release's daemon running, as an in-place upgrade "
            "does, instead of stopping it first"
        ),
    )
    args = parser.parse_args()
    folder = args.native.resolve() if args.native else args.new.parent
    new = folder / ("potpie.exe" if os.name == "nt" else "potpie")
    new_version = _installed_version(args.new) if args.new else None
    run_upgrade = upgrade_to_native if args.native else upgrade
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
            old_version=old_version,
            new_version=new_version,
        )
        failures = run_upgrade(old, new, case)
        if failures:
            failed[label] = failures
    for label, failures in failed.items():
        print(f"FAILED upgrade from {label}: {'; '.join(failures)}")
    print(f"{ran - len(failed)} of {ran} upgrades passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
