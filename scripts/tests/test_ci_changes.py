"""Pin which test.yml jobs each kind of change runs."""

from __future__ import annotations

from pathlib import Path
import re
import subprocess
import sys

import pytest

SCRIPTS = Path(__file__).resolve().parents[1]
ALL = {"rust", "python", "engine"}


def _run(*paths: str, full: bool = False) -> set[str]:
    command = [sys.executable, SCRIPTS / "ci_changes.py", *(["--full"] if full else [])]
    done = subprocess.run(
        command, input="\n".join(paths), capture_output=True, text=True, check=True
    )
    rows = dict(line.split("=") for line in done.stdout.splitlines())
    assert set(rows) == ALL and set(rows.values()) <= {"true", "false"}
    return {job for job, value in rows.items() if value == "true"}


@pytest.mark.parametrize(
    ("paths", "expected"),
    [
        (["docs/index.md", "README.md", "assets/logo.svg"], set()),
        (["tests/docs/docs-check.mjs", ".github/workflows/docs-check.yml"], set()),
        ([".github/CONTRIBUTING.md", ".github/workflows/release_sdk.yml"], set()),
        (["spec/rust-port/tla/x.tla"], {"rust"}),
        (["sdk/python/src/potpie_sdk/_client.py"], {"rust"}),
        (["ui/src/App.tsx"], {"rust"}),
        (["crates/potpie-core/src/lib.rs"], {"rust", "python"}),
        (["tests/contracts/x.json"], {"rust", "python"}),
        (["potpie/runtime/hosting.py", "docs/reference/cli.md"], {"python"}),
        (["services/event-ledger/src/event_ledger/app.py"], {"python"}),
        (["potpie/context-engine/README.md"], {"python", "engine"}),
        (["uv.lock"], {"python", "engine"}),
        (["crates/potpie-parsing/src/lib.rs"], ALL),
        (["potpie/parsing/parsing/__init__.py"], ALL),
        ([".github/workflows/test.yml"], ALL),
        (["scripts/ci_changes.py"], ALL),
        (["docs/index.md", "some/new/dir/file.py"], ALL),
    ],
)
def test_changed_paths_select_only_the_jobs_they_can_affect(paths, expected):
    assert _run(*paths) == expected


def test_full_runs_ignore_the_changed_paths():
    assert _run("docs/index.md", full=True) == ALL


def test_ci_ok_needs_every_job_in_test_workflow():
    workflow = (SCRIPTS.parent / ".github/workflows/test.yml").read_text(
        encoding="utf-8"
    )
    jobs = set(re.findall(r"^  ([\w-]+):\n", workflow.split("\njobs:\n", 1)[1], re.M))
    ci_ok = re.search(
        r"^  ci-ok:\n(?:    .*\n)*?    needs: \[([^\]]*)\]", workflow, re.M
    )
    needs = {name.strip() for name in ci_ok.group(1).split(",")}
    assert needs == jobs - {"ci-ok", "report-branch-failure"}
