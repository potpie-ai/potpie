"""Pin which test.yml jobs each kind of change runs."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import re

import pytest


pytestmark = pytest.mark.source_contract
SCRIPTS = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("ci_changes", SCRIPTS / "ci_changes.py")
ci_changes = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ci_changes)


def _run(*paths: str, full: bool = False) -> dict:
    result = ci_changes.outputs(list(paths), full=full)
    return {
        "python": result["python"] == "true",
        "engine": result["engine"] == "true",
        "parsing": result["parsing"] == "true",
        "rust": result["rust"] == "true",
        "targets": set(json.loads(result["targets"])),
        "smoke": {
            (leg["target"], leg["python"], leg["profile"])
            for leg in json.loads(result["smoke"])
        },
    }


NONE = {
    "python": False,
    "engine": False,
    "parsing": False,
    "rust": False,
    "targets": set(),
    "smoke": set(),
}
ROOT = {
    "python": True,
    "engine": False,
    "parsing": False,
    "rust": False,
    "targets": {"linux-x86_64", "windows-amd64"},
    "smoke": {("linux-x86_64", "3.13", "base")},
}
ENGINE = {
    "python": True,
    "engine": True,
    "parsing": False,
    "rust": False,
    "targets": {"linux-x86_64", "linux-aarch64", "windows-amd64", "windows-arm64"},
    "smoke": ROOT["smoke"] | {("linux-x86_64", "3.13", "engine")},
}
PULL_REQUEST_SMOKE = ENGINE["smoke"] | {("macos-arm64", "3.13", "base")}
ALL_TARGETS = ENGINE["targets"] | {"macos-arm64", "macos-x86_64"}
DEPS = {
    "python": True,
    "engine": True,
    "parsing": False,
    "rust": False,
    "targets": ALL_TARGETS,
    "smoke": PULL_REQUEST_SMOKE,
}
EVERYTHING = {**DEPS, "parsing": True, "rust": True}
FULL = {
    **EVERYTHING,
    "smoke": PULL_REQUEST_SMOKE
    | {("linux-x86_64", "3.12", "base"), ("linux-x86_64", "3.14", "base")},
}


@pytest.mark.parametrize(
    ("paths", "expected"),
    [
        (["docs/context-graph/index.md", "README.md", "assets/logo.svg"], NONE),
        (["tests/docs/docs-check.mjs", ".github/workflows/docs-check.yml"], NONE),
        ([".github/CONTRIBUTING.md"], NONE),
        (["spec/rust-port/tla/x.tla"], {**NONE, "rust": True}),
        (["tests/contracts/x.json"], {**ROOT, "rust": True}),
        (["crates/potpie-core/src/lib.rs"], EVERYTHING),
        (["Cargo.lock"], EVERYTHING),
        ([".github/workflows/release_potpie_pypi.yml"], NONE),
        (["potpie/cli/main.py", "docs/reference/cli.md"], ROOT),
        (["tests/cli/test_x.py", "services/event-ledger/app.py"], ROOT),
        (["potpie/integrations/src/x.py"], ROOT),
        (["potpie/context-engine/src/x.py", "potpie/cli/main.py"], ENGINE),
        (["potpie/context-engine/README.md"], ENGINE),
        (["uv.lock", "pyproject.toml", "potpie/context-engine/x.py"], DEPS),
        (["potpie/parsing/src/lib.rs"], EVERYTHING),
        ([".github/workflows/test.yml"], EVERYTHING),
        (["scripts/test_suites.py"], EVERYTHING),
        (["docs/index.md", "some/new/dir/file.py"], EVERYTHING),
        ([".pre-commit-config.yaml"], EVERYTHING),
    ],
)
def test_changed_paths_select_only_the_jobs_they_can_affect(paths, expected):
    assert _run(*paths) == expected


def test_full_runs_ignore_the_changed_paths():
    assert _run("docs/index.md", full=True) == FULL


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
