"""Pin which test.yml jobs each kind of change runs."""

from __future__ import annotations

from pathlib import Path
import re
import subprocess
import sys

import pytest

SCRIPTS = Path(__file__).resolve().parents[1]
ALL = {"rust", "python", "engine", "native", "upgrades", "crashes", "specs", "kani"}
RUST = {"rust", "python"}


def _run(*paths: str, args=(), cwd=SCRIPTS.parent) -> set[str]:
    command = [sys.executable, SCRIPTS / "ci_changes.py", *args]
    done = subprocess.run(
        command,
        input="\n".join(paths),
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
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
        (["spec/rust-port/tla/x.tla", "spec/graph-write/GraphWrite.cfg"], {"specs"}),
        (["scripts/check-specs.sh"], {"specs"}),
        (["scripts/check-graph-write.sh"], {"specs"}),
        (["scripts/check-kani.sh"], {"kani"}),
        (["scripts/test_upgrades.py"], {"rust", "upgrades"}),
        (["scripts/check-upgrade-crashes.py"], {"rust", "upgrades", "crashes"}),
        (["sdk/python/src/potpie_sdk/_client.py"], {"rust"}),
        (["ui/src/App.tsx"], {"rust", "native"}),
        (
            ["ui/package-lock.json", "scripts/test_upgrades.py"],
            {"rust", "native", "upgrades"},
        ),
        (["crates/potpie-core/src/lib.rs"], RUST | {"kani", "upgrades"}),
        (["crates/potpie-core/src/journal.rs"], RUST | {"kani", "specs", "upgrades"}),
        (
            ["crates/potpie-core/src/protocol/wire.rs"],
            RUST | {"kani", "specs", "upgrades"},
        ),
        (["crates/potpie-engine/src/coordinator.rs"], RUST | {"specs"}),
        (["crates/potpie-integrations/src/lib.rs"], RUST),
        (["crates/potpie-cli/src/answer.rs"], RUST),
        (
            ["crates/potpie-cli/src/runtime/upgrade/convert.rs"],
            RUST | {"specs", "upgrades", "crashes"},
        ),
        (
            ["crates/potpie-cli/src/runtime/upgrade/read_old_graph.py"],
            RUST | {"specs", "upgrades", "crashes"},
        ),
        (
            ["crates/potpie-store-local/src/vector.rs"],
            RUST | {"kani", "specs", "native", "upgrades"},
        ),
        (
            ["crates/potpie-cli/src/runtime/config.rs"],
            RUST | {"specs", "native", "upgrades"},
        ),
        (["tests/contracts/x.json"], RUST),
        (["potpie/runtime/hosting.py", "docs/reference/cli.md"], {"python"}),
        (["services/event-ledger/src/event_ledger/app.py"], {"python"}),
        (["potpie/context-engine/README.md"], {"python", "engine"}),
        (["uv.lock"], {"python", "engine"}),
        (["crates/potpie-parsing/src/lib.rs"], RUST | {"engine"}),
        (["potpie/parsing/parsing/__init__.py"], RUST | {"engine"}),
        ([".github/workflows/test.yml"], ALL),
        (["scripts/ci_changes.py"], ALL),
        (["crates/future-crate/src/lib.rs"], ALL),
        (["docs/index.md", "some/new/dir/file.py"], ALL),
    ],
)
def test_changed_paths_select_only_the_jobs_they_can_affect(paths, expected):
    assert _run(*paths) == expected


@pytest.mark.parametrize("suffix", ["", "-local", "-postgres", "-falkordb"])
def test_every_store_needs_an_upgrade_archive_not_the_release_matrix(suffix):
    expected = RUST | {"specs", "upgrades"}
    if suffix in {"", "-local"}:
        expected.add("kani")
    assert _run(f"crates/potpie-store{suffix}/src/lib.rs") == expected


@pytest.mark.parametrize(
    "path",
    [
        ".github/workflows/build_native.yml",
        ".github/workflows/release_native.yml",
        "scripts/install.sh",
        "scripts/install.ps1",
        "scripts/test_install.sh",
        "scripts/test_install.ps1",
        "scripts/smoke_native.sh",
        "Cargo.toml",
        "Cargo.lock",
        "Makefile",
        "crates/potpie-parsing/Cargo.toml",
        "crates/potpie-cli/build.rs",
        "crates/potpie-cli/src/model.rs",
        "crates/potpie-cli/templates/routing/POTPIE.md",
    ],
)
def test_packaging_changes_run_all_native_targets(path):
    assert {"rust", "native"} <= _run(path)


@pytest.mark.parametrize(
    ("before", "after", "extra"),
    [
        (
            None,
            '#[cfg_attr(\n  target_arch = "aarch64", allow(dead_code))]',
            {"native"},
        ),
        ("#[cfg(not(unix))] fn x() {}", None, {"native"}),
        ("fn x() { if cfg!(windows) {} }", "fn x() {}", {"native"}),
        ("#[cfg(unix)] fn x() { old() }", "#[cfg(unix)] fn x() { new() }", {"native"}),
        (None, "#[cfg(test)] fn x() { bytes.windows(3); }", set()),
        (None, "#[cfg(kani)] #[kani::proof] fn check() {}", {"kani"}),
    ],
)
def test_diff_inspects_both_versions_of_changed_rust_files(
    tmp_path, before, after, extra
):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=tmp_path, text=True).strip()

    git("init", "-q")
    source = tmp_path / "crates/potpie-cli/src/new\nfile.rs"
    source.parent.mkdir(parents=True)

    def tree(contents):
        if contents is None:
            source.unlink(missing_ok=True)
        else:
            source.write_text(contents, encoding="utf-8")
        git("add", "-A")
        return git("write-tree")

    base, head = tree(before), tree(after)
    assert _run(args=("--diff", base, head), cwd=tmp_path) == RUST | extra


def test_a_missing_diff_is_not_treated_as_no_changes():
    with pytest.raises(subprocess.CalledProcessError):
        _run(args=("--diff", "nonexistent-ref", "HEAD"))


def test_full_runs_ignore_the_changed_paths():
    assert _run("docs/index.md", args=("--full",)) == ALL


def test_workflow_exports_and_uses_every_selector():
    workflow = (SCRIPTS.parent / ".github/workflows/test.yml").read_text(
        encoding="utf-8"
    )
    outputs = set(re.findall(r"steps\.select\.outputs\.(\w+)", workflow))
    assert outputs == ALL | {"full"}
    assert set(re.findall(r"needs\.changes\.outputs\.(\w+)", workflow)) == outputs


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
    gate = workflow.split("\n  ci-ok:\n", 1)[1].split("\n\n", 1)[0]
    assert "if: always()" in gate
    for result in ("failure", "cancelled"):
        assert f"contains(needs.*.result, '{result}')" in gate
