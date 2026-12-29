"""Choose which test.yml jobs a pull request needs from the files it changes.

CI compares the merge base and PR head, including both versions of Rust files.
For local checks, pass paths on stdin, one per line, to inspect the working tree.
A path that no rule names runs everything.
"""

from __future__ import annotations

import argparse
from fnmatch import fnmatchcase
import os
from pathlib import Path
import re
import subprocess
import sys

JOBS = ("rust", "python", "engine", "native", "upgrades", "crashes", "specs", "kani")

# First match. Native means all release targets; upgrades alone need one archive.
RULES = (
    (("docs/*", "assets/*", "tests/docs/*", ".github/ISSUE_TEMPLATE/*"), ()),
    ((".github/workflows/docs-*.yml", ".github/*.md"), ()),
    ((".github/workflows/ledger-image.yml", ".github/workflows/release_sdk.yml"), ()),
    (("spec/*", "scripts/check-specs.sh", "scripts/check-graph-write.sh"), ("specs",)),
    (("scripts/check-kani.sh",), ("kani",)),
    (("scripts/check-upgrade-crashes.py",), ("rust", "crashes", "upgrades")),
    (("scripts/test_upgrades.py",), ("rust", "upgrades")),
    (("sdk/*", "scripts/check-crate-boundaries.py"), ("rust",)),
    (
        (
            ".github/workflows/build_native.yml",
            ".github/workflows/release_native.yml",
            "ui/*",
            "LICENSE",
            "scripts/install.*",
            "scripts/test_install.*",
            "scripts/smoke_native.sh",
        ),
        ("rust", "native"),
    ),
    (("Cargo.toml", "Cargo.lock", ".cargo/*", "rust-toolchain*", "Makefile"), JOBS),
    # `potpie/parsing` builds this crate as a Python module.
    (("crates/potpie-parsing/*", "potpie/parsing/*"), ("rust", "python", "engine")),
    # The Python contract tests start the native programs.
    (
        (
            "crates/potpie-core/src/journal*",
            "crates/potpie-core/src/protocol/*",
            "crates/potpie-store/*",
            "crates/potpie-store-local/*",
        ),
        ("rust", "python", "kani", "specs", "upgrades"),
    ),
    (("crates/potpie-core/*",), ("rust", "python", "kani", "upgrades")),
    (("crates/potpie-store*/*",), ("rust", "python", "specs", "upgrades")),
    (
        (
            "crates/potpie-cli/src/runtime/upgrade*",
            "crates/potpie-cli/src/setup.rs",
            "crates/potpie-cli/tests/homes/*",
        ),
        ("rust", "python", "specs", "upgrades", "crashes"),
    ),
    (
        (
            "crates/potpie-engine/*",
            "crates/potpie-cli/src/runtime/*",
            "crates/potpie-cli/src/daemon/*",
            "crates/potpie-cli/src/client.rs",
        ),
        ("rust", "python", "specs"),
    ),
    (("crates/potpie-cli/templates/*",), ("rust", "python", "native")),
    (
        ("crates/potpie-cli/*", "crates/potpie-integrations/*", "tests/contracts/*"),
        ("rust", "python"),
    ),
    (("potpie/context-engine/*", "pyproject.toml", "uv.lock"), ("python", "engine")),
    (("potpie/*", "tests/*", "services/*", "deploy/*"), ("python",)),
)

# Inspect whole files, not just added lines: an edit inside an existing cfg block
# and removal of the last platform-specific branch both need the native matrix.
PLATFORM = re.compile(
    rb"\bcfg(?:_attr|\s*!)?\s*\([^;{}\]]*\b(?:unix|windows|target_\w+)\b"
    rb"|\b(?:os::(?:windows|unix)|env::consts)\b"
)


def jobs_for(path: str, blobs: tuple[bytes, ...] = ()) -> set[str]:
    if "/" not in path and path.endswith(".md"):
        return set()
    for patterns, jobs in RULES:
        if any(fnmatchcase(path, pattern) for pattern in patterns):
            wanted = set(jobs)
            break
    else:
        return set(JOBS)

    if not path.startswith("crates/"):
        return wanted
    if path.endswith(("/Cargo.toml", "/build.rs")):
        wanted.add("native")
    if not path.endswith(".rs"):
        return wanted

    if blobs:
        sources = [
            subprocess.check_output(["git", "cat-file", "blob", oid])
            for oid in blobs
            if oid.strip(b"0")
        ]
    else:
        sources = [Path(path).read_bytes()] if Path(path).is_file() else []
    for source in sources:
        if PLATFORM.search(source):
            wanted.add("native")
        if b"runtime::upgrade" in source or b"UPG-" in source:
            wanted.add("upgrades")
        if b"kani::" in source or b"cfg(kani)" in source:
            wanted.add("kani")
    return wanted


def jobs_for_diff(base: str, head: str) -> set[str]:
    # --raw -z gives (metadata, path) pairs, even for names containing newlines.
    # With renames disabled we apply the path rules to both the old and new name.
    diff = subprocess.check_output(
        ["git", "diff", "--raw", "--no-abbrev", "--no-renames", "-z", base, head, "--"]
    )
    fields = iter(diff.split(b"\0"))
    wanted = set()
    while metadata := next(fields):
        _, _, before, after, _ = metadata.split()
        path = os.fsdecode(next(fields))
        wanted.update(jobs_for(path, (before, after)))
    return wanted


def main() -> None:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--full", action="store_true", help="run every job")
    mode.add_argument("--diff", nargs=2, metavar=("BASE", "HEAD"))
    args = parser.parse_args()
    if args.full:
        wanted = set(JOBS)
    elif args.diff:
        wanted = jobs_for_diff(*args.diff)
    else:
        paths = (line.rstrip("\n") for line in sys.stdin)
        wanted = {job for path in paths if path for job in jobs_for(path)}
    for job in JOBS:
        print(f"{job}={str(job in wanted).lower()}")


if __name__ == "__main__":
    main()
