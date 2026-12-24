"""Choose which test.yml jobs a pull request needs from the files it changes.

Reads changed paths from stdin, one per line, and prints GitHub Actions
outputs. A path that no rule names runs everything.
"""

from __future__ import annotations

import argparse
from fnmatch import fnmatchcase
import sys

JOBS = ("rust", "python", "engine")

#: The first rule that names a path decides.
RULES = (
    (("docs/*", "assets/*", "tests/docs/*", ".github/ISSUE_TEMPLATE/*"), ()),
    ((".github/workflows/docs-*.yml", ".github/*.md"), ()),
    ((".github/workflows/ledger-image.yml", ".github/workflows/release_*.yml"), ()),
    (("spec/*", "sdk/*", "ui/*"), ("rust",)),
    (("scripts/*.sh", "scripts/install.ps1", "scripts/test_upgrades.py"), ("rust",)),
    # `potpie/parsing` builds this crate as a Python module.
    (("crates/potpie-parsing/*",), JOBS),
    # The Python contract tests start the native programs.
    (("crates/*", "Cargo.toml", "Cargo.lock"), ("rust", "python")),
    (("tests/contracts/*",), ("rust", "python")),
    (("potpie/context-engine/*", "pyproject.toml", "uv.lock"), ("python", "engine")),
    (("potpie/parsing/*",), JOBS),
    (("potpie/*", "tests/*", "services/*", "deploy/*"), ("python",)),
)


def jobs_for(path: str) -> tuple[str, ...]:
    if "/" not in path and path.endswith(".md"):
        return ()
    for patterns, jobs in RULES:
        if any(fnmatchcase(path, pattern) for pattern in patterns):
            return jobs
    return JOBS


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="run every job")
    args = parser.parse_args()
    paths = [line.strip() for line in sys.stdin if line.strip()]
    wanted = JOBS if args.full else {job for path in paths for job in jobs_for(path)}
    for job in JOBS:
        print(f"{job}={str(job in wanted).lower()}")


if __name__ == "__main__":
    main()
