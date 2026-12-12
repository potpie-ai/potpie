"""Choose which test.yml jobs a pull request needs from the files it changes.

Reads changed paths from stdin, one per line, and prints GitHub Actions
outputs. Any path that no rule names runs everything.
"""

from __future__ import annotations

import argparse
from fnmatch import fnmatchcase
import json
import sys

DOCS, TOOLING, ROOT, ENGINE, DEPS, EVERYTHING = range(6)

RULES = (
    (
        DOCS,
        ("docs/*", "assets/*", "spec/*", "tests/docs/*", ".github/ISSUE_TEMPLATE/*"),
    ),
    (DOCS, (".github/workflows/docs-*.yml", ".github/*.md")),
    (
        TOOLING,
        (
            ".github/workflows/release_potpie_pypi.yml",
            ".github/workflows/ledger-image.yml",
            "scripts/context_engine_lab.py",
        ),
    ),
    (ENGINE, ("potpie/context-engine/*",)),
    (EVERYTHING, ("potpie/parsing/*",)),
    (ROOT, ("potpie/*", "tests/*", "services/*")),
    (DEPS, ("pyproject.toml", "uv.lock")),
)

ALL_TARGETS = (
    "linux-x86_64",
    "linux-aarch64",
    "windows-amd64",
    "windows-arm64",
    "macos-arm64",
    "macos-x86_64",
)
ENGINE_TARGETS = ("linux-x86_64", "linux-aarch64", "windows-amd64", "windows-arm64")
ROOT_TARGETS = ("linux-x86_64", "windows-amd64")

LINUX_BASE = {"runner": "ubuntu-latest", "target": "linux-x86_64", "profile": "base"}
WINDOWS_BASE = {
    "runner": "windows-latest",
    "target": "windows-amd64",
    "python": "3.13",
    "profile": "base",
}
ENGINE_SMOKE = {**LINUX_BASE, "python": "3.13", "profile": "engine"}
ROOT_SMOKE = ({**LINUX_BASE, "python": "3.13"}, WINDOWS_BASE)
ALL_SMOKE = (
    {**LINUX_BASE, "python": "3.12"},
    {**LINUX_BASE, "python": "3.13"},
    {**LINUX_BASE, "python": "3.14"},
    WINDOWS_BASE,
    {
        "runner": "macos-latest",
        "target": "macos-arm64",
        "python": "3.13",
        "profile": "base",
    },
    ENGINE_SMOKE,
)


def level(path: str) -> int:
    if "/" not in path and path.endswith(".md"):
        return DOCS
    for rule_level, patterns in RULES:
        if any(fnmatchcase(path, pattern) for pattern in patterns):
            return rule_level
    return EVERYTHING


def outputs(paths: list[str], *, full: bool) -> dict[str, str]:
    scope = EVERYTHING if full else max(map(level, paths), default=DOCS)
    if scope >= DEPS:
        targets, smoke = ALL_TARGETS, ALL_SMOKE
    elif scope == ENGINE:
        targets, smoke = ENGINE_TARGETS, (*ROOT_SMOKE, ENGINE_SMOKE)
    elif scope == ROOT:
        targets, smoke = ROOT_TARGETS, ROOT_SMOKE
    else:
        targets, smoke = (), ()
    flags = {
        "python": scope >= ROOT,
        "engine": scope >= ENGINE,
        "parsing": scope == EVERYTHING,
    }
    return {
        **{name: str(value).lower() for name, value in flags.items()},
        "targets": json.dumps(list(targets)),
        "smoke": json.dumps(list(smoke)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="run every job")
    args = parser.parse_args()
    paths = [line.strip() for line in sys.stdin if line.strip()]
    for name, value in outputs(paths, full=args.full).items():
        print(f"{name}={value}")


if __name__ == "__main__":
    main()
