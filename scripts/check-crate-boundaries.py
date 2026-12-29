#!/usr/bin/env python3
"""Fail when a Potpie crate depends on a Potpie crate its boundary forbids.

The boundaries come from the Rust port architecture plan, and each crate's
`lib.rs` repeats its own. A test may also link what its crate's tests need.
"""

from __future__ import annotations

import json
import subprocess
import sys

# Normal dependencies each crate may have on other Potpie crates.
ALLOWED = {
    "potpie-parsing": set(),
    "potpie-integrations": {"potpie-core"},
    "potpie-core": set(),
    "potpie-store": {"potpie-core"},
    "potpie-engine": {"potpie-core", "potpie-store"},
    "potpie-store-local": {"potpie-core", "potpie-store"},
    "potpie-store-postgres": {"potpie-core", "potpie-store"},
    "potpie-store-falkordb": {"potpie-core", "potpie-store"},
    "potpie-cli": {
        "potpie-parsing",
        "potpie-integrations",
        "potpie-core",
        "potpie-engine",
        "potpie-store",
        "potpie-store-local",
    },
}

# What tests may link beyond that.
ALLOWED_DEV = {
    "potpie-engine": {"potpie-store-local"},
}

# Features that only tests may turn on.
TEST_ONLY_FEATURES = {"potpie-store": {"test-support"}}


def main() -> int:
    metadata = json.loads(
        subprocess.check_output(
            ["cargo", "metadata", "--format-version", "1", "--no-deps"], text=True
        )
    )
    found = {package["name"]: package for package in metadata["packages"]}
    problems = []
    if set(found) != set(ALLOWED):
        problems.append(
            f"the workspace has {sorted(found)}, and the plan has {sorted(ALLOWED)}"
        )
    for name, package in sorted(found.items()):
        for dependency in package["dependencies"]:
            target = dependency["name"]
            if target not in ALLOWED:
                continue
            kind = dependency["kind"] or "normal"
            allowed = ALLOWED.get(name, set())
            if kind == "dev":
                allowed = allowed | ALLOWED_DEV.get(name, set())
            if kind != "dev" and set(dependency["features"]) & TEST_ONLY_FEATURES.get(
                target, set()
            ):
                problems.append(f"{name} turns on a test feature of {target}")
            if target not in allowed and target != name:
                problems.append(f"{name} has a {kind} dependency on {target}")
    for problem in problems:
        print(f"check-crate-boundaries: {problem}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
