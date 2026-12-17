"""Fail when an install reaches PyTorch, unwanted CUDA, or grows past its budget.

Resolves the base install and the embedding extras for every supported target
with ``uv pip compile`` and checks what each one would download. The resolver
runs on Linux, so one job covers macOS and Windows too. Pass built wheels to
check what PyPI users get; the default resolves the checkout's sources.

The embeddings extra once pulled 3.1 GB of CUDA wheels on Linux through
PyTorch, and nothing in the repository noticed. Every rule below names one way
that can happen again.

usage: check_install_footprint.py [--root PATH] [--engine PATH] [--parsing PATH]
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import tomllib

ROOT = Path(__file__).resolve().parents[1]

PYTHON = "3.13"
#: Target -> (uv platform, wheel platform tag prefix, architectures it accepts).
TARGETS = {
    "linux-x86_64": ("x86_64-manylinux_2_34", "manylinux", ("x86_64",)),
    "linux-aarch64": ("aarch64-manylinux_2_34", "manylinux", ("aarch64",)),
    "macos-arm64": ("aarch64-apple-darwin", "macosx", ("arm64", "universal2")),
    "windows-amd64": ("x86_64-pc-windows-msvc", "win", ("amd64",)),
    "windows-arm64": ("aarch64-pc-windows-msvc", "win", ("arm64",)),
}
#: The NVIDIA targets where embeddings-gpu installs CUDA.
GPU_TARGETS = {"linux-x86_64", "linux-aarch64", "windows-amd64"}

#: Wheel download budget in MB on the largest target, Python 3.13. Measured
#: against built wheels when set: 82, 144 and 1,872 MB. The headroom allows
#: normal dependency growth, not another runtime such as PyTorch (over 500 MB
#: on Linux by itself).
BUDGET_MB = {"": 150, "embeddings": 200, "embeddings-gpu": 2200}

#: Reachable from no install: the old embedding stack and its CUDA runtime.
NEVER = {"torch", "triton", "sentence-transformers", "transformers"}
CUDA = re.compile(r"^(nvidia-|cuda-)")


def resolve(requirements: list[str], platform: str) -> list[dict] | None:
    """The packages an install of ``requirements`` gets, or None if it can't resolve."""
    with tempfile.TemporaryDirectory(prefix="potpie-footprint-") as temporary:
        source = Path(temporary, "requirements.in")
        source.write_text("\n".join(requirements) + "\n", encoding="utf-8")
        lock = Path(temporary, "pylock.footprint.toml")
        result = subprocess.run(
            [
                "uv",
                "pip",
                "compile",
                str(source),
                "--no-config",
                "--quiet",
                "--python-version",
                PYTHON,
                "--python-platform",
                platform,
                "--output-file",
                str(lock),
            ],
            check=False,
        )
        if result.returncode:
            return None
        return tomllib.loads(lock.read_text(encoding="utf-8"))["packages"]


def wheel_size(package: dict, system: str, arches: tuple[str, ...]) -> int:
    """Bytes of the wheel an installer picks here; 0 for local or unsized files."""
    for wheel in package.get("wheels", []):
        name = wheel.get("url", wheel.get("path", "")).rsplit("/", 1)[-1]
        if "cp313t" in name or "cp314" in name:
            continue
        if "none-any" in name or (
            system in name and any(arch in name for arch in arches)
        ):
            return int(wheel.get("size") or 0)
    return 0


def check(extra: str, target: str, packages: list[dict]) -> tuple[list[str], int]:
    names = {package["name"] for package in packages}
    problems = [f"{name} is reachable" for name in sorted(names & NEVER)]
    cuda = sorted(name for name in names if CUDA.match(name))
    gpu_expected = extra == "embeddings-gpu" and target in GPU_TARGETS
    if cuda and not gpu_expected:
        problems.append(f"CUDA packages are reachable: {', '.join(cuda)}")
    if gpu_expected and not ({"onnxruntime-gpu"} <= names and cuda):
        problems.append("onnxruntime-gpu and its CUDA packages are missing")
    if {"onnxruntime", "onnxruntime-gpu"} <= names:
        problems.append("onnxruntime and onnxruntime-gpu would overwrite each other")
    if extra and "fastembed" not in names and "fastembed-gpu" not in names:
        problems.append("no fastembed")
    if not extra and names & {"fastembed", "onnxruntime"}:
        problems.append("the base install reaches the embedding stack")
    _platform, system, arches = TARGETS[target]
    size = sum(wheel_size(package, system, arches) for package in packages)
    return problems, size


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--engine", type=Path, default=ROOT / "potpie/context-engine")
    # The checkout may require a parser release that is not on PyPI yet.
    parser.add_argument("--parsing", type=Path, default=ROOT / "potpie/parsing")
    args = parser.parse_args()
    engine = f"potpie-context-engine @ {args.engine.resolve().as_uri()}"
    parsing = f"potpie-parsing @ {args.parsing.resolve().as_uri()}"

    failed = False
    for extra, budget in BUDGET_MB.items():
        largest = 0
        for target, (platform, _system, _arches) in TARGETS.items():
            root = f"potpie{f'[{extra}]' if extra else ''} @ {args.root.resolve().as_uri()}"
            packages = resolve([root, engine, parsing], platform)
            if packages is None:
                problems, size = ["the install does not resolve (uv output above)"], 0
            else:
                problems, size = check(extra, target, packages)
            largest = max(largest, size)
            label = f"potpie[{extra}]" if extra else "potpie"
            print(f"{label:24} {target:14} {size / 1e6:7.0f} MB")
            for problem in problems:
                print(f"  error: {problem}", file=sys.stderr)
                failed = True
        if largest / 1e6 > budget:
            print(
                f"  error: {extra or 'base'} downloads {largest / 1e6:.0f} MB, "
                f"over its {budget} MB budget",
                file=sys.stderr,
            )
            failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
