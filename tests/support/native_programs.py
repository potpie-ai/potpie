"""The native programs that a contract test starts."""

from __future__ import annotations

import os
from pathlib import Path

import pytest


def native_program(name: str) -> Path:
    """``name`` from ``POTPIE_NATIVE``, or from this checkout's debug build.

    Without the variable, a test that needs a program nobody built is skipped.
    """
    named = os.environ.get("POTPIE_NATIVE")
    folder = Path(named or Path(__file__).parents[2] / "target" / "debug").absolute()
    if not named and not (folder / name).is_file():
        pytest.skip("cargo build -p potpie-cli -p potpie-daemon makes the programs")
    return folder / name
