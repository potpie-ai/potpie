"""Expose the repository's scripts directory as the ``scripts`` package.

Installed-artifact runs keep the checkout off ``sys.path``. The suite runner
seeds this namespace in its own process, but xdist workers start without it.
"""

import sys
import types
from pathlib import Path

if "scripts" not in sys.modules:
    scripts = types.ModuleType("scripts")
    scripts.__path__ = [str(Path(__file__).resolve().parents[2] / "scripts")]
    sys.modules["scripts"] = scripts
