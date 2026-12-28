"""Embedding hosts take the pot DTOs from root ``potpie``.

``PotInfo``, ``SourceInfo`` and ``PotAggregateStatus`` are the control-plane
values a hosted context service exchanges with the CLI. Importing them must not
pull in the runtime, and must not touch the Potpie home.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

_SNIPPET = """
import json
import sys

from potpie.pots.contracts import PotAggregateStatus, PotInfo, SourceInfo

status = PotAggregateStatus(
    active_pot=PotInfo(pot_id="pot_demo", name="demo", active=True),
    pot_count=1,
    sources=(SourceInfo(source_id="src_demo", kind="repo", name="demo"),),
    backend_ready=True,
)
assert status.active_pot.pot_id == "pot_demo"
print(json.dumps(sorted(sys.modules)))
"""


def test_pot_dtos_import_without_the_runtime(tmp_path) -> None:
    home = tmp_path / "potpie-home"
    env = {**os.environ, "CONTEXT_ENGINE_HOME": str(home), "HOME": str(tmp_path)}
    result = subprocess.run(
        [sys.executable, "-c", _SNIPPET],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )

    assert result.returncode == 0, result.stderr
    loaded = json.loads(result.stdout)
    product_modules = {
        name for name in loaded if name == "potpie" or name.startswith("potpie.")
    }
    assert not {name for name in product_modules if name.startswith("potpie.runtime")}
    assert not {name.split(".")[0] for name in loaded} & {
        "fastapi",
        "typer",
        "uvicorn",
        "keyring",
    }
    assert not home.exists()
