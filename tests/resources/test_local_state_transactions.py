from __future__ import annotations

# ruff: noqa: S101 - pytest unit tests use assertions intentionally.

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from potpie.config.local import LocalConfigService
from potpie.config.local_state import LocalStateUnreadableError
from potpie.pots.local_store import LocalPotStore


# Fresh interpreters import the installed product, never the pytest test package.
# This keeps the real cross-process lock contract usable under isolated wheel runs.
_WORKER = """
import sys
from pathlib import Path
from potpie.config.local import LocalConfigService
from potpie.pots.local_store import LocalPotStore
mode, home, key, *values = sys.argv[1:]
if mode == 'config':
    LocalConfigService(home=Path(home)).set(key, values[0])
else:
    LocalPotStore(home=Path(home)).create(name=key)
"""


def _run_processes(arguments: list[tuple[str, ...]]) -> None:
    processes = [
        subprocess.Popen(
            [sys.executable, "-I", "-c", _WORKER, *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for args in arguments
    ]
    try:
        for process in processes:
            stdout, stderr = process.communicate(timeout=10)
            assert process.returncode == 0, stdout + stderr
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)


def test_config_updates_are_serialized_across_processes(tmp_path: Path) -> None:
    _run_processes(
        [
            ("config", str(tmp_path), f"key-{index}", f"value-{index}")
            for index in range(6)
        ]
    )

    state = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert state == {f"key-{index}": f"value-{index}" for index in range(6)}
    assert list(tmp_path.glob(".config.json.*.tmp")) == []


@pytest.mark.parametrize(
    "content",
    [b'{"pots": {"pot_1": {"name": "kept"}', b'["not", "an", "object"]', b"\xff\xfe"],
    ids=["truncated", "non-object-root", "undecodable"],
)
def test_an_unreadable_pot_catalog_is_refused_and_left_unchanged(
    tmp_path: Path, content: bytes
) -> None:
    pots_json = tmp_path / "pots.json"
    pots_json.write_bytes(content)
    store = LocalPotStore(home=tmp_path)

    with pytest.raises(LocalStateUnreadableError) as excinfo:
        store.create(name="new")
    with pytest.raises(LocalStateUnreadableError):
        store.list_pots()

    assert excinfo.value.path == pots_json
    assert pots_json.read_bytes() == content


def test_a_pot_catalog_that_cannot_be_opened_is_refused(tmp_path: Path) -> None:
    # A directory in its place stands in for any OS read error.
    (tmp_path / "pots.json").mkdir()

    with pytest.raises(LocalStateUnreadableError):
        LocalPotStore(home=tmp_path).create(name="new")

    assert (tmp_path / "pots.json").is_dir()


def test_a_missing_pot_catalog_starts_empty(tmp_path: Path) -> None:
    store = LocalPotStore(home=tmp_path)

    assert store.list_pots() == []
    store.create(name="first")
    assert [pot["name"] for pot in store.list_pots()] == ["first"]


def test_pot_updates_are_serialized_across_processes(tmp_path: Path) -> None:
    _run_processes([("pot", str(tmp_path), f"pot-{index}") for index in range(6)])

    pots = LocalPotStore(home=tmp_path).list_pots()
    assert {pot["name"] for pot in pots} == {f"pot-{index}" for index in range(6)}
    assert len(pots) == 6
    assert list(tmp_path.glob(".pots.json.*.tmp")) == []


@pytest.mark.parametrize("content", ['{"pots": {"p1": {"name": "a"', "[1, 2]"])
@pytest.mark.parametrize("store", ["pots", "config"])
def test_a_corrupt_state_file_is_refused_not_overwritten(
    tmp_path: Path, store: str, content: str
) -> None:
    path = tmp_path / f"{store}.json"
    path.write_text(content, encoding="utf-8")
    if store == "pots":
        pots = LocalPotStore(home=tmp_path)
        read, write = pots.list_pots, lambda: pots.create(name="new")
    else:
        config = LocalConfigService(home=tmp_path)
        read, write = config.list_public, lambda: config.set("backend", "embedded")

    for call in (read, write):
        with pytest.raises(LocalStateUnreadableError, match=re.escape(str(path))):
            call()

    assert path.read_text(encoding="utf-8") == content


def test_a_blank_state_file_reads_as_empty(tmp_path: Path) -> None:
    (tmp_path / "pots.json").write_text("\n", encoding="utf-8")

    assert LocalPotStore(home=tmp_path).list_pots() == []
