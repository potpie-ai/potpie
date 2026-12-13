"""The catalog snapshot is believed only while it describes this install."""

# ruff: noqa: S101 - pytest tests use assertions intentionally.

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from potpie_context_engine.core.agent_context_port import CONTEXT_INTENTS

from potpie.runtime import catalog_snapshot
from potpie.runtime.operations import (
    operation_capabilities,
    operation_catalog_fingerprint,
)

pytestmark = pytest.mark.unit


def test_a_stored_snapshot_gives_back_the_live_catalog(tmp_path: Path) -> None:
    assert catalog_snapshot.load_verified(tmp_path) is None

    assert catalog_snapshot.store(tmp_path)
    snapshot = catalog_snapshot.load_verified(tmp_path)

    assert snapshot is not None
    assert snapshot.fingerprint == operation_catalog_fingerprint()
    assert snapshot.capabilities == frozenset(operation_capabilities())
    assert snapshot.intents == frozenset(CONTEXT_INTENTS)
    assert {"resolve", "search"} <= snapshot.read_operations
    assert "record" not in snapshot.read_operations


def _another_size(document: dict[str, Any]) -> None:
    # What an edited or upgraded module file looks like from here.
    document["sources"][0][1] += 1


def _another_mtime(document: dict[str, Any]) -> None:
    document["sources"][-1][2] += 1


def _another_ctime(document: dict[str, Any]) -> None:
    # A replacement that kept the size and the modification time.
    document["sources"][0][3] += 1


def _a_removed_file(document: dict[str, Any]) -> None:
    document["sources"][0][0] += ".gone"


def _another_python(document: dict[str, Any]) -> None:
    major, minor, micro = sys.version_info[:3]
    document["python"] = [major, minor, micro + 1]


def _another_schema(document: dict[str, Any]) -> None:
    document["schema"] += 1


def _no_sources(document: dict[str, Any]) -> None:
    document["sources"] = []


@pytest.mark.parametrize(
    "change",
    [
        _another_size,
        _another_mtime,
        _another_ctime,
        _a_removed_file,
        _another_python,
        _another_schema,
        _no_sources,
    ],
    ids=lambda change: change.__name__.strip("_"),
)
def test_a_snapshot_that_no_longer_describes_the_install_is_not_used(
    change: Callable[[dict[str, Any]], None], tmp_path: Path
) -> None:
    assert catalog_snapshot.store(tmp_path)
    path = catalog_snapshot.snapshot_path(tmp_path)
    document = json.loads(path.read_text(encoding="utf-8"))
    change(document)
    path.write_text(json.dumps(document), encoding="utf-8")

    assert catalog_snapshot.load_verified(tmp_path) is None


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX file modes")
def test_a_snapshot_another_user_could_have_written_is_not_used(
    tmp_path: Path,
) -> None:
    assert catalog_snapshot.store(tmp_path)
    catalog_snapshot.snapshot_path(tmp_path).chmod(0o664)

    assert catalog_snapshot.load_verified(tmp_path) is None


def test_a_snapshot_is_written_only_when_a_fast_command_asked_for_it(
    tmp_path: Path,
) -> None:
    assert not catalog_snapshot.store_if_requested(tmp_path)
    assert catalog_snapshot.load_verified(tmp_path) is None

    catalog_snapshot.request_store()

    assert catalog_snapshot.store_if_requested(tmp_path)
    assert catalog_snapshot.load_verified(tmp_path) is not None
    # One request, one write.
    assert not catalog_snapshot.store_if_requested(tmp_path)


def test_a_snapshot_is_not_written_for_modules_that_changed_while_loaded(
    tmp_path: Path,
) -> None:
    probe = tmp_path / "probe"
    assert catalog_snapshot.store(probe)
    document = json.loads(
        catalog_snapshot.snapshot_path(probe).read_text(encoding="utf-8")
    )
    last_change = max(
        max(modified_ns, changed_ns)
        for _source, _size, modified_ns, changed_ns in document["sources"]
    )
    home = tmp_path / "home"

    # A process that began loading when a module file last changed cannot say
    # the file on disk is the one it loaded.
    assert not catalog_snapshot.store(home, unchanged_since_ns=last_change)
    catalog_snapshot.request_store(unchanged_since_ns=last_change)
    assert not catalog_snapshot.store_if_requested(home)
    assert catalog_snapshot.load_verified(home) is None

    an_hour_ns = 3_600_000_000_000
    assert catalog_snapshot.store(home, unchanged_since_ns=last_change + an_hour_ns)
