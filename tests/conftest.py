"""Shared pytest fixtures for the Python contracts that a managed host uses."""

from __future__ import annotations

from collections.abc import Generator

import pytest

# tests/docs is Node (docs-check.mjs). Do not collect it as pytest.
collect_ignore = ["docs"]


@pytest.fixture()
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(autouse=True)
def _isolated_home(
    monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory
) -> None:
    """Never let a test read or change the developer's ``~/.potpie``."""
    monkeypatch.setenv(
        "CONTEXT_ENGINE_HOME", str(tmp_path_factory.mktemp("potpie-home"))
    )


@pytest.fixture(autouse=True)
def _native_graph_servers_lifetime(
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[None, None, None]:
    """Release test-owned native clients before environment/storage teardown."""
    from tests.support.native_graph import EmbeddedServerLease

    del monkeypatch  # the dependency keeps environment restoration after cleanup
    lease = EmbeddedServerLease()
    try:
        yield
    finally:
        lease.close()
