from __future__ import annotations

# ruff: noqa: S101 - pytest unit tests use assertions intentionally.

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from potpie.runtime.composition import LocalRuntimeComposition, build_local_runtime
from potpie.runtime.local_engine import LocalEngineServices
from potpie.runtime.root_services import (
    RootRuntimeServices,
    build_pot_resource_service,
    build_root_runtime_services,
)
from potpie_context_engine.adapters.outbound.graph.backends.in_memory_backend import (
    InMemoryGraphBackend,
)


def test_local_runtime_composition_separates_root_and_engine_services(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CONTEXT_ENGINE_HOME", str(tmp_path))
    runtime = build_local_runtime(backend=InMemoryGraphBackend())

    assert isinstance(runtime, LocalRuntimeComposition)
    assert isinstance(runtime.root, RootRuntimeServices)
    assert isinstance(runtime.engine, LocalEngineServices)
    assert runtime.root.backend is runtime.engine.backend
    assert not hasattr(runtime.root, "graph")
    assert not hasattr(runtime.engine, "setup")


def test_engine_services_are_composed_on_first_use_and_only_once(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A CLI served by the daemon uses root services only; composing the graph
    # runtime for it opens the graph store a second time for nothing.
    from potpie.runtime import composition

    monkeypatch.setenv("CONTEXT_ENGINE_HOME", str(tmp_path))
    built: list[object] = []
    build_index = composition._resource_index

    def counting_index(home):
        built.append(index := build_index(home))
        return index

    monkeypatch.setattr(composition, "_resource_index", counting_index)
    runtime = build_local_runtime(backend=InMemoryGraphBackend())

    assert runtime.root.pots.list_pots() == []
    runtime.close()
    assert built == []

    engine = runtime.engine
    assert runtime.engine is engine
    assert runtime.graph_metadata is runtime.graph_metadata
    assert engine.resources.index is built[0]
    assert len(built) == 1
    runtime.close()


def test_a_failed_engine_composition_closes_what_it_opened(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The next use composes again, so each failed attempt must close its index.
    from potpie.runtime import composition
    from potpie_context_engine.core import runtime as core_runtime

    monkeypatch.setenv("CONTEXT_ENGINE_HOME", str(tmp_path))
    closed: list[int] = []

    def opening_index(_home: object) -> SimpleNamespace:
        attempt = len(closed)
        return SimpleNamespace(close=lambda: closed.append(attempt))

    def failing_build(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("graph store unavailable")

    monkeypatch.setattr(composition, "_resource_index", opening_index)
    monkeypatch.setattr(core_runtime, "build_graph_runtime", failing_build)
    runtime = build_local_runtime(backend=InMemoryGraphBackend())

    for _ in range(2):
        with pytest.raises(RuntimeError, match="graph store unavailable"):
            _ = runtime.engine

    assert closed == [0, 1]


def test_engine_services_use_the_home_the_runtime_was_built_with(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The engine is composed later, so a home changed in between must not
    # split its stores across two homes.
    built_home = tmp_path / "built"
    later_home = tmp_path / "later"
    monkeypatch.setenv("CONTEXT_ENGINE_HOME", str(built_home))
    runtime = build_local_runtime(backend=InMemoryGraphBackend())
    monkeypatch.setenv("CONTEXT_ENGINE_HOME", str(later_home))
    try:
        resources = runtime.engine.resources

        assert resources.store.home == built_home
        assert resources.index.home == built_home
        assert not later_home.exists()
    finally:
        runtime.close()


@pytest.mark.parametrize("package", ["potpie.runtime", "potpie_context_engine"])
def test_a_star_import_resolves_every_public_name(package: str) -> None:
    # The names load lazily, so one that cannot be loaded fails only when
    # someone imports it.
    import importlib

    namespace: dict[str, object] = {}
    exec(f"from {package} import *", namespace)  # noqa: S102

    public = importlib.import_module(package).__all__
    assert set(public) <= set(namespace)
    assert all(namespace[name] is not None for name in public)


def test_pot_resource_service_exposes_only_finite_control_plane_operations() -> None:
    backend = MagicMock()
    backend.list_pots.return_value = ["pot-1"]
    backend.clear_repo_default.return_value = True
    service = build_pot_resource_service(SimpleNamespace(pots=backend))

    assert service.list_pots() == ["pot-1"]
    assert service.clear_repo_default(repo="repo") is True
    backend.list_pots.assert_called_once_with()
    backend.clear_repo_default.assert_called_once_with(repo="repo")
    with pytest.raises(AttributeError):
        getattr(service, "graph")


def test_root_runtime_excludes_context_engine_surfaces() -> None:
    host = SimpleNamespace(
        pots=SimpleNamespace(),
        backend="backend",
        auth="auth",
        config="config",
        daemon="daemon",
        installer="installer",
        ledger="ledger",
        setup="setup",
        skills="skills",
        profile="local",
        agent_context="legacy-agent-context",
        graph="legacy-graph",
        graph_workbench="legacy-workbench",
        nudge="legacy-nudge",
    )

    runtime = build_root_runtime_services(host)

    assert runtime.profile == "local"
    for name in ("agent_context", "graph", "graph_workbench", "nudge"):
        with pytest.raises(AttributeError):
            getattr(runtime, name)


def test_create_pot_preserves_legacy_optional_repo_call_shape() -> None:
    backend = MagicMock()
    service = build_pot_resource_service(SimpleNamespace(pots=backend))

    service.create_pot(name="plain", use=True)
    service.create_pot(name="linked", repo="owner/repo", use=False)

    assert backend.create_pot.call_args_list == [
        ((), {"name": "plain", "use": True}),
        ((), {"name": "linked", "repo": "owner/repo", "use": False}),
    ]


def test_repo_default_capability_is_explicit() -> None:
    unsupported = build_pot_resource_service(SimpleNamespace(pots=SimpleNamespace()))
    supported = build_pot_resource_service(
        SimpleNamespace(pots=SimpleNamespace(set_repo_default=lambda **_kwargs: None))
    )

    assert unsupported.supports_repo_defaults is False
    assert supported.supports_repo_defaults is True
