"""Root-owned local runtime composition behavior."""

# ruff: noqa: S101, S108 - pytest assertions and an inert fixture cache path.

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from potpie.runtime.composition import build_local_runtime, default_backend_profile
from potpie_context_engine.adapters.outbound.graph.backends.in_memory_backend import (
    InMemoryGraphBackend,
)
from potpie_context_engine.adapters.outbound.ledger.self_hosted_client import (
    FixtureEventLedgerClient,
)
from potpie_context_engine.bootstrap.observability_runtime import (
    get_observability,
    set_observability,
)
from potpie_context_engine.core.lifecycle import (
    DONE,
    NOT_IMPLEMENTED,
    SKIPPED,
    SetupPlan,
    SetupPreview,
)
from potpie_context_engine.core.ports.agent_context import (
    RecordRequest,
    ResolveRequest,
    SearchRequest,
    SkillNudge,
    StatusRequest,
)
from potpie_context_engine.core.ports.graph_service import DataPlaneStatus
from potpie_context_engine.domain.ports.ledger.client import LedgerEvent
from potpie_context_engine.domain.ports.observability import NoOpObservability


class _PreparedEmbedder:
    name = "prepared-test-embedder"
    dimensions = 3

    def __init__(self) -> None:
        self.prepared = False

    def embed(self, text: str) -> tuple[float, ...]:
        del text
        return (0.1, 0.2, 0.3)

    def embed_many(self, texts):
        return [self.embed(text) for text in texts]

    def prepare(self) -> dict[str, object]:
        self.prepared = True
        return {
            "provider": "sentence-transformers",
            "model": "all-MiniLM-L6-v2",
            "dimensions": self.dimensions,
            "cache_folder": "/tmp/potpie-model-cache",
        }


@pytest.fixture()
def runtime(tmp_path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("CONTEXT_ENGINE_HOME", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("CONTEXT_ENGINE_HOST_MODE", "in_process")
    return build_local_runtime(backend=InMemoryGraphBackend())


def test_setup_orchestrator_provisions_and_creates_default_pot(runtime) -> None:
    report = runtime.root.setup.run(
        SetupPlan(repo="potpie", agent="claude", host_mode="in_process")
    )

    assert report.ok
    states = {step.step: step.state for step in report.steps}
    assert states["config"] == DONE
    assert states["backend.provision"] == DONE
    assert states["pot.default"] == DONE
    assert states["daemon"] == SKIPPED
    assert states["auth"] == NOT_IMPLEMENTED
    active = runtime.root.pots.active_pot()
    assert active is not None and active.name == "default"


def test_setup_prepares_backend_embedder(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("CONTEXT_ENGINE_HOME", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("CONTEXT_ENGINE_HOST_MODE", "in_process")
    embedder = _PreparedEmbedder()
    runtime = build_local_runtime(backend=InMemoryGraphBackend(embedder=embedder))

    report = runtime.root.setup.run(
        SetupPlan(repo=None, embeddings="sentence-transformers")
    )

    step = next(item for item in report.steps if item.step == "embeddings.model")
    assert step.state == DONE
    assert step.metadata["model"] == "all-MiniLM-L6-v2"
    assert embedder.prepared is True


def test_setup_is_idempotent(runtime) -> None:
    runtime.root.setup.run(SetupPlan(repo="potpie", host_mode="in_process"))
    report = runtime.root.setup.run(SetupPlan(repo="potpie", host_mode="in_process"))

    assert report.ok
    source = next(step for step in report.steps if step.step == "source")
    assert source.state == SKIPPED


def test_setup_preview_executes_nothing(runtime) -> None:
    steps = runtime.root.setup.preview(SetupPlan()).steps

    assert [step.step for step in steps] == [
        "config",
        "installer",
        "embeddings.model",
        "backend.provision",
        "pot.init",
        "state_store.provision",
        "migrator.migrate",
        "pot.default",
        "daemon",
        "auth",
        "source",
        "skills",
    ]
    assert runtime.root.pots.active_pot() is None


def test_setup_preview_classifies_owners_and_host_gated_hardness(runtime) -> None:
    daemon = runtime.root.setup.preview(SetupPlan(host_mode="daemon"))
    in_process = runtime.root.setup.preview(SetupPlan(host_mode="in_process"))

    assert isinstance(daemon, SetupPreview) and daemon.ok_to_run
    by_step = {step.step: step for step in daemon.steps}
    assert all(step.owner for step in daemon.steps)
    assert {step: planned.hard for step, planned in by_step.items()} == {
        "config": True,
        "installer": True,
        "embeddings.model": False,
        "backend.provision": True,
        "pot.init": True,
        "state_store.provision": True,
        "migrator.migrate": True,
        "pot.default": True,
        "daemon": True,
        "auth": False,
        "source": False,
        "skills": False,
    }

    local_steps = {step.step: step for step in in_process.steps}
    assert local_steps["daemon"].hard is False
    assert local_steps["daemon"].skip_reason
    assert local_steps["installer"].hard is False
    assert local_steps["installer"].skip_reason
    assert runtime.root.pots.active_pot() is None


def test_setup_state_store_and_migrator_skip_cleanly(runtime) -> None:
    report = runtime.root.setup.run(SetupPlan(repo="potpie", host_mode="in_process"))
    states = {step.step: step.state for step in report.steps}

    assert states["state_store.provision"] == SKIPPED
    assert states["migrator.migrate"] == SKIPPED
    assert report.ok


def test_config_location_persistence_and_redaction_survive_reconstruction(
    runtime, tmp_path
) -> None:
    runtime.root.config.set("profile", "managed")
    runtime.root.config.set("service.apiKey", "sk-local-secret")

    config_path = tmp_path / "config.json"
    assert config_path.is_file()
    assert not config_path.with_suffix(".tmp").exists()
    assert runtime.root.config.list_public() == {
        "profile": "managed",
        "service.apiKey": "<redacted>",
    }

    reconstructed = build_local_runtime(backend=InMemoryGraphBackend())

    assert reconstructed.root.config.get("profile") == "managed"
    assert reconstructed.root.config.get("service.apiKey") == "sk-local-secret"
    assert reconstructed.root.config.list_public()["service.apiKey"] == "<redacted>"


def test_pot_source_and_repo_defaults_survive_runtime_reconstruction(
    runtime, tmp_path
) -> None:
    pot = runtime.root.pots.create_pot(name="shop", use=True)
    source = runtime.root.pots.add_source(
        pot_id=pot.pot_id,
        kind="repo",
        location="github.com/acme/shop",
        name="shop-source",
    )
    runtime.root.pots.set_repo_default(
        repo="https://github.com/Acme/Shop.git", pot_id=pot.pot_id
    )

    assert (tmp_path / "pots.json").is_file()
    reconstructed = build_local_runtime(backend=InMemoryGraphBackend())

    active = reconstructed.root.pots.active_pot()
    assert active is not None and active.pot_id == pot.pot_id
    assert reconstructed.root.pots.list_pots() == [active]
    assert reconstructed.root.pots.list_sources(pot_id=pot.pot_id) == [source]
    assert (
        reconstructed.root.pots.repo_default(repo="github.com/acme/shop") == pot.pot_id
    )


@pytest.mark.parametrize(
    "remote",
    [
        pytest.param("ssh://git@github.com/acme/shop.git", id="ssh-url"),
        pytest.param("https://alice@github.com/acme/shop", id="https-user"),
        pytest.param(
            "https://oauth2:glpat-secret@github.com/acme/shop.git",
            id="https-credentials",
        ),
    ],
)
def test_repo_default_set_from_remote_url_matches_normalized_lookup(
    runtime, tmp_path, remote
) -> None:
    pot = runtime.root.pots.create_pot(name="shop", use=True)

    runtime.root.pots.set_repo_default(repo=remote, pot_id=pot.pot_id)

    # Routing looks the default up by the clone's normalized origin remote.
    assert runtime.root.pots.repo_default(repo="github.com/acme/shop") == pot.pot_id
    assert runtime.root.pots.repo_default(repo=remote) == pot.pot_id
    stored = (tmp_path / "pots.json").read_text()
    assert "@github.com" not in stored
    assert "glpat-secret" not in stored


def _seed_repo_defaults(state_path, defaults: dict[str, str]) -> None:
    state = json.loads(state_path.read_text())
    state["repo_defaults"] = defaults
    state_path.write_text(json.dumps(state))


def test_repo_default_saved_with_url_user_is_still_read_and_cleared(
    runtime, tmp_path
) -> None:
    pot = runtime.root.pots.create_pot(name="shop", use=True)
    state_path = tmp_path / "pots.json"
    # Older releases stored the URL's user in the key.
    _seed_repo_defaults(state_path, {"git@github.com/acme/shop": pot.pot_id})

    assert runtime.root.pots.repo_default(repo="github.com/acme/shop") == pot.pot_id
    assert (
        runtime.root.pots.repo_default(repo="ssh://git@github.com/acme/shop.git")
        == pot.pot_id
    )
    assert runtime.root.pots.list_repo_defaults() == {
        "github.com/acme/shop": pot.pot_id
    }

    assert runtime.root.pots.clear_repo_default(
        repo="ssh://git@github.com/acme/shop.git"
    )
    assert runtime.root.pots.repo_default(repo="github.com/acme/shop") is None
    assert "@github.com" not in state_path.read_text()


def test_setting_a_repo_default_replaces_its_legacy_credential_key(
    runtime, tmp_path
) -> None:
    old = runtime.root.pots.create_pot(name="old", use=True)
    new = runtime.root.pots.create_pot(name="new", use=True)
    state_path = tmp_path / "pots.json"
    _seed_repo_defaults(
        state_path,
        {
            "oauth2:glpat-secret@github.com/acme/shop": old.pot_id,
            "github.com/acme/other": old.pot_id,
        },
    )

    runtime.root.pots.set_repo_default(repo="github.com/acme/shop", pot_id=new.pot_id)

    assert runtime.root.pots.repo_default(repo="github.com/acme/shop") == new.pot_id
    assert runtime.root.pots.list_repo_defaults() == {
        "github.com/acme/shop": new.pot_id,
        "github.com/acme/other": old.pot_id,
    }
    assert "glpat-secret" not in state_path.read_text()


def test_legacy_key_from_a_url_ending_in_git_slash_is_read_and_cleared(
    runtime, tmp_path
) -> None:
    pot = runtime.root.pots.create_pot(name="shop", use=True)
    state_path = tmp_path / "pots.json"
    # ``https://tok@github.com/acme/shop.git/`` was stored with the token and
    # ``.git`` because the old copy checked for ``.git`` before the slash.
    _seed_repo_defaults(state_path, {"tok@github.com/acme/shop.git": pot.pot_id})

    assert runtime.root.pots.repo_default(repo="github.com/acme/shop") == pot.pot_id
    assert runtime.root.pots.list_repo_defaults() == {
        "github.com/acme/shop": pot.pot_id
    }

    assert runtime.root.pots.clear_repo_default(
        repo="https://tok@github.com/acme/shop.git/"
    )
    assert runtime.root.pots.repo_default(repo="github.com/acme/shop") is None
    assert "tok@" not in state_path.read_text()


def test_repo_named_with_git_suffix_keeps_its_own_default(runtime) -> None:
    tool_git = runtime.root.pots.create_pot(name="tool-git", use=True)
    tool = runtime.root.pots.create_pot(name="tool", use=False)
    # ``tool.git.git`` is a repo named ``tool.git``; its key ends in ``.git``.
    runtime.root.pots.set_repo_default(
        repo="https://git.example/acme/tool.git.git", pot_id=tool_git.pot_id
    )

    assert (
        runtime.root.pots.repo_default(repo="https://git.example/acme/tool.git") is None
    )

    runtime.root.pots.set_repo_default(
        repo="https://git.example/acme/tool.git", pot_id=tool.pot_id
    )
    assert runtime.root.pots.list_repo_defaults() == {
        "git.example/acme/tool.git": tool_git.pot_id,
        "git.example/acme/tool": tool.pot_id,
    }
    assert not runtime.root.pots.clear_repo_default(
        repo="https://git.example/acme/other.git"
    )
    assert runtime.root.pots.clear_repo_default(
        repo="https://git.example/acme/tool.git"
    )
    assert (
        runtime.root.pots.repo_default(repo="https://git.example/acme/tool.git.git")
        == tool_git.pot_id
    )


def test_local_path_repo_default_keeps_its_path_key(runtime, tmp_path) -> None:
    pot = runtime.root.pots.create_pot(name="local", use=True)
    repo_dir = tmp_path / "Acme-Shop"
    repo_dir.mkdir()

    runtime.root.pots.set_repo_default(repo=str(repo_dir), pot_id=pot.pot_id)

    assert runtime.root.pots.repo_default(repo=str(repo_dir)) == pot.pot_id
    assert runtime.root.pots.list_repo_defaults() == {
        str(repo_dir.resolve()): pot.pot_id
    }


def test_local_identity_remains_no_auth(runtime) -> None:
    identity = runtime.root.auth.whoami()

    assert identity.subject == "local"
    assert identity.mode == "none"
    assert identity.detail == "local OSS; no auth required"
    assert runtime.root.auth.logout() is None


def test_agent_context_reports_quality_through_the_composed_workbench(
    runtime,
) -> None:
    assert runtime.engine.agent_context.workbench is runtime.engine.graph_workbench


def test_agent_context_delegates_and_composes_status(runtime) -> None:
    graph = MagicMock()
    pots = MagicMock()
    skills = MagicMock()
    service = type(runtime.engine.agent_context)(
        graph=graph,
        pots=pots,
        skills=skills,
        profile="local",
    )

    resolve_request = ResolveRequest(pot_id="pot-1", task="resolve")
    search_request = SearchRequest(pot_id="pot-1", query="needle")
    record_request = RecordRequest(
        pot_id="pot-1", record_type="learning", summary="record"
    )
    resolve_result = object()
    search_result = object()
    record_result = object()
    graph.resolve.return_value = resolve_result
    graph.search.return_value = search_result
    graph.record.return_value = record_result

    assert service.resolve(resolve_request) is resolve_result
    assert service.search(search_request) is search_result
    assert service.record(record_request) is record_result
    # The agent door fills an unset intent and says it did; everything else
    # reaches the graph service unchanged.
    graph.resolve.assert_called_once_with(
        replace(
            resolve_request,
            intent="feature",
            metadata={"intent_source": "inferred"},
        )
    )
    graph.search.assert_called_once_with(
        replace(
            search_request,
            intent="unknown",
            metadata={"intent_source": "inferred"},
        )
    )
    graph.record.assert_called_once_with(record_request)

    pots.aggregate_status.return_value = SimpleNamespace(
        active_pot=SimpleNamespace(pot_id="pot-1", name="shop"),
        pot_count=1,
        sources=(SimpleNamespace(name="shop-source"),),
    )
    graph.data_plane_status.return_value = DataPlaneStatus(
        pot_id="pot-1",
        backend_profile="embedded",
        backend_ready=True,
        reader_backed_includes=("raw_graph",),
        counts={"claims": 2},
        freshness={"state": "fresh"},
        quality={"score": 1},
    )
    nudge = SkillNudge(
        agent="codex",
        missing=("potpie-cli",),
        install_command="potpie skills install --agent codex",
    )
    skills.nudge.return_value = nudge

    status = service.status(StatusRequest(pot_id="", intent="feature", harness="codex"))

    pots.aggregate_status.assert_called_once_with(pot_id="")
    graph.data_plane_status.assert_called_once_with("pot-1")
    skills.nudge.assert_called_once_with(agent="codex")
    assert status.pot_id == "pot-1"
    assert status.active_pot == "shop"
    assert status.backend_ready is True
    assert status.data_plane == {
        "backend_profile": "embedded",
        "backend_ready": True,
        "reader_backed_includes": ["raw_graph"],
        "counts": {"claims": 2},
        "freshness": {"state": "fresh"},
        "quality": {"score": 1},
    }
    assert status.pot_summary == {"pot_count": 1, "sources": ["shop-source"]}
    assert status.skills is nudge
    assert status.recommended_next_action == (
        "Run 'potpie resolve \"<task>\"' to pull context for your work."
    )
    assert status.metadata == {"intent": "feature"}


def test_local_runtime_rejects_runtime_only_backend() -> None:
    backend = InMemoryGraphBackend()
    runtime_only = SimpleNamespace(
        profile=backend.profile,
        mutation=backend.mutation,
        claim_query=backend.claim_query,
        semantic=backend.semantic,
        inspection=backend.inspection,
        analytics=backend.analytics,
        snapshot=backend.snapshot,
        capabilities=backend.capabilities,
        bind_definition=backend.bind_definition,
    )

    with pytest.raises(TypeError, match="must implement deployment provisioning"):
        build_local_runtime(backend=runtime_only)


@pytest.mark.parametrize("profile", ["falkordb", "falkordb_lite"])
def test_local_runtime_accepts_backend_env(
    profile: str, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from potpie_context_engine.adapters.outbound.graph import falkordb_writer

    # Composition constructs the journal eagerly. Test profile routing without
    # opening a native store or requiring a running FalkorDB service.
    monkeypatch.setattr(falkordb_writer, "build_falkordb_graph", MagicMock())
    monkeypatch.setenv("CONTEXT_ENGINE_HOME", str(tmp_path))
    monkeypatch.setenv("CONTEXT_ENGINE_BACKEND", profile)
    monkeypatch.setenv("CONTEXT_ENGINE_HOST_MODE", "in_process")
    if profile == "falkordb_lite":
        monkeypatch.setenv("FALKORDB_MODE", "server")

    runtime = build_local_runtime()

    try:
        assert runtime.root.backend.profile == profile
    finally:
        runtime.close()


@pytest.mark.parametrize(
    ("platform", "machine", "expected"),
    [
        ("win32", "AMD64", "ladybug"),
        ("darwin", "x86_64", "ladybug"),
        ("darwin", "arm64", "falkordb_lite"),
        ("linux", "aarch64", "falkordb_lite"),
    ],
)
def test_local_runtime_uses_platform_backend_default(
    platform: str,
    machine: str,
    expected: str,
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from potpie_context_engine.core import lifecycle

    monkeypatch.setenv("CONTEXT_ENGINE_HOME", str(tmp_path))
    monkeypatch.setenv("CONTEXT_ENGINE_HOST_MODE", "in_process")
    monkeypatch.delenv("CONTEXT_ENGINE_BACKEND", raising=False)
    monkeypatch.delenv("GRAPH_DB_BACKEND", raising=False)

    with monkeypatch.context() as platform_patch:
        platform_patch.setattr(lifecycle.sys, "platform", platform)
        platform_patch.setattr(lifecycle.platform, "machine", lambda: machine)
        assert default_backend_profile() == expected
        assert lifecycle.SetupPlan().backend == expected


@pytest.mark.parametrize("platform", ["win32", "linux"])
def test_default_backend_preserves_primary_env_precedence(
    platform, monkeypatch
) -> None:
    from potpie_context_engine.core import lifecycle

    monkeypatch.setattr(lifecycle.sys, "platform", platform)
    monkeypatch.setenv("CONTEXT_ENGINE_BACKEND", " embedded ")
    monkeypatch.setenv("GRAPH_DB_BACKEND", "falkordb")

    assert default_backend_profile() == "embedded"


def test_default_backend_ignores_blank_primary_env(monkeypatch) -> None:
    monkeypatch.setenv("CONTEXT_ENGINE_BACKEND", "   ")
    monkeypatch.setenv("GRAPH_DB_BACKEND", " embedded ")

    assert default_backend_profile() == "embedded"


def test_local_runtime_wires_process_observability() -> None:
    observability = NoOpObservability()
    original = get_observability()

    try:
        build_local_runtime(backend=InMemoryGraphBackend(), observability=observability)
        assert get_observability() is observability
    finally:
        set_observability(original)


def test_ledger_query_is_read_only_and_pull_does_not_write(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CONTEXT_ENGINE_HOME", str(tmp_path))
    monkeypatch.setenv("CONTEXT_ENGINE_HOST_MODE", "in_process")
    fixture = FixtureEventLedgerClient()
    fixture.seed(
        "github",
        [
            LedgerEvent(
                event_id="pr1",
                source_id="github",
                provider="github",
                kind="pr_merge",
                payload={},
            ),
            LedgerEvent(
                event_id="iss1",
                source_id="github",
                provider="github",
                kind="issue_create",
                payload={},
            ),
        ],
    )
    runtime = build_local_runtime(backend=InMemoryGraphBackend(), ledger_client=fixture)
    pot = runtime.root.pots.create_pot(name="default", use=True)

    queried = runtime.root.ledger.query(
        pot_id=pot.pot_id, source_id="github", kind="pr_merge"
    )
    pulled = runtime.root.ledger.pull(pot_id=pot.pot_id, source_id="github")
    envelope = runtime.engine.agent_context.resolve(
        ResolveRequest(pot_id=pot.pot_id, include=("raw_graph",))
    )

    assert [event.event_id for event in queried.events] == ["pr1"]
    assert len(pulled.events) == 2
    assert len(envelope.items) == 0


# --- the protocol ontology is opt-in through `graph.protocols` --------------------


def _protocol_surface(runtime) -> tuple[dict, bool]:
    from potpie_context_engine.core.ports.graph_service import GraphCatalogRequest

    graph = runtime.engine.graph
    catalog = graph.catalog(GraphCatalogRequest(pot_id="p"))
    return dict(catalog.extensions), "protocols" in graph.backed_includes


def _composed(tmp_path, monkeypatch, *, protocols: str | None = None, **kwargs):
    from potpie.config.local import LocalConfigService

    monkeypatch.setenv("CONTEXT_ENGINE_HOME", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("CONTEXT_ENGINE_HOST_MODE", "in_process")
    if protocols is not None:
        LocalConfigService(home=tmp_path).set("graph.protocols", protocols)
    return build_local_runtime(backend=InMemoryGraphBackend(), **kwargs)


def test_local_runtime_leaves_the_protocol_ontology_off_by_default(
    tmp_path, monkeypatch
) -> None:
    assert _protocol_surface(_composed(tmp_path, monkeypatch)) == ({}, False)
    assert _protocol_surface(_composed(tmp_path, monkeypatch, protocols="off")) == (
        {},
        False,
    )


def test_graph_protocols_on_composes_the_protocol_definition(
    tmp_path, monkeypatch
) -> None:
    from potpie_context_engine.core.ports.graph_service import GraphDescribeRequest

    runtime = _composed(tmp_path, monkeypatch, protocols="on")

    assert _protocol_surface(runtime) == ({"protocols": "1"}, True)
    described = runtime.engine.graph.describe(
        GraphDescribeRequest(subgraph="protocols", view="message_context")
    )
    assert described["view"]["required_scope"] == ["anchor_entity_key"]


def test_an_explicit_definition_wins_over_the_config_key(tmp_path, monkeypatch) -> None:
    from potpie_context_engine.api import DEFAULT_GRAPH_DEFINITION, protocols_definition

    forced_off = _composed(
        tmp_path, monkeypatch, protocols="on", definition=DEFAULT_GRAPH_DEFINITION
    )
    forced_on = _composed(
        tmp_path / "other", monkeypatch, definition=protocols_definition()
    )

    assert _protocol_surface(forced_off) == ({}, False)
    assert _protocol_surface(forced_on) == ({"protocols": "1"}, True)
