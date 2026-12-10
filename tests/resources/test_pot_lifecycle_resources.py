"""Document resources across the local runtime: teardown, search and lifecycle.

Pot teardown (``pot reset`` / ``pot archive``) goes through the typed
``reset_context`` operation, so that is where the resource store is purged —
only after the graph reset succeeded, so a failed reset can never leave live
claims citing chunk ids that no longer exist.
"""

# ruff: noqa: S101 - pytest unit tests use assertions intentionally.

from __future__ import annotations

import json
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from typer.testing import CliRunner

from potpie.agent_context import AgentContextService
from potpie.cli.commands import _common, pots, resource
from potpie.pots.local_service import LocalPotManagementService
from potpie.pots.local_store import LocalPotStore
from potpie.runtime.composition import build_local_runtime
from potpie.runtime.local_engine import LocalEngineOperations
from potpie_context_engine import ContextIdentity, Success
from potpie_context_engine.adapters.outbound.graph.backends.in_memory_backend import (
    InMemoryGraphBackend,
)
from potpie_context_engine.adapters.outbound.resources.local_resource_store import (
    LocalResourceStore,
    pot_dir_name,
)
from potpie_context_engine.adapters.outbound.resources.index.qdrant_hybrid import (
    QdrantHybridResourceIndex,
)
from potpie_context_engine.adapters.outbound.resources.index.qdrant_http import (
    QdrantError,
)
from potpie_context_engine.adapters.outbound.resources.index.sqlite_fts import (
    SqliteFtsResourceIndex,
)
from potpie_context_engine.application.services.resource_facade import ResourceFacade
from potpie_context_engine.core.ports.agent_context import ResolveRequest, SearchRequest
from potpie_context_engine.requests import (
    GraphSliceRequest,
    MutateRequest,
    ResetContextRequest,
    SearchRequest as EngineSearchRequest,
)
from potpie_context_engine.testing import write_import_directory

pytestmark = pytest.mark.unit

POT_NAME = "lifecycle"
DOC = "q3-review"


def _write_document(root: Path, *, text: str = "alpha") -> Path:
    return write_import_directory(
        root,
        [
            {
                "slug": "capacity",
                "title": "Capacity",
                "summary": "headroom",
                "ordinal": 0,
                "content_hash": "capacity-1",
                "chunks": [{"label": "opening", "text": text}],
            }
        ],
        source_ref="file:///q3.pdf",
        source_kind="pdf",
    )


def _seed_document(store: LocalResourceStore, pot_id: str, root: Path) -> Path:
    store.import_dir(pot_id=pot_id, slug=DOC, source_dir=_write_document(root))
    return store.home / "resources" / pot_dir_name(pot_id)


def _operations(*, reset_ok: bool = True, resources=None) -> LocalEngineOperations:
    mutation = SimpleNamespace(
        reset_pot=MagicMock(return_value={"pot_id": "pot-1", "ok": reset_ok})
    )
    return LocalEngineOperations(
        SimpleNamespace(backend=SimpleNamespace(mutation=mutation), resources=resources)
    )


# --- reset_context purges the resource store, after the graph -----------------


@pytest.mark.anyio
async def test_reset_leaves_no_files_under_the_pot_resource_tree(tmp_path) -> None:
    store = LocalResourceStore(home=tmp_path / "home")
    pot_root = _seed_document(store, "pot-1", tmp_path / "import")
    assert any(pot_root.rglob("*.txt"))

    outcome = await _operations(resources=ResourceFacade(store=store)).reset_context(
        ContextIdentity("pot-1"), ResetContextRequest()
    )

    assert isinstance(outcome, Success)
    assert outcome.value.reset is True
    assert outcome.value.resources_purged is True
    assert not pot_root.exists()


@pytest.mark.anyio
async def test_reset_reports_no_purge_on_a_pot_that_held_no_resources(
    tmp_path,
) -> None:
    """``resources_purged`` is the store's answer, not a literal ``True``."""
    store = LocalResourceStore(home=tmp_path / "home")

    outcome = await _operations(resources=ResourceFacade(store=store)).reset_context(
        ContextIdentity("pot-1"), ResetContextRequest()
    )

    assert outcome.value.resources_purged is False


@pytest.mark.anyio
async def test_reset_reports_unknown_purge_when_no_resource_store_is_composed() -> None:
    """Nothing to purge is not the same answer as purged nothing."""
    outcome = await _operations(resources=None).reset_context(
        ContextIdentity("pot-1"), ResetContextRequest()
    )

    assert outcome.value.reset is True
    assert outcome.value.resources_purged is None


@pytest.mark.anyio
async def test_a_failed_graph_reset_keeps_the_documents(tmp_path) -> None:
    store = LocalResourceStore(home=tmp_path / "home")
    pot_root = _seed_document(store, "pot-1", tmp_path / "import")

    outcome = await _operations(
        reset_ok=False, resources=ResourceFacade(store=store)
    ).reset_context(ContextIdentity("pot-1"), ResetContextRequest())

    assert outcome.value.reset is False
    assert outcome.value.resources_purged is None
    assert any(pot_root.rglob("*.txt"))


@pytest.mark.anyio
async def test_a_journaling_pot_is_refused_before_graph_or_documents_change(
    tmp_path,
) -> None:
    """Reset and archive share one rule while journal capture is active: refuse
    up front. The graph reset and the document purge each refuse on their own;
    without one check first, a reset could stop between them."""
    from potpie_context_engine.adapters.outbound.graph.backends.in_memory_backend import (
        InMemoryGraphBackend,
    )
    from potpie_context_engine.core.graph_mutations import (
        EntityUpsert,
        ProvenanceContext,
    )
    from potpie_context_engine.core.reconciliation import MutationBatch
    from potpie_context_engine import Failure

    backend = InMemoryGraphBackend()
    backend.journal.activate(pot_id="pot-1", rollback_enabled=True)
    backend.mutation.apply(
        MutationBatch(
            entity_upserts=[
                EntityUpsert("service:a", ("Entity", "Service"), {"summary": "kept"})
            ]
        ),
        expected_pot_id="pot-1",
        provenance_context=ProvenanceContext(mutation_id="c1"),
    )
    store = LocalResourceStore(home=tmp_path / "home")
    pot_root = _seed_document(store, "pot-1", tmp_path / "import")
    operations = LocalEngineOperations(
        SimpleNamespace(
            backend=backend,
            resources=ResourceFacade(store=store, journal=backend.journal),
        )
    )

    outcome = await operations.reset_context(
        ContextIdentity("pot-1"), ResetContextRequest()
    )

    assert isinstance(outcome, Failure)
    assert outcome.error.code == "journal_capture_active"
    assert "journal-status" in outcome.error.recommended_next_action
    kept = backend.claim_query.entity_properties(pot_id="pot-1", entity_key="service:a")
    assert kept["summary"] == "kept"
    assert any(pot_root.rglob("*.txt"))


def test_remove_source_does_not_touch_resources(tmp_path) -> None:
    """``source remove`` is registration-only: documents stay until ``resource
    rm`` or pot teardown."""
    home = tmp_path / "home"
    resources = LocalResourceStore(home=home)
    service = LocalPotManagementService(
        store=LocalPotStore(home=home), backend=InMemoryGraphBackend()
    )
    pot = service.create_pot(name=POT_NAME, use=True)
    source = service.add_source(
        pot_id=pot.pot_id, kind="repo", location="github.com/acme/x"
    )
    pot_root = _seed_document(resources, pot.pot_id, tmp_path / "import")

    service.remove_source(pot_id=pot.pot_id, source_id=source.source_id)

    assert pot_root.is_dir()
    assert resources.list(pot_id=pot.pot_id, slug=DOC)
    assert service.list_sources(pot_id=pot.pot_id) == []


# --- the real local runtime -----------------------------------------------------


@pytest.fixture()
def runtime(tmp_path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("CONTEXT_ENGINE_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("CONTEXT_ENGINE_HOST_MODE", "in_process")
    composition = build_local_runtime(backend=InMemoryGraphBackend())
    _common.set_runtime(composition)
    yield composition
    composition.close()
    _common.set_json(False)


def _import(tmp_path: Path, *, text: str = "alpha") -> dict:
    _common.set_json(True)
    result = CliRunner().invoke(
        resource.resource_app,
        ["import", str(_write_document(tmp_path / "in", text=text)), "--doc", DOC],
    )
    assert result.exit_code == 0, result.stdout
    return json.loads(result.stdout)


def test_archive_purges_the_pots_documents(runtime, tmp_path) -> None:
    pot = runtime.root.pots.create_pot(name=POT_NAME, use=True)
    _import(tmp_path)
    pot_root = tmp_path / "home" / "resources" / pot_dir_name(pot.pot_id)
    assert any(pot_root.rglob("*.txt"))

    result = CliRunner().invoke(pots.pot_app, ["archive", POT_NAME, "--confirm"])

    assert result.exit_code == 0, result.stdout
    payload = json.loads(result.stdout)
    assert payload["archived"] is True
    assert payload["resources_purged"] is True
    assert not pot_root.exists()


def test_archive_of_a_journaling_pot_changes_nothing_and_keeps_it_usable(
    runtime, tmp_path
) -> None:
    pot = runtime.root.pots.create_pot(name=POT_NAME, use=True)
    _import(tmp_path)
    runtime.engine.backend.journal.activate(pot_id=pot.pot_id, rollback_enabled=True)
    pot_root = tmp_path / "home" / "resources" / pot_dir_name(pot.pot_id)

    result = CliRunner().invoke(pots.pot_app, ["archive", POT_NAME, "--confirm"])

    assert result.exit_code == 1, result.stdout
    assert json.loads(result.stdout)["code"] == "journal_capture_active"
    assert any(pot_root.rglob("*.txt"))
    (live,) = [p for p in runtime.root.pots.list_pots() if p.pot_id == pot.pot_id]
    assert not getattr(live, "archived", False)


def test_pot_reset_says_documents_were_cleared(runtime, tmp_path) -> None:
    runtime.root.pots.create_pot(name=POT_NAME, use=True)
    _import(tmp_path)
    _common.set_json(False)

    result = CliRunner().invoke(pots.pot_app, ["reset", POT_NAME, "--confirm"])

    assert result.exit_code == 0, result.stdout
    assert "stored documents" in result.stdout


def test_bare_search_reaches_ingested_documents(runtime, tmp_path) -> None:
    """A phrase lifted out of an ingested document is found by a bare search.

    Bare ``search`` resolves intent ``unknown``, whose families include both
    halves of a document: section summaries (``docs``) and chunk text
    (``resources``). The phrase here appears in the text and in no summary.
    """
    runtime.root.pots.create_pot(name=POT_NAME, use=True)
    _import(tmp_path, text="The limitation of liability cap is twelve months of fees.")

    envelope = _common.run_engine_operation(
        _common.get_engine_client(POT_NAME).search(
            EngineSearchRequest(query="limitation of liability cap")
        )
    )

    assert envelope.intent == "unknown"
    assert {"docs", "resources"} <= {report.include for report in envelope.coverage}
    hits = [item for item in envelope.items if item.include == "resources"]
    assert hits and hits[0].payload["doc"] == DOC


@pytest.mark.parametrize(
    ("profile", "with_embedder", "should_start"),
    [
        pytest.param("sqlite_fts", False, False, id="lexical"),
        pytest.param("qdrant_hybrid", False, False, id="hybrid-without-embedder"),
        pytest.param("qdrant_hybrid", True, True, id="hybrid-during-outage"),
    ],
)
def test_runtime_starts_no_thread_until_asked_and_closes_cleanly(
    tmp_path, monkeypatch, profile, with_embedder, should_start
) -> None:
    monkeypatch.setenv("CONTEXT_ENGINE_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("CONTEXT_ENGINE_HOST_MODE", "in_process")

    def offline(*args, **kwargs):
        raise QdrantError("controlled Qdrant outage")

    if profile == "sqlite_fts":
        index = SqliteFtsResourceIndex(home=tmp_path / "home")
    else:
        embedder = (
            SimpleNamespace(
                name="lifecycle-test",
                dimensions=3,
                embed=lambda _text: (1.0, 0.0, 0.0),
                embed_many=lambda texts: [(1.0, 0.0, 0.0) for _ in texts],
            )
            if with_embedder
            else None
        )
        index = QdrantHybridResourceIndex(
            home=tmp_path / "home",
            embedder=embedder,
            transport=SimpleNamespace(ensure_collection=offline),
        )
    monkeypatch.setattr("potpie.runtime.composition._resource_index", lambda: index)
    runtime = build_local_runtime(backend=InMemoryGraphBackend())
    drain = runtime.engine.resources.drain
    try:
        assert drain.running is False
        # Vector availability and background ownership differ during an outage:
        # a configured hybrid worker must remain alive so it can recover.
        assert index.capabilities().semantic is False
        runtime.start_background_work()
        runtime.start_background_work()
        assert drain.running is should_start

        runtime.close()
        runtime.close()
        assert drain.running is False
        assert not any(
            thread.name == drain.name and thread.is_alive()
            for thread in threading.enumerate()
        )
    finally:
        runtime.close()


# --- the agent-facing ``docs`` filter ------------------------------------------


def _agent_context(graph) -> AgentContextService:
    return AgentContextService(graph=graph, pots=MagicMock(), skills=MagicMock())


@pytest.mark.parametrize(
    ("include", "expected"),
    [
        (("docs",), ("docs", "resources")),
        (("Docs", "decisions"), ("docs", "decisions", "resources")),
        (("docs", "resources"), ("docs", "resources")),
        (("resources",), ("resources",)),
        ((), ()),
    ],
)
def test_docs_include_also_searches_document_text(include, expected) -> None:
    graph = MagicMock()

    _agent_context(graph).search(SearchRequest(pot_id="p", query="q", include=include))
    _agent_context(graph).resolve(ResolveRequest(pot_id="p", task="t", include=include))

    assert graph.search.call_args.args[0].include == expected
    assert graph.resolve.call_args.args[0].include == expected


# --- composition and diagnostics -------------------------------------------------


def test_an_unknown_index_profile_degrades_instead_of_breaking_every_command(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A typo still never answers as the default index: it reports itself."""
    monkeypatch.setenv("CONTEXT_ENGINE_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("CONTEXT_ENGINE_RESOURCE_INDEX", "sqlite_vec")
    composition = build_local_runtime(backend=InMemoryGraphBackend())
    try:
        status = composition.engine.resources.index_status(pot_id="p")
    finally:
        composition.close()

    assert status.ready is False
    assert "sqlite_vec" in (status.detail or "")


def test_doctor_reports_the_store_and_its_index(runtime, tmp_path) -> None:
    from potpie.cli import main as cli_main

    runtime.root.pots.create_pot(name=POT_NAME, use=True)
    _import(tmp_path)

    result = CliRunner().invoke(cli_main.app, ["--json", "doctor"])

    assert result.exit_code == 0, result.stdout
    payload = json.loads(result.stdout)
    assert payload["resources"]["available"] is True
    assert payload["resources"]["documents"] == 1
    assert payload["resource_index"]["available"] is True
    assert payload["resource_index"]["chunks"] == 1


def test_doctor_without_an_active_pot_reports_the_gap(runtime) -> None:
    from potpie.cli import main as cli_main

    result = CliRunner().invoke(cli_main.app, ["--json", "doctor"])

    assert result.exit_code == 0, result.stdout
    payload = json.loads(result.stdout)
    assert payload["resources"]["available"] is False
    assert "no active pot" in payload["resources"]["detail"]


@pytest.mark.anyio
async def test_daemon_shutdown_closes_the_drain_after_releasing_leases() -> None:
    """Leases first, so no operation is mid-write when the index closes; the
    close itself must never be what fails a shutdown."""
    from potpie.daemon import __main__ as daemon_main

    order: list[str] = []

    async def release() -> object:
        order.append("leases")
        return Success(None)

    class _Composition:
        def close(self) -> None:
            order.append("drain and index")
            raise RuntimeError("index already closed")

    outcome = await daemon_main._then_close_composition(release, _Composition())()

    assert outcome == Success(None)
    assert order == ["leases", "drain and index"]


@pytest.mark.integration
def test_embedded_graph_clients_close_before_temporary_storage_is_removed(
    monkeypatch, tmp_path
):
    import tempfile
    import time

    pytest.importorskip("redislite.falkordb_client")
    from potpie.daemon.process_liveness import pid_alive
    from potpie_context_engine.adapters.outbound.graph import falkordb_writer
    from tests.support.native_graph import EmbeddedServerLease

    with tempfile.TemporaryDirectory(dir=tmp_path) as directory:
        home = Path(directory)
        monkeypatch.setenv("CONTEXT_ENGINE_HOME", str(home))
        monkeypatch.setenv("CONTEXT_ENGINE_BACKEND", "falkordb_lite")
        monkeypatch.setenv("CONTEXT_ENGINE_RESOURCE_INDEX", "lexical")
        lease = EmbeddedServerLease()
        runtime = build_local_runtime()
        try:
            assert runtime.root.backend.provision().ok
            path = runtime.root.backend.settings.falkordb_lite_path()
            pids = {client.pid for client in falkordb_writer._OPEN_SERVERS[path]}
            assert pids and all(pid_alive(pid) for pid in pids)
        finally:
            runtime.close()
            stopped = lease.close()
        assert stopped == 1
        deadline = time.monotonic() + 5
        while any(pid_alive(pid) for pid in pids) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert home.is_dir()
        assert all(not pid_alive(pid) for pid in pids)
        assert path not in falkordb_writer._OPEN_SERVERS
    assert not home.exists()


def _dependency(target: str) -> dict:
    return {
        "operations": [
            {
                **DEPENDENCY["operations"][0],
                "object": {"key": target, "type": "Service"},
                "description": f"service:checkout depends on {target}",
            }
        ]
    }


DEPENDENCY = {
    "operations": [
        {
            "op": "link_entities",
            "subgraph": "infra_topology",
            "subject": {"key": "service:checkout", "type": "Service"},
            "predicate": "DEPENDS_ON",
            "object": {"key": "service:ledger", "type": "Service"},
            "truth": "source_observation",
            "evidence": [{"source_ref": "repo:manifest"}],
            "description": "service:checkout depends on service:ledger",
        }
    ]
}


def _set_origin(checkout: str, remote: str) -> None:
    import subprocess

    subprocess.run(  # noqa: S603, S607
        ["git", "remote", "set-url", "origin", remote], cwd=checkout, check=True
    )


def _git_checkout(path: Path, remote: str) -> Path:
    import subprocess

    path.mkdir(parents=True)
    for args in (["init", "-q"], ["remote", "add", "origin", remote]):
        subprocess.run(["git", *args], cwd=path, check=True)  # noqa: S603, S607
    return path


@pytest.mark.parametrize(
    "registered",
    [
        "remote",
        "checkout path",
        "moved checkout",
        "changed origin",
        "changed twice",
        "changed twice, then moved",
        "changed twice, then moved, latest also registered",
    ],
)
def test_a_repository_removed_from_the_pot_hides_what_was_written_from_it(
    runtime, monkeypatch, tmp_path, registered
) -> None:
    """A write from inside a checkout records its repository, whether the pot
    was inferred or named with --pot; ``source remove`` hides what it knows
    from the pot's reads, however the source was registered, and ``source
    add`` shows it again."""
    pots_service = runtime.root.pots
    pot = pots_service.create_pot(name=POT_NAME, use=True)
    remote = "https://github.com/acme/checkout.git"
    location = (
        remote
        if registered == "remote"
        else str(_git_checkout(tmp_path / "Checkout", remote))
    )
    source = pots_service.add_source(pot_id=pot.pot_id, kind="repo", location=location)
    # After registration the checkout moves away, or points at another remote:
    # removal still names the repository its writes recorded.
    if registered == "moved checkout":
        Path(location).rename(tmp_path / "Moved")
    if registered == "changed origin" or registered.startswith("changed twice"):
        _set_origin(location, "https://github.com/acme/new.git")
    monkeypatch.setattr(
        _common, "current_repo_identity_for_cli", lambda: "github.com/acme/checkout"
    )
    monkeypatch.setattr(
        _common, "_current_remote_repo_key", lambda: "github.com/acme/checkout"
    )
    inferred = _common.get_engine_client(None)
    named = _common.get_engine_client(POT_NAME)
    _common.run_engine_operation(inferred.mutate(MutateRequest(mutation=DEPENDENCY)))
    if registered.startswith("changed twice"):
        # The second write is made while the checkout names an intermediate
        # remote, which it no longer names when the source is removed.
        monkeypatch.setattr(
            _common, "_current_remote_repo_key", lambda: "github.com/acme/new"
        )
        named = _common.get_engine_client(POT_NAME)
    _common.run_engine_operation(
        named.mutate(MutateRequest(mutation=_dependency("service:audit")))
    )
    if registered.startswith("changed twice"):
        _set_origin(location, "https://github.com/acme/latest.git")

    def shown() -> set[str]:
        read = repr(
            _common.run_engine_operation(inferred.graph_slice(GraphSliceRequest()))
        )
        return {key for key in ("service:ledger", "service:audit") if key in read}

    assert shown() == {"service:ledger", "service:audit"}
    if registered.endswith("latest also registered"):
        # Another source names the checkout's latest remote: removing the
        # checkout hides only what that source does not still show.
        pots_service.add_source(
            pot_id=pot.pot_id, kind="repo", location="https://github.com/acme/latest"
        )
    pots_service.remove_source(pot_id=pot.pot_id, source_id=source.source_id)
    assert shown() == set()
    # Added back where the repository now is: by its remote once the
    # checkout no longer names it.
    readded = (
        location
        if registered in ("remote", "checkout path")
        or registered.startswith("changed twice")
        else remote
    )
    if registered.startswith("changed twice, then moved"):
        # Added from where the checkout now is, it is a new source: nothing
        # the old one's removal hid comes back by sharing a remote with it.
        moved = str(Path(location).rename(tmp_path / "Moved"))
        pots_service.add_source(pot_id=pot.pot_id, kind="repo", location=moved)
        assert shown() == set()
        # Only adding the removed location back restores it.
    restored = pots_service.add_source(pot_id=pot.pot_id, kind="repo", location=readded)
    assert shown() == {"service:ledger", "service:audit"}
    # Removed again: the restored source still hides everything.
    pots_service.remove_source(pot_id=pot.pot_id, source_id=restored.source_id)
    assert shown() == set()


def test_only_a_remote_origin_names_a_repository(tmp_path) -> None:
    """A path origin names no repository: two that differ only by case would
    otherwise fold into one name."""
    from potpie_context_engine.domain.git_probe import current_remote_repository

    https = _git_checkout(tmp_path / "a", "https://github.com/acme/Checkout.git")
    upper = _git_checkout(tmp_path / "b", "/srv/git/Checkout.git")
    lower = _git_checkout(tmp_path / "c", "/srv/git/checkout.git")

    assert current_remote_repository(https) == "github.com/acme/checkout"
    assert current_remote_repository(upper) is None
    assert current_remote_repository(lower) is None
    relative = _git_checkout(tmp_path / "d", "repos/Origin")
    assert current_remote_repository(relative) is None


def test_restoring_one_checkout_leaves_another_removed_checkouts_writes_hidden(
    tmp_path,
) -> None:
    """Two checkouts that came to share a remote were both removed: adding one
    back restores its own earlier names only, not the other's."""
    store = LocalPotStore(home=tmp_path / "home")
    checkouts = {}
    for name in ("a", "b"):
        path = str(
            _git_checkout(tmp_path / name, f"https://github.com/acme/{name}-old")
        )
        source = store.add_source(pot_id="pot", kind="repo", location=path)
        store.note_repository_written(pot_id="pot", repo=f"github.com/acme/{name}-old")
        _set_origin(path, "https://github.com/acme/latest")
        checkouts[name] = (path, source["source_id"])
    for _, source_id in checkouts.values():
        store.remove_source(pot_id="pot", source_id=source_id)
    assert set(store.hidden_repositories(pot_id="pot")) >= {
        "github.com/acme/a-old",
        "github.com/acme/b-old",
    }

    store.add_source(pot_id="pot", kind="repo", location=checkouts["a"][0])

    hidden = set(store.hidden_repositories(pot_id="pot"))
    assert "github.com/acme/a-old" not in hidden
    assert "github.com/acme/b-old" in hidden
    # A different checkout on the shared remote is a new source: it restores
    # neither removal's earlier names, however often it is added.
    other = str(_git_checkout(tmp_path / "c", "https://github.com/acme/latest"))
    for _ in range(2):
        store.add_source(pot_id="pot", kind="repo", location=other)
    assert "github.com/acme/b-old" in set(store.hidden_repositories(pot_id="pot"))
    # The removed location itself still restores, whenever it is added back.
    store.add_source(pot_id="pot", kind="repo", location=checkouts["b"][0])
    assert "github.com/acme/b-old" not in set(store.hidden_repositories(pot_id="pot"))


def test_a_directory_reused_for_another_repository_restores_nothing(tmp_path) -> None:
    """A removed checkout's directory now holds a different repository: adding
    it back is a new source and restores none of the old history. Once the
    directory holds nothing (the checkout moved away), adding the location
    back restores it."""
    import shutil

    store = LocalPotStore(home=tmp_path / "home")
    path = str(_git_checkout(tmp_path / "repo", "https://github.com/acme/old"))
    source = store.add_source(pot_id="pot", kind="repo", location=path)
    store.note_repository_written(pot_id="pot", repo="github.com/acme/old")
    store.remove_source(pot_id="pot", source_id=source["source_id"])
    assert "github.com/acme/old" in store.hidden_repositories(pot_id="pot")

    shutil.rmtree(path)
    _git_checkout(Path(path), "https://github.com/acme/other")
    replaced = store.add_source(pot_id="pot", kind="repo", location=path)
    assert "github.com/acme/old" in store.hidden_repositories(pot_id="pot")

    store.remove_source(pot_id="pot", source_id=replaced["source_id"])
    shutil.rmtree(path)
    store.add_source(pot_id="pot", kind="repo", location=path)
    assert "github.com/acme/old" not in store.hidden_repositories(pot_id="pot")
