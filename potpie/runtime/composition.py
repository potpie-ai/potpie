"""Explicit Potpie composition for root services and the local engine boundary."""

from __future__ import annotations

import contextlib
import os
import threading
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from potpie.auth.adapters.local_identity import LocalAuthService
from potpie.config.local import LocalConfigService
from potpie.config.local_paths import default_home
from potpie.config.settings import SettingsResolver
from potpie.daemon.lifecycle import Daemon
from potpie.pots.local_service import (
    LocalPotManagementService,
)
from potpie.pots.local_store import LocalPotStore
from potpie.runtime.coordinator import OperationCoordinator
from potpie.runtime.root_services import (
    LedgerService,
    PotResourceService,
    RootRuntimeServices,
)
from potpie.setup.data_migrations import HomeMigrator
from potpie.setup.flat_file_state import FlatFileStateStore
from potpie.setup.local_installer import (
    LocalInstaller,
)
from potpie.setup.orchestrator import (
    DefaultSetupOrchestrator,
)
from potpie.skills.harnesses import HARNESS_LAYOUTS
from potpie.skills.manager import DefaultSkillManager
from potpie.skills.targets import AgentTarget
from potpie_context_engine.adapters.outbound.graph.backends import build_backend
from potpie_context_engine.adapters.outbound.ledger.cursor_store import (
    LocalLedgerCursorStore,
)
from potpie_context_engine.adapters.outbound.ledger.managed_client import (
    ManagedEventLedgerClient,
)
from potpie_context_engine.bootstrap.logging_setup import configure_logging
from potpie_context_engine.bootstrap.observability_context import correlation_scope
from potpie_context_engine.bootstrap.observability_runtime import set_observability
from potpie_context_engine.bootstrap.observability_wiring import default_observability
from potpie_context_engine.core.lifecycle import default_setup_backend
from potpie_context_engine.core.reconciliation_config import ReconciliationConfig
from potpie_context_engine.core.reconciliation_flags import (
    reconciliation_config_from_env,
)
from potpie_context_engine.domain.ports.ledger.client import EventLedgerClientPort
from potpie_context_engine.domain.ports.observability import ObservabilityPort
from potpie_context_engine.domain.ports.provisioning import ProvisionableGraphBackend

if TYPE_CHECKING:
    from potpie.runtime.local_engine import (
        LocalEngineServices,
        LocalGraphMetadataOperationHandler,
    )
    from potpie_context_engine.api import GraphDefinition


class LocalRuntimeComposition:
    """One explicit composition with separate product and engine service groups.

    The root services exist from the start. The engine services (the graph
    runtime, the resource store and index, the agent-context reader) are
    composed on first use of :attr:`engine` or :attr:`graph_metadata`, and
    their modules are imported then. A CLI command that only uses root
    services, with the daemon serving the engine, never loads them.

    Building the engine starts no thread. A process that serves engine
    operations (the daemon, or an in-process engine client) calls
    :meth:`start_background_work` once, and :meth:`close` on its way out; a CLI
    that only uses root services never starts the resource-index drain at all.
    """

    __slots__ = (
        "root",
        "coordinator",
        "_compose_engine",
        "_engine",
        "_graph_metadata",
        "_engine_lock",
    )

    def __init__(
        self,
        *,
        root: RootRuntimeServices,
        coordinator: OperationCoordinator,
        compose_engine: Callable[[], LocalEngineServices],
    ) -> None:
        self.root = root
        self.coordinator = coordinator
        self._compose_engine = compose_engine
        self._engine: LocalEngineServices | None = None
        self._graph_metadata: LocalGraphMetadataOperationHandler | None = None
        self._engine_lock = threading.Lock()

    @property
    def engine(self) -> LocalEngineServices:
        engine = self._engine
        if engine is None:
            with self._engine_lock:
                engine = self._engine
                if engine is None:
                    engine = self._engine = self._compose_engine()
        return engine

    @property
    def graph_metadata(self) -> LocalGraphMetadataOperationHandler:
        handler = self._graph_metadata
        if handler is None:
            from potpie.runtime.local_engine import LocalGraphMetadataOperationHandler

            engine = self.engine
            with self._engine_lock:
                handler = self._graph_metadata
                if handler is None:
                    handler = LocalGraphMetadataOperationHandler(engine)
                    self._graph_metadata = handler
        return handler

    def start_background_work(self) -> None:
        """Start the resource-index drain. Idempotent; a lexical index has none."""
        resources = self.engine.resources
        drain = getattr(resources, "drain", None)
        if drain is not None:
            drain.start()

    def close(self) -> None:
        """Stop the drain thread and close the index database. Idempotent.

        An engine that was never composed opened nothing, so there is nothing
        to close and closing does not compose it.
        """
        engine = self._engine
        resources = engine.resources if engine is not None else None
        if resources is None:
            return
        drain = getattr(resources, "drain", None)
        if drain is not None:
            drain.stop()
        close_index = getattr(resources.index, "close", None)
        if callable(close_index):
            close_index()


def default_backend_profile() -> str:
    """Env, then the ``backend`` setup saved in ``config.json``, then the default.

    The config step keeps a daemon started without the variable, after a reboot
    or by a command on demand, on the backend the user set up, instead of an
    empty graph on the platform default.
    """
    for env_name in ("CONTEXT_ENGINE_BACKEND", "GRAPH_DB_BACKEND"):
        profile = (os.getenv(env_name) or "").strip().lower()
        if profile:
            return profile
    configured = (LocalConfigService().get("backend") or "").strip().lower()
    return configured or default_setup_backend()


def local_config_service() -> LocalConfigService:
    """The ``config.json`` service alone, without building a runtime."""
    return LocalConfigService()


def default_host_mode() -> str:
    mode = (os.getenv("CONTEXT_ENGINE_HOST_MODE") or "daemon").strip().lower()
    if mode not in {"daemon", "in_process"}:
        raise ValueError(
            "invalid CONTEXT_ENGINE_HOST_MODE="
            f"{mode!r}; expected 'daemon' or 'in_process'"
        )
    return mode


def _resource_index(home: Path) -> Any:
    """The configured retrieval index, or a labelled ``none`` index on a typo.

    An unknown profile still never answers as the default: the ``none`` index
    reports ``ready=False`` with the refusal in ``resource index status``,
    ``doctor`` and every import. It just does not take down every other
    command, including the ``config set resource_index`` that would fix it.
    """
    from potpie_context_engine.adapters.outbound.resources.index import (
        NullResourceIndex,
        build_resource_index,
        default_resource_index_profile,
    )
    from potpie_context_engine.core.ports.resource_index import ResourceIndexError

    try:
        return build_resource_index(default_resource_index_profile(home), home=home)
    except ResourceIndexError as exc:
        repair = (
            f" {exc.recommended_next_action}" if exc.recommended_next_action else ""
        )
        return NullResourceIndex(detail=f"{exc}.{repair}")


def build_local_runtime(
    *,
    backend: ProvisionableGraphBackend | None = None,
    profile: str = "local",
    ledger_client: EventLedgerClientPort | None = None,
    observability: ObservabilityPort | None = None,
    reconciliation_config: ReconciliationConfig | None = None,
    settings: Any = None,
    definition: GraphDefinition | None = None,
) -> LocalRuntimeComposition:
    """Compose root product services and context services without a host façade.

    ``definition`` is the graph contract the runtime serves. Left unset, it is
    the default definition, extended with the protocol ontology only when the
    ``graph.protocols`` config key is on; an explicit value always wins.

    The root services are built here. The engine services are built on first
    use (see :class:`LocalRuntimeComposition`), from the backend, home,
    reconciliation config, ``graph.protocols`` setting and code index profile
    read here, so a daemon serves the settings it started with until it
    restarts.
    """

    configure_logging()
    set_observability(observability or default_observability())
    with correlation_scope(source="local_runtime"):
        selected_backend = backend or build_backend(
            default_backend_profile(), settings=settings
        )
        if not isinstance(selected_backend, ProvisionableGraphBackend):
            raise TypeError(
                "local runtime backend must implement deployment provisioning; "
                "use build_graph_runtime for runtime-only backends"
            )
        pot_store = LocalPotStore()
        reconciliation = reconciliation_config or reconciliation_config_from_env()
        home = default_home()
        config = LocalConfigService()
        # Protocols are opt-in, and the key is read once per composition.
        protocols = definition is None and config.graph_protocols_enabled()

        pots = LocalPotManagementService(store=pot_store, backend=selected_backend)
        settings = SettingsResolver(config=config, pots=pots)
        code_index_profile = settings.resolve("search.code.profile").value
        skills = DefaultSkillManager(
            targets={agent: AgentTarget(agent=agent) for agent in HARNESS_LAYOUTS}
        )

        daemon = Daemon(in_process=(default_host_mode() != "daemon"))
        installer = LocalInstaller()
        auth = LocalAuthService()
        setup = DefaultSetupOrchestrator(
            config=config,
            installer=installer,
            backend=selected_backend,
            pots=pots,
            state_store=FlatFileStateStore(),
            migrator=HomeMigrator(home=home),
            daemon=daemon,
            auth=auth,
            skills=skills,
        )
        ledger = LedgerService(
            client=ledger_client or ManagedEventLedgerClient(),
            cursors=LocalLedgerCursorStore(),
        )

    def compose_engine() -> LocalEngineServices:
        from potpie.agent_context import AgentContextService
        from potpie.runtime.commit_access import (
            authorize_local_commit,
            local_commit_actor,
            local_commit_host,
        )
        from potpie.runtime.local_engine import LocalEngineServices
        from potpie_context_engine.adapters.outbound.code import build_code_index
        from potpie_context_engine.adapters.outbound.graph.inbox_stores import (
            LocalJsonGraphInboxStore,
        )
        from potpie_context_engine.adapters.outbound.graph.local_commit_mirror import (
            LocalCommitMirror,
        )
        from potpie_context_engine.adapters.outbound.graph.local_rollback_previews import (
            LocalRollbackPreviews,
        )
        from potpie_context_engine.adapters.outbound.graph.plan_stores import (
            LocalSqliteGraphPlanStore,
        )
        from potpie_context_engine.adapters.outbound.resources import (
            LocalResourceStore,
        )
        from potpie_context_engine.adapters.outbound.resources.index import (
            ResourceIndexDrain,
        )
        from potpie_context_engine.adapters.outbound.session.injection_ledger import (
            LocalInjectionLedger,
        )
        from potpie_context_engine.api import (
            DEFAULT_GRAPH_DEFINITION,
            protocols_definition,
        )
        from potpie_context_engine.application.services.nudge_service import (
            NudgeService,
        )
        from potpie_context_engine.application.services.resource_facade import (
            ResourceFacade,
        )
        from potpie_context_engine.core.coherence import assert_runtime_coherence
        from potpie_context_engine.core.runtime import build_graph_runtime

        with (
            correlation_scope(source="local_runtime"),
            contextlib.ExitStack() as on_failure,
        ):
            graph_definition = definition
            if graph_definition is None:
                graph_definition = (
                    protocols_definition() if protocols else DEFAULT_GRAPH_DEFINITION
                )
            # Document payloads live outside the graph, under the same home. The
            # index over them is built before the runtime because the read trunk
            # answers the ``resources`` include family from it; one instance, so
            # an import is visible to the very next search.
            # Every store uses the home captured above, even if
            # CONTEXT_ENGINE_HOME has changed since the runtime was built.
            resource_store = LocalResourceStore(home=home)
            resource_index = _resource_index(home)
            # The next use composes again after a failure, so a failed attempt
            # closes the index it opened instead of leaving it to leak.
            close_index = getattr(resource_index, "close", None)
            if callable(close_index):
                on_failure.callback(close_index)
            resource_drain = ResourceIndexDrain(index=resource_index)
            graph_runtime = build_graph_runtime(
                selected_backend,
                LocalSqliteGraphPlanStore(home=home),
                LocalJsonGraphInboxStore(home=home),
                graph_definition,
                reconciliation_config=reconciliation,
                resource_index=resource_index,
                resource_store=resource_store,
                code_index=build_code_index(code_index_profile),
                # Commit history: a rebuildable listing index and server-held
                # rollback previews beside the graph, both under this home. Who
                # may read or roll back is decided per typed operation
                # (commit_access).
                commit_mirror=LocalCommitMirror(home / "graph_commits.sqlite"),
                preview_store=LocalRollbackPreviews(home / "rollback_previews.sqlite"),
                commit_host=local_commit_host(home),
                commit_actor=local_commit_actor,
                commit_authorize=authorize_local_commit,
            )
            graph = graph_runtime.graph
            graph_workbench = graph_runtime.workbench
            assert_runtime_coherence(
                reader_backed_includes=graph.backed_includes,
                definition=graph_definition,
            )
            # An import writes both halves -- bytes here, structure through the
            # graph's write door -- and reads claims back to see what landed.
            resources = ResourceFacade.from_runtime(
                graph_runtime,
                store=resource_store,
                index=resource_index,
                drain=resource_drain,
            )
            agent_context = AgentContextService(
                graph=graph,
                pots=pots,
                skills=skills,
                profile=profile,
                workbench=graph_workbench,
                settings=settings,
                daemon=daemon,
            )
            nudge = NudgeService(
                graph=graph, ledger=LocalInjectionLedger(home / "nudge_sessions.json")
            )
            services = LocalEngineServices(
                pots=pots,
                agent_context=agent_context,
                graph=graph,
                graph_workbench=graph_workbench,
                backend=selected_backend,
                nudge=nudge,
                resources=resources,
            )
            on_failure.pop_all()
            return services

    return LocalRuntimeComposition(
        root=RootRuntimeServices(
            pots=PotResourceService(pots),
            backend=selected_backend,
            auth=auth,
            config=config,
            daemon=daemon,
            installer=installer,
            ledger=ledger,
            setup=setup,
            skills=skills,
            profile=profile,
        ),
        coordinator=OperationCoordinator(),
        compose_engine=compose_engine,
    )


__all__ = [
    "LocalRuntimeComposition",
    "build_local_runtime",
    "default_backend_profile",
    "local_config_service",
    "default_host_mode",
]
