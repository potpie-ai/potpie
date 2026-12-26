"""Default implementation hook used by ``potpie_context_engine.core.build_graph_runtime``."""

from __future__ import annotations

from typing import Any

from potpie_context_engine.core.definition import GraphDefinition
from potpie_context_engine.core.mutation_policy import GraphMutationPolicy
from potpie_context_engine.core.ports.graph.backend import GraphBackend
from potpie_context_engine.core.reconciliation_config import ReconciliationConfig
from potpie_context_engine.core.reconciliation_flags import (
    reconciliation_config_from_env,
)
from potpie_context_engine.core.workbench_service import GraphWorkbenchService

from potpie_context_engine.application.services.graph_service import DefaultGraphService


def build_graph_service(
    *,
    backend: GraphBackend,
    definition: GraphDefinition,
    policy: GraphMutationPolicy,
    reconciliation_config: ReconciliationConfig | None = None,
    resource_index: Any = None,
    resource_store: Any = None,
    code_index: Any = None,
    record_workbench: GraphWorkbenchService | None = None,
) -> DefaultGraphService:
    return DefaultGraphService(
        backend=backend,
        record_workbench=record_workbench,
        definition=definition,
        policy=policy,
        reconciliation_config=(
            reconciliation_config or reconciliation_config_from_env()
        ),
        # A ``ResourceIndexPort``, or ``None`` where the host has no document
        # store: the ``resources`` family then answers ``match_mode="disabled"``
        # rather than disappearing from the contract.
        resource_index=resource_index,
        code_index=code_index,
        **({"resource_store": resource_store} if resource_store is not None else {}),
    )


__all__ = ["build_graph_service"]
