"""Persist retryable record requests through the shared graph workbench."""

from __future__ import annotations

import hashlib
from dataclasses import asdict

from potpie_context_engine.core.graph_plans import GraphMutationPlanStatus
from potpie_context_engine.core.mutation_execution import request_fingerprint
from potpie_context_engine.core.mutation_state import _plan_for_idempotency_key
from potpie_context_engine.core.ports.agent_context import RecordReceipt, RecordRequest
from potpie_context_engine.core.semantic_mutations import SemanticMutationRequest
from potpie_context_engine.core.workbench_service import GraphWorkbenchService

# Plans that ended without writing anything and are safe to propose again.
_RETRYABLE_STATUSES = frozenset(
    {GraphMutationPlanStatus.conflict.value, GraphMutationPlanStatus.expired.value}
)
# Each attempt is one lost race; a small cap bounds a pot under constant churn.
_MAX_ATTEMPTS = 5


def record_once(
    request: RecordRequest,
    semantic: SemanticMutationRequest,
    *,
    source_id: str,
    workbench: GraphWorkbenchService | None,
    legacy: tuple[str, SemanticMutationRequest] | None = None,
) -> RecordReceipt:
    """Reuse the stored lowering and apply receipt, including after a restart.

    A data-plane service constructed alone has no durable plan store. Refuse an
    explicit retry guarantee there instead of silently applying the write again.
    ``build_graph_runtime`` wires the same workbench used by propose/commit.
    """
    if workbench is None:
        raise ValueError(
            "record idempotency requires a plan store; construct the service with "
            "build_graph_runtime"
        )
    if legacy is not None and _matches_legacy(request, legacy[1], workbench):
        # Before automatic keys covered details, this record was proposed
        # under an older key. Keep using that identity, saved or still pending,
        # so the same record never runs under two keys.
        source_id, semantic = legacy
    payload = _payload(request, semantic)
    key = semantic.idempotency_key
    # Callers may choose any key, so derived keys carry a digest of the
    # original key: no ordinary key collides with one by accident.
    retry_tag = hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]
    for attempt in range(_MAX_ATTEMPTS):
        # An idempotency key stays bound to its plan forever. When that plan
        # lost a race (conflict) or timed out (expired) with nothing written,
        # the same record moves on to a derived key. A later retry walks the
        # same keys and finds whichever attempt landed.
        payload["idempotency_key"] = (
            f"{key}:attempt:{attempt}:{retry_tag}" if attempt else key
        )
        proposal = workbench.propose(
            payload, pot_id=request.pot_id, approved_by=semantic.approved_by
        )
        record = workbench.plan_store.get(
            pot_id=request.pot_id, plan_id=proposal.plan_id
        )
        replay = False
        result = proposal
        if proposal.ok or (record is not None and record.prepared is not None):
            # Workflow errors can outlive a completed graph write. Only receipt
            # authority establishes a duplicate; the coordinator owns safe retries.
            result = workbench.commit_status(proposal.plan_id, pot_id=request.pot_id)
            replay = result.ok and result.status == "committed"
            if not replay:
                result = workbench.commit(proposal.plan_id, pot_id=request.pot_id)
        if result.ok or result.status not in _RETRYABLE_STATUSES:
            break
        # Only receipt authority says whether a write landed: the plan can read
        # conflict after its write completed, or after another caller finished
        # a stale commit of it. Either way the record is already saved.
        landed = workbench.commit_status(proposal.plan_id, pot_id=request.pot_id)
        if landed.ok and landed.status == "committed":
            result, replay = landed, True
            break
        # A plan taken over from a stale commit keeps that attempt's id; the
        # earlier caller may still write, so a fresh plan could write twice.
        # Atomically refused applies and never-started plans clear or lack it.
        ended = workbench.plan_store.get(
            pot_id=request.pot_id, plan_id=proposal.plan_id
        )
        if ended is not None and ended.status == GraphMutationPlanStatus.committed:
            # A stale write finished and was reconciled after the query above.
            result = workbench.commit_status(proposal.plan_id, pot_id=request.pot_id)
            replay = result.ok and result.status == "committed"
            break
        if (
            ended is None
            or ended.status not in _RETRYABLE_STATUSES
            or ended.commit_attempt_id is not None
        ):
            break
    accepted = result.ok and result.status == "committed"
    subgraphs = sorted({op.subgraph for op in semantic.operations if op.subgraph})
    return RecordReceipt(
        pot_id=request.pot_id,
        record_type=request.record_type.strip().lower(),
        accepted=accepted,
        record_id=source_id,
        status=("duplicate" if replay else "recorded") if accepted else "rejected",
        mutations_applied=len(semantic.operations) if accepted and not replay else 0,
        detail=result.detail,
        metadata={
            "plan_id": result.plan_id,
            "mutation_id": getattr(result, "mutation_id", None),
            "graph_contract_version": result.graph_contract_version,
            "ontology_version": result.ontology_version,
            "claim_keys": list(result.claim_keys),
            "subgraph": subgraphs[0] if subgraphs else None,
            "subgraphs": subgraphs,
            "truth": semantic.operations[0].truth,
            "risk": result.risk,
            "auto_committed": accepted,
        },
    )


def _payload(request: RecordRequest, semantic: SemanticMutationRequest) -> dict:
    return {
        "pot_id": request.pot_id,
        "idempotency_key": semantic.idempotency_key,
        "created_by": asdict(semantic.created_by),
        "operations": [dict(op.raw) for op in semantic.operations],
    }


def _matches_legacy(request, semantic, workbench) -> bool:
    """Whether an identical record was proposed under its pre-upgrade key."""
    existing = _plan_for_idempotency_key(
        workbench.plan_store,
        pot_id=request.pot_id,
        idempotency_key=semantic.idempotency_key,
    )
    return existing is not None and request_fingerprint(
        existing.original_payload
    ) == request_fingerprint(_payload(request, semantic))
