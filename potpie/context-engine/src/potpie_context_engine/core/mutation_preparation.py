"""Validate, lower and reserve one immutable mutation intent."""

from __future__ import annotations

import hashlib
import uuid
from collections.abc import Callable, Mapping
from dataclasses import replace
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from functools import partial
from typing import Any

from potpie_context_engine.core.graph_contract import (
    MutationRisk,
)
from potpie_context_engine.core.graph_plans import (
    GraphMutationApproval,
    GraphMutationDiff,
    GraphMutationPlanRecord,
    GraphMutationPlanStatus,
    GraphMutationProposal,
    provenance_context_to_dict,
)
from potpie_context_engine.core.semantic_mutations import (
    SemanticMutationParseError,
    SemanticMutationRequest,
    SemanticOperationResolver,
)

from .graph_mutations import ProvenanceContext
from .claim_preparation import prepare_claim_assertions
from .repository_visibility import (
    HiddenFromWriter,
    guard_writes,
    record_sources,
    writing,
)
from .reconciliation_validation import validate_mutation_batch
from .errors import MutationBatchValidationError
from .claim_lifecycle import ClaimLifecycleConflict
from .semantic_mutations import SemanticMutationValidationIssue
from .mutation_execution import (
    PreparedMutation,
    batch_fingerprint,
    request_fingerprint as _request_fingerprint,
)

from .mutation_state import (
    _CONFLICT_NEXT_ACTION,
    _commit_next_action,
    _conflict_message,
    _expected_versions,
    _hidden_from_writer,
    _lowered_operation_summary,
    _plan_for_idempotency_key,
    _proposal_from_record,
    _rejected_operation_summaries,
    _status_for_proposal,
    _subgraph_versions,
    _shown_to_writer,
    _version_conflict,
    _writer_of,
)
from .mutation_workflow import MutationWorkflow


@writing()
def propose_mutation(
    self: MutationWorkflow,
    payload: Mapping[str, Any],
    *,
    pot_id: str,
    ttl_seconds: int | None = None,
    approved_by: str | None = None,
    provenance_context: ProvenanceContext | None = None,
    resolve_operations: SemanticOperationResolver | None = None,
) -> GraphMutationProposal:
    """Validate, lower, diff, and persist a mutation plan without writing.

    ``approved_by`` pre-approves the plan: a medium-risk batch validates as
    ``validated`` rather than ``review_required`` and the approval is stored
    on the record, so the commit that follows needs no approval of its own.
    Without it every medium-risk write was three calls — propose, a commit
    refused for want of approval, and the commit again with the flag.
    """
    now = datetime.now(timezone.utc)
    plan_id = f"mutation-plan:{uuid.uuid4().hex[:12]}"
    mutation_id = uuid.uuid4().hex
    approver = (approved_by or "").strip() or None
    current_versions = _subgraph_versions(self.backend, pot_id)
    expected_versions = _expected_versions(payload, current_versions)
    conflict = _version_conflict(expected_versions, current_versions)
    expires_at = now + timedelta(
        seconds=max(1, int(ttl_seconds or self.default_plan_ttl_seconds))
    )
    retry = partial(
        propose_mutation,
        self,
        payload,
        pot_id=pot_id,
        ttl_seconds=ttl_seconds,
        approved_by=approved_by,
        provenance_context=provenance_context,
        resolve_operations=resolve_operations,
    )
    payload_with_pot = deepcopy(dict(payload))
    payload_with_pot["pot_id"] = pot_id
    # This reserved fingerprint input is written only from trusted host context.
    # A model/JSON caller cannot supply or replace ingestion provenance.
    payload_with_pot.pop("_trusted_provenance", None)
    if provenance_context is not None:
        payload_with_pot["_trusted_provenance"] = provenance_context_to_dict(
            provenance_context
        )

    idempotency_key = str(payload.get("idempotency_key") or "").strip()
    if idempotency_key:
        matching = _plan_for_idempotency_key(
            self.plan_store, pot_id=pot_id, idempotency_key=idempotency_key
        )
        while matching is not None and _hidden_from_writer(self, matching):
            # Someone else's plan holds the key, and this caller may not learn
            # of it: the write goes on under a key of the caller's own, or the
            # next one if a hidden plan was saved under that too.
            idempotency_key = _own_key(self, idempotency_key, pot_id)
            payload_with_pot["idempotency_key"] = idempotency_key
            matching = _plan_for_idempotency_key(
                self.plan_store, pot_id=pot_id, idempotency_key=idempotency_key
            )
        if matching is not None:
            if _request_fingerprint(matching.original_payload) == _request_fingerprint(
                payload_with_pot
            ):
                return _proposal_from_record(
                    _shown_to_writer(self, matching),
                    ok=matching.status
                    not in {"invalid", "conflict", "error", "expired", "abandoned"},
                    recommended_next_action=(
                        "Reuse the existing plan_id; conflict or expiry requires a new idempotency_key."
                    ),
                )
            else:
                issue = {
                    "code": "idempotency_key_reused",
                    "message": (
                        f"idempotency_key {idempotency_key!r} is already bound to "
                        f"plan {matching.plan_id!r} with different content"
                    ),
                    "severity": "error",
                    "op_index": None,
                }
                record = GraphMutationPlanRecord(
                    plan_id=plan_id,
                    pot_id=pot_id,
                    status=GraphMutationPlanStatus.invalid.value,
                    risk=MutationRisk.low.value,
                    created_at=now,
                    expires_at=expires_at,
                    original_payload=payload_with_pot,
                    validation_issues=(issue,),
                    rejected_ops=(issue,),
                    expected_subgraph_versions=expected_versions,
                    current_subgraph_versions=current_versions,
                    detail=issue["message"],
                )
                # Saved without the key, but with its source.
                record, _ = _persist_preparation(self, record, "")
                return _proposal_from_record(
                    record,
                    ok=False,
                    recommended_next_action="Use a new idempotency_key for different content.",
                )

    try:
        request = SemanticMutationRequest.parse(
            payload,
            pot_id=pot_id,
            allow_review_required=approver is not None,
            approved_by=approver,
            provenance_context=provenance_context,
            operations=(
                tuple(resolve_operations()) if resolve_operations is not None else None
            ),
        )
    except SemanticMutationParseError as exc:
        issue = {
            "code": "invalid_mutation_payload",
            "message": str(exc),
            "severity": "error",
            "op_index": None,
        }
        record = GraphMutationPlanRecord(
            plan_id=plan_id,
            pot_id=pot_id,
            status=GraphMutationPlanStatus.invalid.value,
            risk=MutationRisk.low.value,
            created_at=now,
            expires_at=expires_at,
            original_payload=payload_with_pot,
            validation_issues=(issue,),
            rejected_ops=(issue,),
            expected_subgraph_versions=expected_versions,
            current_subgraph_versions=current_versions,
            detail=str(exc),
        )
        return _save_proposal(
            self,
            record,
            idempotency_key,
            recommended_next_action="Fix the mutation JSON and use a new idempotency_key.",
            retry=retry,
        )

    semantic_plan = self.validator(request)
    status = _status_for_proposal(semantic_plan, conflict=bool(conflict))
    if (
        status == GraphMutationPlanStatus.validated.value
        and not self.policy.allow_auto_commit
    ):
        status = GraphMutationPlanStatus.review_required.value
    if status not in {
        GraphMutationPlanStatus.invalid.value,
        GraphMutationPlanStatus.conflict.value,
    }:
        dropped: list[str] = []
        try:
            semantic_plan.prepared_at = now
            self.lowerer(request, semantic_plan)
            validate_mutation_batch(
                semantic_plan.batch,
                pot_id,
                definition=self.definition,
                anchor=now,
                provenance=semantic_plan.provenance,
            )
            # Soft ontology repair drops edges whose endpoints don't fit. A plan
            # that silently writes less than it was asked to would report
            # claim keys that never land, so it is refused instead.
            dropped = [
                f"{item.get('from')} {item.get('entity_uuid')}"
                for item in semantic_plan.batch.ontology_downgrades
                if item.get("kind") == "edge_endpoint_mismatch"
            ]
            if dropped:
                raise MutationBatchValidationError(
                    "ontology would drop edges whose endpoint types do not fit: "
                    + "; ".join(dropped)
                )
            prepare_claim_assertions(
                semantic_plan.batch,
                pot_id=pot_id,
                mutation_id=mutation_id,
                anchor=now,
                query=self.backend.claim_query,
                definition=self.definition,
            )
            # Judged by the writer's own allow list: a write sees everything,
            # so what it may end is checked apart from what it reads.
            writer = self.allowed_sources(pot_id) if self.allowed_sources else None
            guard_writes(
                semantic_plan.batch,
                pot_id=pot_id,
                allowed=writer,
                query=self.backend.claim_query,
            )
            record_sources(
                semantic_plan.batch,
                pot_id=pot_id,
                repository=self.source_repository,
                source_id=self.source_id,
                query=self.backend.claim_query,
                author=self.note_author,
                own_notes=writer is not None and writer.viewer is not None,
            )
        except (
            ClaimLifecycleConflict,
            MutationBatchValidationError,
            HiddenFromWriter,
        ) as exc:
            status = GraphMutationPlanStatus.invalid.value
            semantic_plan.issues = (
                *semantic_plan.issues,
                SemanticMutationValidationIssue(
                    code="hidden_from_writer"
                    if isinstance(exc, HiddenFromWriter)
                    else "invalid_endpoints"
                    if dropped
                    else "claim_lifecycle_conflict",
                    message=str(exc),
                ),
            )
            semantic_plan.batch = None
        # The entire validator/lowerer read set must have observed one revision.
        after_versions = _subgraph_versions(self.backend, pot_id)
        conflict = _version_conflict(current_versions, after_versions)
        if conflict:
            status = GraphMutationPlanStatus.conflict.value
        if semantic_plan.batch is not None:
            semantic_plan.batch = deepcopy(semantic_plan.batch)

    claim_keys = tuple(
        key for op in semantic_plan.accepted_ops for key in op.claim_keys
    )
    diff = GraphMutationDiff.from_batch(
        semantic_plan.batch,
        claim_keys=claim_keys,
    )
    issues = tuple(issue.to_dict() for issue in semantic_plan.issues)
    rejected = _rejected_operation_summaries(semantic_plan.issues)
    warnings = tuple(
        issue.message for issue in semantic_plan.issues if not issue.is_error
    ) + tuple(semantic_plan.warnings)
    approval = (
        GraphMutationApproval(approved_by=approver, approved_at=now)
        if approver is not None
        and status
        in {
            GraphMutationPlanStatus.validated.value,
            GraphMutationPlanStatus.review_required.value,
        }
        else None
    )
    detail = None
    recommended = None
    if conflict:
        detail = _conflict_message(conflict)
        recommended = _CONFLICT_NEXT_ACTION
    elif status == GraphMutationPlanStatus.invalid.value:
        detail = "; ".join(i.message for i in semantic_plan.errors) or None
        recommended = "Fix the validation errors and run graph propose again."
    elif status == GraphMutationPlanStatus.review_required.value:
        recommended = (
            "Review the plan; it holds operations this host cannot apply yet."
            if semantic_plan.review_required_ops
            else _commit_next_action(plan_id, approved=approval is not None)
        )
    elif status == GraphMutationPlanStatus.validated.value:
        recommended = _commit_next_action(plan_id, approved=True)

    prepared = (
        PreparedMutation(
            pot_id=pot_id,
            mutation_id=mutation_id,
            request_fingerprint=_request_fingerprint(payload_with_pot),
            batch_fingerprint=batch_fingerprint(semantic_plan.batch),
            expected_version=expected_versions["_global"],
            prepared_at=now,
            target_claim_record_ids=tuple(
                sorted(
                    {
                        closure.target.record_id
                        for op in (
                            *semantic_plan.batch.edge_deletes,
                            *semantic_plan.batch.invalidations,
                        )
                        for closure in (op.closures or ())
                    }
                )
            ),
        )
        if semantic_plan.batch is not None
        else None
    )
    record = GraphMutationPlanRecord(
        mutation_id=mutation_id,
        prepared=prepared,
        plan_id=plan_id,
        pot_id=pot_id,
        status=status,
        risk=semantic_plan.risk,
        created_at=now,
        expires_at=expires_at,
        original_payload=payload_with_pot,
        validation_issues=issues,
        accepted_ops=tuple(
            _lowered_operation_summary(op) for op in semantic_plan.accepted_ops
        ),
        review_required_ops=tuple(
            _lowered_operation_summary(op) for op in semantic_plan.review_required_ops
        ),
        rejected_ops=rejected,
        lowered_batch=semantic_plan.batch,
        provenance=semantic_plan.provenance,
        expected_subgraph_versions=expected_versions,
        current_subgraph_versions=current_versions,
        diff=diff,
        warnings=warnings,
        approval=approval,
        detail=detail,
    )
    return _save_proposal(
        self, record, idempotency_key, recommended_next_action=recommended, retry=retry
    )


def _save_proposal(
    self: MutationWorkflow,
    record: GraphMutationPlanRecord,
    key: str,
    *,
    recommended_next_action: str | None,
    retry: Callable[[], GraphMutationProposal],
) -> GraphMutationProposal:
    """Save a plan under its key and answer with the plan that holds the key.

    When a plan the caller may not see took the key since it was looked up,
    ``retry`` proposes again, and finds it.
    """
    try:
        stored, inserted = _persist_preparation(self, record, key)
    except ValueError as exc:
        holder = _plan_for_idempotency_key(
            self.plan_store, pot_id=record.pot_id, idempotency_key=key
        )
        if holder is None or not _hidden_from_writer(self, holder):
            return _proposal_from_record(
                replace(
                    record,
                    status=GraphMutationPlanStatus.invalid.value,
                    detail=str(exc),
                ),
                ok=False,
                recommended_next_action="Use a new idempotency_key for different content.",
            )
        return retry()
    if not inserted and _hidden_from_writer(self, stored):
        return retry()
    return _proposal_from_record(
        stored if inserted else _shown_to_writer(self, stored),
        ok=stored.status
        in {
            GraphMutationPlanStatus.validated.value,
            GraphMutationPlanStatus.review_required.value,
        },
        recommended_next_action=recommended_next_action
        if inserted
        else "Reuse the existing plan_id; conflict or expiry requires a new idempotency_key.",
    )


def _own_key(self: MutationWorkflow, key: str, pot_id: str) -> str:
    allowed = self.allowed_sources(pot_id) if self.allowed_sources else None
    caller = (*_writer_of(self, pot_id), allowed.viewer if allowed else None)
    return f"{key}:own:{hashlib.sha256(repr(caller).encode()).hexdigest()[:12]}"


def _persist_preparation(
    self: MutationWorkflow, record: GraphMutationPlanRecord, key: str
) -> tuple[GraphMutationPlanRecord, bool]:
    # A plan holds the write's content whether or not it is ever applied,
    # so it is hidden with the source it came from.
    source_id, repository, author = _writer_of(self, record.pot_id)
    record = replace(
        record,
        source_id=source_id,
        source_repository=repository,
        note_author=author,
        note_complete=author is not None
        and self.note_author is not None
        and (note := self.note_author(record.pot_id)) is not None
        and note.complete,
    )
    if not key:
        self.plan_store.save(record)
        return record, True
    reserve = getattr(self.plan_store, "reserve_idempotency", None)
    if not callable(reserve):
        raise ValueError("plan store does not support atomic request reservation")
    return reserve(
        record=record,
        idempotency_key=key,
        request_fingerprint=_request_fingerprint(record.original_payload),
    )
