"""Tests for the semantic validator + risk policy + lowerer (V1.5 Steps 4, 5)."""

from __future__ import annotations

import pytest

from potpie_context_engine.core.semantic_mutation_lowering import lower_semantic_request
from potpie_context_engine.core.semantic_mutation_validator import (
    subgraph_for_predicate,
    validate_semantic_request,
)
from potpie_context_engine.core.graph_contract import (
    GRAPH_CONTRACT_VERSION,
    ONTOLOGY_VERSION,
)
from potpie_context_engine.core.semantic_mutations import (
    SemanticMutation,
    SemanticMutationParseError,
    SemanticMutationRequest,
)

pytestmark = pytest.mark.unit


def _req(op: dict, **kw) -> SemanticMutationRequest:
    return SemanticMutationRequest.parse({"pot_id": "p", "operations": [op]}, **kw)


def _link(**over) -> dict:
    base = {
        "op": "link_entities",
        "subgraph": "infra_topology",
        "subject": {"key": "service:payments-api", "type": "Service"},
        "predicate": "DEPENDS_ON",
        "object": {"key": "service:ledger-api", "type": "Service"},
        "truth": "source_observation",
        "evidence": [
            {"source_ref": "repo:manifest", "authority": "repository_metadata"}
        ],
        "description": "payments calls ledger to post entries",
    }
    base.update(over)
    return base


# --- validation -------------------------------------------------------------


def test_valid_low_risk_link_is_accepted_and_apply() -> None:
    plan = validate_semantic_request(_req(_link()))
    assert plan.ok
    assert plan.decision == "apply"
    assert plan.risk == "low"
    assert len(plan.accepted_ops) == 1


def test_unsupported_contract_version_rejected() -> None:
    req = SemanticMutationRequest.parse(
        {"pot_id": "p", "graph_contract_version": "v9", "operations": [_link()]}
    )
    plan = validate_semantic_request(req)
    assert not plan.ok
    assert plan.decision == "rejected"
    assert any(i.code == "unsupported_contract_version" for i in plan.errors)


def test_unknown_predicate_rejected() -> None:
    plan = validate_semantic_request(_req(_link(predicate="FROBNICATES")))
    assert not plan.ok
    assert any(i.code == "unknown_predicate" for i in plan.errors)


def test_invalid_endpoints_rejected() -> None:
    # DEPENDS_ON is Service->Service; Service->Repository is invalid.
    plan = validate_semantic_request(
        _req(_link(object={"key": "repo:foo", "type": "Repository"}))
    )
    assert not plan.ok
    assert any(i.code == "invalid_endpoints" for i in plan.errors)


def test_invalid_endpoints_inferred_from_key_prefixes_rejected() -> None:
    # Without declared types the lowerer still types both ends Repository from
    # their keys, and DEFINED_IN only allows Service->Repository.
    plan = validate_semantic_request(
        _req(
            _link(
                subject={"key": "repo:alpha"},
                predicate="DEFINED_IN",
                object={"key": "repo:beta"},
            )
        )
    )
    assert not plan.ok
    assert any(i.code == "invalid_endpoints" for i in plan.errors)
    untyped_valid = validate_semantic_request(
        _req(
            _link(
                subject={"key": "service:alpha"},
                predicate="DEFINED_IN",
                object={"key": "repo:beta"},
            )
        )
    )
    assert untyped_valid.ok
    # A padded prefix must type the same way here as in the lowerer.
    padded = validate_semantic_request(
        _req(
            _link(
                subject={"key": "repo :alpha"},
                predicate="DEFINED_IN",
                object={"key": "repo:beta"},
            )
        )
    )
    assert any(i.code == "invalid_endpoints" for i in padded.errors)
    padded_valid = _req(
        _link(
            subject={"key": "service :alpha"},
            predicate="DEFINED_IN",
            object={"key": "repo:beta"},
        )
    )
    plan = validate_semantic_request(padded_valid)
    assert plan.ok
    lower_semantic_request(padded_valid, plan)
    labels = {e.entity_key: e.labels for e in plan.batch.entity_upserts}
    assert "Service" in labels["service :alpha"]


def test_key_prefix_mismatch_rejected() -> None:
    plan = validate_semantic_request(
        _req(_link(subject={"key": "repo:wrong", "type": "Service"}))
    )
    assert any(i.code == "key_prefix_mismatch" for i in plan.errors)


@pytest.mark.parametrize(
    "properties",
    [
        {"entity_key": "service:ledger-api"},
        {"group_id": "other-pot"},
        {"uuid": "u-1", "record_id": "r-1"},
        {"retired": True},
        {"lifecycle_state": "deprecated"},
        {"created_at": 0},
        {"prov_source_event": "forged"},
        {"provenance_source_event": "forged"},
        {"actor_user_id": "forged"},
    ],
)
def test_entity_refs_cannot_write_engine_owned_properties(properties) -> None:
    subject = {
        "key": "service:payments-api",
        "type": "Service",
        "properties": {"language": "python", **properties},
    }
    upsert = validate_semantic_request(
        _req({"op": "upsert_entity", "subject": subject})
    )
    linked = validate_semantic_request(_req(_link(object=subject)))

    for plan in (upsert, linked):
        assert plan.decision == "rejected"
        assert [i.code for i in plan.errors] == ["reserved_entity_property"]


@pytest.mark.parametrize(
    "subject",
    [
        {"key": "decision:use-postgres", "type": "Decision"},
        {"key": "decision:use-postgres"},
        {"key": "policy:retention", "type": "Policy"},
    ],
)
def test_lifecycle_status_cannot_be_written_through_properties(subject) -> None:
    subject = {**subject, "properties": {"status": "superseded"}}
    plan = validate_semantic_request(_req({"op": "upsert_entity", "subject": subject}))
    assert plan.decision == "rejected"
    assert [i.code for i in plan.errors] == ["reserved_entity_property"]


def test_entity_refs_keep_ordinary_properties() -> None:
    subject = {
        "key": "service:payments-api",
        "type": "Service",
        "properties": {
            "language": "python",
            "status": "degraded",
            "status_page": "https://status",
        },
    }
    plan = validate_semantic_request(_req({"op": "upsert_entity", "subject": subject}))
    assert plan.decision == "apply"


@pytest.mark.parametrize(
    "extra",
    [
        {"_preserve_claim_record_id": "record:victim"},
        {"_claim_discriminator": "resource-section:doc:intro"},
        {"_expected_claim_snapshot": "not-a-mapping"},
    ],
)
def test_json_operations_cannot_carry_engine_directives(extra) -> None:
    with pytest.raises(SemanticMutationParseError, match="reserved"):
        _req(_link(extra={"note": "kept", **extra}))


def test_trusted_operations_carry_engine_directives_outside_extra() -> None:
    op = SemanticMutation.parse(
        _link(extra={"note": "kept", "_claim_discriminator": "resource:a"}),
        trusted=True,
    )
    assert op.extra == {"note": "kept"}
    assert op.internal == {"_claim_discriminator": "resource:a"}


def test_durable_claim_without_evidence_rejected() -> None:
    # authoritative_fact is not low-authority → must carry evidence.
    plan = validate_semantic_request(
        _req(_link(truth="authoritative_fact", evidence=[]))
    )
    assert any(i.code == "missing_evidence" for i in plan.errors)


def test_agent_claim_without_evidence_allowed() -> None:
    # A low-authority agent_claim needs no evidence.
    plan = validate_semantic_request(_req(_link(truth="agent_claim", evidence=[])))
    assert plan.ok
    assert plan.decision == "apply"


def test_code_asset_endpoint_is_valid_for_preferences() -> None:
    op = {
        "op": "assert_claim",
        "subgraph": "decisions",
        "subject": {
            "key": "preference:cli-errors",
            "type": "Preference",
            "properties": {
                "policy_kind": "error_handling",
                "prescription": "CLI commands should surface validation errors with next actions.",
                "strength": "strong",
            },
        },
        "predicate": "POLICY_APPLIES_TO",
        "object": {
            "key": "code:potpie-context-engine:adapters/inbound/cli",
            "type": "CodeAsset",
        },
        "truth": "preference",
        "description": "CLI graph commands should return structured errors with next actions.",
        "extra": {"file_path": "adapters/inbound/cli", "language": "python"},
    }

    plan = validate_semantic_request(_req(op))

    assert plan.ok
    assert plan.decision == "apply"


def test_missing_description_warns_not_rejects() -> None:
    plan = validate_semantic_request(_req(_link(description=None)))
    assert plan.ok  # still applies
    assert any(i.code == "missing_description" and not i.is_error for i in plan.issues)


def test_bad_confidence_rejected() -> None:
    plan = validate_semantic_request(_req(_link(confidence=1.5)))
    assert any(i.code == "bad_confidence" for i in plan.errors)


def test_bad_timestamp_rejected() -> None:
    plan = validate_semantic_request(_req(_link(valid_from="not-a-date")))
    assert any(i.code == "bad_timestamp" for i in plan.errors)


def test_patch_entity_is_medium_risk_and_needs_approval() -> None:
    op = {
        "op": "patch_entity",
        "subject": {"key": "service:payments-api", "type": "Service"},
        "patch": {"summary": "Payments API service"},
        "expected_entity_version": "entity-version:1",
        "reason": "tighten display metadata",
    }

    plan = validate_semantic_request(_req(op))
    assert plan.ok
    assert plan.risk == "medium"
    assert plan.decision == "review_required"
    assert plan.accepted_ops[0].op == "patch_entity"

    approved = validate_semantic_request(
        _req(op, allow_review_required=True, approved_by="user:alice")
    )
    assert approved.decision == "apply"


def test_patch_entity_rejects_non_contract_field_and_weak_description() -> None:
    plan = validate_semantic_request(
        _req(
            {
                "op": "patch_entity",
                "subject": {"key": "service:payments-api", "type": "Service"},
                "patch": {
                    "identity_key": "service:other",
                    "description": "payments",
                },
                "expected_entity_version": "entity-version:1",
            }
        )
    )

    assert not plan.ok
    assert any(i.code == "patch_field_not_allowed" for i in plan.errors)
    assert any(i.code == "weak_description" for i in plan.errors)


def test_transition_state_validates_lifecycle_contract() -> None:
    op = {
        "op": "transition_state",
        "subject": {"key": "decision:adr-1", "type": "Decision"},
        "from_state": "proposed",
        "to_state": "accepted",
        "expected_entity_version": "entity-version:2",
        "reason": "ADR approved by maintainers",
    }

    plan = validate_semantic_request(_req(op))

    assert plan.ok
    assert plan.risk == "medium"
    assert plan.decision == "review_required"
    assert plan.accepted_ops[0].subgraph == "decisions"


def test_transition_state_rejects_invalid_transition() -> None:
    plan = validate_semantic_request(
        _req(
            {
                "op": "transition_state",
                "subject": {"key": "decision:adr-1", "type": "Decision"},
                "from_state": "rejected",
                "to_state": "accepted",
                "expected_entity_version": "entity-version:2",
                "reason": "try to reopen rejected ADR",
            }
        )
    )

    assert not plan.ok
    assert any(i.code == "invalid_state_transition" for i in plan.errors)


def test_supersede_claim_is_high_risk_and_needs_approval() -> None:
    op = {
        "op": "supersede_claim",
        "subject": {"key": "service:a", "type": "Service"},
        "predicate": "DEPENDS_ON",
        "object": {"key": "service:b", "type": "Service"},
        "superseded_by": {"key": "service:c", "type": "Service"},
        "reason": "dependency target changed",
        "description": "service:a now depends on service:c instead of service:b",
    }

    plan = validate_semantic_request(_req(op))
    assert plan.ok
    assert plan.risk == "high"
    assert plan.decision == "review_required"
    assert plan.accepted_ops[0].op == "supersede_claim"
    assert not plan.review_required_ops

    approved = validate_semantic_request(
        _req(op, allow_review_required=True, approved_by="user:alice")
    )
    assert approved.decision == "apply"


def test_supersede_claim_requires_replacement_and_reason() -> None:
    plan = validate_semantic_request(
        _req(
            {
                "op": "supersede_claim",
                "subject": {"key": "service:a", "type": "Service"},
                "predicate": "DEPENDS_ON",
                "object": {"key": "service:b", "type": "Service"},
            }
        )
    )
    assert plan.decision == "rejected"
    assert any(i.code == "missing_entity" for i in plan.errors)
    assert any(i.code == "missing_reason" for i in plan.errors)


def test_merge_duplicate_entities_is_high_risk_and_needs_approval() -> None:
    op = {
        "op": "merge_duplicate_entities",
        "subject": {"key": "service:payments-v1", "type": "Service"},
        "object": {"key": "service:payments", "type": "Service"},
        "external_ids": {
            "losing": {"source": "manifest:payments-v1.yaml"},
            "winning": {"source": "manifest:payments.yaml"},
        },
        "reason": "manifests describe the same deployable service",
        "description": "service:payments-v1 is a duplicate identity for service:payments",
    }

    plan = validate_semantic_request(_req(op))
    assert plan.ok
    assert plan.risk == "high"
    assert plan.decision == "review_required"

    approved = validate_semantic_request(
        _req(op, allow_review_required=True, approved_by="user:alice")
    )
    assert approved.decision == "apply"


def test_merge_duplicate_entities_validates_identity_records() -> None:
    plan = validate_semantic_request(
        _req(
            {
                "op": "merge_duplicate_entities",
                "subject": {"key": "service:payments-v1", "type": "Service"},
                "object": {
                    "key": "repo:github.com/potpie-ai/potpie",
                    "type": "Repository",
                },
                "reason": "bad merge target",
            }
        )
    )
    assert not plan.ok
    assert any(i.code == "merge_type_mismatch" for i in plan.errors)
    assert any(i.code == "missing_external_ids" for i in plan.errors)


def test_append_event_validates_entity_refs_and_endpoints() -> None:
    plan = validate_semantic_request(
        _req(
            {
                "op": "append_event",
                "verb": "merged_pr",
                "occurred_at": "2026-06-08T00:00:00Z",
                "actor": {"key": "repo:not-person"},
                "targets": [{"key": "service:payments-api", "type": "Nope"}],
                "description": "merged PR #42",
            }
        )
    )

    assert not plan.ok
    assert plan.decision == "rejected"
    assert any(i.code == "invalid_endpoints" for i in plan.errors)
    assert any(i.code == "unknown_entity_type" for i in plan.errors)


def test_append_event_without_endpoints_is_rejected() -> None:
    # The lowerer emits one claim per actor/target/mention, so an event with
    # none writes nothing at all; accepting it produced a clean commit and an
    # empty timeline.
    plan = validate_semantic_request(
        _req(
            {
                "op": "append_event",
                "verb": "merged_pr",
                "occurred_at": "2026-06-08T00:00:00Z",
                "description": "merged PR #42",
            }
        )
    )

    assert not plan.ok
    assert plan.decision == "rejected"
    assert any(i.code == "empty_event" for i in plan.errors)


def test_end_relation_validity_requires_exact_object() -> None:
    plan = validate_semantic_request(
        _req(
            {
                "op": "end_relation_validity",
                "subgraph": "infra_topology",
                "subject": {"key": "service:payments-api", "type": "Service"},
                "predicate": "DEPENDS_ON",
                "reason": "dependency removed",
            },
            allow_review_required=True,
            approved_by="user:alice",
        )
    )

    assert not plan.ok
    assert plan.decision == "rejected"
    assert any(i.code == "missing_object" for i in plan.errors)


def test_supersede_claim_validates_refs_first() -> None:
    plan = validate_semantic_request(
        _req(
            {
                "op": "supersede_claim",
                "subject": {"key": "repo:not-person", "type": "Person"},
                "predicate": "DEPENDS_ON",
                "object": {"key": "service:payments-api", "type": "Service"},
                "superseded_by": {"key": "service:ledger-api", "type": "Service"},
                "reason": "dependency target changed",
            }
        )
    )

    assert not plan.ok
    assert plan.decision == "rejected"
    assert any(i.code == "key_prefix_mismatch" for i in plan.errors)
    assert any(i.code == "invalid_endpoints" for i in plan.errors)


def test_user_decision_is_medium_and_needs_approval() -> None:
    op = {
        "op": "assert_claim",
        "subgraph": "decisions",
        "subject": {"key": "decision:use-postgres", "type": "Decision"},
        "predicate": "DECIDED",
        "object": {"key": "service:payments-api", "type": "Service"},
        "truth": "user_decision",
        "evidence": [{"source_ref": "thread:123", "authority": "user_statement"}],
        "description": "we will use postgres for payments",
    }
    # Without approval → review_required.
    plan = validate_semantic_request(_req(op))
    assert plan.risk == "medium"
    assert plan.decision == "review_required"
    # With approval → apply.
    plan2 = validate_semantic_request(
        _req(op, allow_review_required=True, approved_by="user:alice")
    )
    assert plan2.decision == "apply"


def test_subgraph_for_predicate() -> None:
    assert subgraph_for_predicate("PROVIDES") == "features"
    assert subgraph_for_predicate("IMPLEMENTED_IN") == "features"
    assert subgraph_for_predicate("POLICY_APPLIES_TO") == "decisions"
    assert subgraph_for_predicate("RESOLVED") == "debugging"
    assert subgraph_for_predicate("DEPENDS_ON") == "infra_topology"
    assert subgraph_for_predicate("DECIDED") == "decisions"


def test_reference_material_predicates_route_to_the_knowledge_subgraph() -> None:
    # An unmapped category falls back to "memory" silently, so both the
    # category and the entity types are pinned explicitly.
    assert subgraph_for_predicate("SECTION_OF") == "knowledge"
    assert subgraph_for_predicate("DOCUMENTS") == "knowledge"


def test_document_patch_routes_to_the_knowledge_subgraph() -> None:
    # Document's entity category is "evidence", which is not in the category
    # map — without the explicit entity-type entry this lands in "memory".
    plan = validate_semantic_request(
        _req(
            {
                "op": "patch_entity",
                "subject": {"key": "document:q3-review", "type": "Document"},
                "patch": {"summary": "Q3 capacity review, imported from PDF."},
                "expected_entity_version": "entity-version:1",
                "reason": "record the imported document",
            },
            allow_review_required=True,
            approved_by="user:alice",
        )
    )
    assert plan.accepted_ops[0].subgraph == "knowledge"


# --- lowering ---------------------------------------------------------------


def test_lowering_produces_batch_with_metadata() -> None:
    req = _req(_link())
    plan = validate_semantic_request(req)
    lower_semantic_request(req, plan)
    assert plan.batch is not None
    # link_entities → two entity upserts + one edge upsert.
    assert len(plan.batch.entity_upserts) == 2
    assert len(plan.batch.edge_upserts) == 1
    edge = plan.batch.edge_upserts[0]
    assert edge.edge_type == "DEPENDS_ON"
    props = edge.properties
    # Full V1.5 claim metadata is stamped.
    for key in (
        "claim_key",
        "subgraph",
        "truth",
        "confidence",
        "source_refs",
        "evidence",
        "valid_at",
        "observed_at",
        "created_by",
        "graph_contract_version",
        "ontology_version",
        "fact",
    ):
        assert key in props, key
    assert props["truth"] == "source_observation"
    assert props["evidence_strength"] == "deterministic"  # truth→strength map
    assert props["graph_contract_version"] == GRAPH_CONTRACT_VERSION
    assert props["ontology_version"] == ONTOLOGY_VERSION
    assert props["source_refs"] == ["repo:manifest"]
    # claim_keys surfaced on the accepted op.
    assert plan.accepted_ops[0].claim_keys
    # No EventRef fabricated for a non-event write.
    assert plan.batch.event_ref is None


def test_lowering_stamps_environment_into_identity() -> None:
    req = _req(_link(environment="prod"))
    plan = validate_semantic_request(req)
    lower_semantic_request(req, plan)
    edge = plan.batch.edge_upserts[0]
    assert edge.properties["environment"] == "prod"
    assert edge.properties["identity_key"][-1] == "prod"


def test_lowering_derives_subgraph_when_omitted() -> None:
    req = _req(
        _link(
            subgraph=None,
            predicate="USES_ADAPTER",
            object={"key": "adapter:graph-backend:embedded", "type": "Adapter"},
            environment="local",
        )
    )
    plan = validate_semantic_request(req)
    assert plan.ok
    lower_semantic_request(req, plan)

    edge = plan.batch.edge_upserts[0]
    assert edge.properties["subgraph"] == "infra_topology"
    assert ":infra_topology:" in edge.properties["claim_key"]


def test_lowering_patch_entity_updates_entity_metadata_only() -> None:
    req = _req(
        {
            "op": "patch_entity",
            "subject": {"key": "service:payments-api", "type": "Service"},
            "patch": {"summary": "Payments API service"},
            "expected_entity_version": "entity-version:1",
            "reason": "tighten display metadata",
        },
        allow_review_required=True,
        approved_by="user:alice",
    )
    plan = validate_semantic_request(req)
    assert plan.decision == "apply"
    lower_semantic_request(req, plan)

    assert len(plan.batch.entity_upserts) == 1
    assert plan.batch.entity_upserts[0].entity_key == "service:payments-api"
    assert plan.batch.entity_upserts[0].properties["summary"] == "Payments API service"
    assert plan.batch.entity_upserts[0].properties["last_semantic_op"] == "patch_entity"
    assert plan.batch.edge_upserts == []


def test_lowering_transition_state_updates_entity_and_writes_audit_claim() -> None:
    req = _req(
        {
            "op": "transition_state",
            "subject": {"key": "decision:adr-1", "type": "Decision"},
            "from_state": "proposed",
            "to_state": "accepted",
            "expected_entity_version": "entity-version:2",
            "reason": "ADR approved by maintainers",
            "observed_at": "2026-06-15T10:00:00+00:00",
        },
        allow_review_required=True,
        approved_by="user:alice",
    )
    plan = validate_semantic_request(req)
    assert plan.decision == "apply"
    lower_semantic_request(req, plan)

    by_key = {entity.entity_key: entity for entity in plan.batch.entity_upserts}
    decision = by_key["decision:adr-1"]
    assert decision.properties["lifecycle_state"] == "accepted"
    assert decision.properties["previous_lifecycle_state"] == "proposed"
    assert (
        decision.properties["state_transition_reason"] == "ADR approved by maintainers"
    )
    edge = plan.batch.edge_upserts[0]
    assert edge.edge_type == "MENTIONS"
    assert edge.to_entity_key == "decision:adr-1"
    assert edge.properties["truth"] == "timeline_event"
    assert edge.properties["state_transition_from"] == "proposed"
    assert edge.properties["state_transition_to"] == "accepted"
    assert plan.accepted_ops[0].claim_keys


def test_lowering_keeps_canonical_label_for_referenced_entity() -> None:
    req = SemanticMutationRequest.parse(
        {
            "pot_id": "p",
            "operations": [
                {
                    "op": "upsert_entity",
                    "subject": {
                        "key": "repo:github.com/potpie-ai/potpie",
                        "type": "Repository",
                        "summary": "Potpie repo",
                    },
                },
                {
                    "op": "assert_claim",
                    "subject": {
                        "key": "feature:context-graph",
                        "type": "Feature",
                    },
                    "predicate": "IMPLEMENTED_IN",
                    "object": {"key": "repo:github.com/potpie-ai/potpie"},
                    "truth": "source_observation",
                    "description": "context graph is implemented in potpie",
                    "evidence": [{"source_ref": "repo:README"}],
                },
            ],
        }
    )
    plan = validate_semantic_request(req)
    assert plan.ok
    lower_semantic_request(req, plan)

    labels = {e.entity_key: e.labels for e in plan.batch.entity_upserts}
    assert labels["repo:github.com/potpie-ai/potpie"] == ("Repository",)


def test_lowering_carries_preference_fields_on_claim() -> None:
    op = {
        "op": "assert_claim",
        "subgraph": "decisions",
        "subject": {
            "key": "preference:cli-errors",
            "type": "Preference",
            "properties": {
                "policy_kind": "error_handling",
                "prescription": "Emit structured CLI errors with recommended next actions.",
                "strength": "strong",
                "audience": "path",
            },
        },
        "predicate": "POLICY_APPLIES_TO",
        "object": {"key": "repo:github.com/potpie-ai/potpie", "type": "Repository"},
        "truth": "preference",
        "description": "CLI graph commands should return structured errors with next actions.",
        "extra": {
            "repo": "github.com/potpie-ai/potpie",
            "file_path": "potpie/context-engine/adapters/inbound/cli",
            "language": "python",
        },
    }
    req = _req(op)
    plan = validate_semantic_request(req)
    assert plan.ok
    lower_semantic_request(req, plan)

    props = plan.batch.edge_upserts[0].properties
    assert props["policy_kind"] == "error_handling"
    assert props["prescription"].startswith("Emit structured CLI errors")
    assert props["strength"] == "strong"
    assert (
        props["code_scope"]["file_path"] == "potpie/context-engine/adapters/inbound/cli"
    )


def test_lowering_value_object_creates_observation() -> None:
    op = {
        "op": "assert_claim",
        "subgraph": "debugging",
        "subject": {"key": "bug_pattern:refund-race", "type": "BugPattern"},
        "predicate": "REPRODUCES",
        "value": "fails under concurrent settle calls",
        "truth": "agent_claim",
        "description": "refund race: deadlock on concurrent settle",
    }
    req = _req(op)
    plan = validate_semantic_request(req)
    assert plan.ok
    lower_semantic_request(req, plan)
    labels = {lbl for e in plan.batch.entity_upserts for lbl in e.labels}
    assert "Observation" in labels


def test_lowering_append_event_creates_activity_and_edges() -> None:
    op = {
        "op": "append_event",
        "subgraph": "recent_changes",
        "verb": "merged_pr",
        "occurred_at": "2026-06-08T00:00:00Z",
        "actor": {"key": "person:alice", "type": "Person"},
        "targets": [{"key": "service:payments-api", "type": "Service"}],
        "description": "merged PR #42",
    }
    req = _req(op)
    plan = validate_semantic_request(req)
    assert plan.ok
    lower_semantic_request(req, plan)
    edge_types = {e.edge_type for e in plan.batch.edge_upserts}
    assert "PERFORMED" in edge_types
    assert "TOUCHED" in edge_types
    for edge in plan.batch.edge_upserts:
        assert edge.properties["valid_at"] == "2026-06-08T00:00:00+00:00"
        assert edge.properties["occurred_at"] == "2026-06-08T00:00:00+00:00"
    labels = {lbl for e in plan.batch.entity_upserts for lbl in e.labels}
    assert "Activity" in labels
    activity = next(e for e in plan.batch.entity_upserts if "Activity" in e.labels)
    assert activity.properties["occurred_at"] == "2026-06-08T00:00:00+00:00"


def test_lowering_retract_produces_invalidation() -> None:
    op = {
        "op": "retract_claim",
        "subgraph": "infra_topology",
        "subject": {"key": "service:payments-api", "type": "Service"},
        "predicate": "DEPENDS_ON",
        "object": {"key": "service:ledger-api", "type": "Service"},
        "reason": "dependency removed",
        "valid_until": "2026-06-08T05:30:00+05:30",
    }
    req = _req(op, allow_review_required=True, approved_by="user:alice")
    plan = validate_semantic_request(req)
    assert plan.decision == "apply"  # medium + approved
    lower_semantic_request(req, plan)
    assert len(plan.batch.invalidations) == 1
    assert plan.batch.invalidations[0].target_edge[0] == "DEPENDS_ON"
    assert plan.batch.invalidations[0].valid_to == "2026-06-08T00:00:00+00:00"


def test_lowering_supersede_claim_replaces_claim_and_invalidates_old_relation() -> None:
    req = _req(
        {
            "op": "supersede_claim",
            "subgraph": "infra_topology",
            "subject": {"key": "service:payments-api", "type": "Service"},
            "predicate": "DEPENDS_ON",
            "object": {"key": "service:ledger-old", "type": "Service"},
            "superseded_by": {"key": "service:ledger-new", "type": "Service"},
            "reason": "ledger dependency moved",
            "description": "payments now depends on the new ledger service",
            "valid_until": "2026-06-08T05:30:00+05:30",
        },
        allow_review_required=True,
        approved_by="user:alice",
    )
    plan = validate_semantic_request(req)
    assert plan.decision == "apply"
    lower_semantic_request(req, plan)

    assert len(plan.batch.edge_upserts) == 1
    edge = plan.batch.edge_upserts[0]
    assert edge.edge_type == "DEPENDS_ON"
    assert edge.to_entity_key == "service:ledger-new"
    assert edge.properties["last_semantic_op"] == "supersede_claim"
    assert len(plan.batch.invalidations) == 1
    invalidation = plan.batch.invalidations[0]
    assert invalidation.target_edge == (
        "DEPENDS_ON",
        "service:payments-api",
        "service:ledger-old",
    )
    assert invalidation.superseded_by_key == "service:ledger-new"
    assert invalidation.valid_to == "2026-06-08T00:00:00+00:00"
    assert plan.accepted_ops[0].claim_keys


def test_lowering_merge_duplicate_entities_writes_merge_record() -> None:
    req = _req(
        {
            "op": "merge_duplicate_entities",
            "subject": {"key": "service:payments-v1", "type": "Service"},
            "object": {"key": "service:payments", "type": "Service"},
            "external_ids": {
                "losing": {"source": "manifest:payments-v1.yaml"},
                "winning": {"source": "manifest:payments.yaml"},
            },
            "reason": "same service in source manifests",
            "description": "payments-v1 is a duplicate identity for payments service",
        },
        allow_review_required=True,
        approved_by="user:alice",
    )
    plan = validate_semantic_request(req)
    assert plan.decision == "apply"
    lower_semantic_request(req, plan)

    by_key = {entity.entity_key: entity for entity in plan.batch.entity_upserts}
    losing = by_key["service:payments-v1"]
    assert losing.properties["merged_into"] == "service:payments"
    assert losing.properties["merge_status"] == "merged_duplicate"
    edge = plan.batch.edge_upserts[0]
    assert edge.edge_type == "RELATED_TO"
    assert edge.from_entity_key == "service:payments-v1"
    assert edge.to_entity_key == "service:payments"
    assert edge.properties["merge_record"] is True
    assert edge.properties["merge_external_ids"]["losing"]["source"].endswith("v1.yaml")
    assert plan.batch.invalidations == []
    assert plan.accepted_ops[0].claim_keys


# --- Contract version and approval flag ---------------------------------------


def test_workbench_version_is_not_a_mutation_contract_version() -> None:
    req = SemanticMutationRequest.parse(
        {"pot_id": "p", "graph_contract_version": "v2", "operations": [_link()]}
    )
    assert req.graph_contract_version == "v2"
    plan = validate_semantic_request(req)
    assert not plan.ok
    assert any(issue.code == "unsupported_contract_version" for issue in plan.errors)


def test_an_unsupported_contract_version_names_what_is_accepted() -> None:
    req = SemanticMutationRequest.parse(
        {"pot_id": "p", "graph_contract_version": "v9", "operations": [_link()]}
    )

    plan = validate_semantic_request(req)

    issue = next(i for i in plan.errors if i.code == "unsupported_contract_version")
    assert "'v9'" in issue.message
    assert "v1.5" in issue.message
    assert "v2" not in issue.message
    assert "omit the field" in issue.message


def test_the_approval_warning_names_the_flag_commit_actually_takes() -> None:
    """``--allow-review-required`` exists only on the legacy ``graph mutate``;
    following the old warning cost a guaranteed failed ``graph commit``."""
    op = {
        "op": "patch_entity",
        "subject": {"key": "service:payments-api", "type": "Service"},
        "patch": {"summary": "Payments API service"},
        "expected_entity_version": "entity-version:1",
        "reason": "tighten display metadata",
    }

    plan = validate_semantic_request(_req(op))

    warning = next(i for i in plan.issues if i.code == "approval_required")
    assert (
        "potpie graph commit <plan_id> --approved-by <user-ref> --verify"
        in warning.message
    )
    assert "--allow-review-required" not in warning.message
    assert "propose" in warning.message
