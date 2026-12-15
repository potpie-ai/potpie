"""Record retry identities use persisted plans, not fresh unguarded mutations."""

from dataclasses import replace

import pytest
from potpie_context_engine.core.runtime import build_graph_runtime
from potpie_context_engine.core.ports.agent_context import RecordRequest
from potpie_context_engine.core.ports.graph_service import GraphReadRequest

from potpie_context_engine.adapters.outbound.graph.backends.embedded_backend import (
    EmbeddedGraphBackend,
)
from potpie_context_engine.adapters.outbound.graph.plan_stores.local_sqlite import (
    LocalSqliteGraphPlanStore,
)
from potpie_context_engine.application.services.graph_service import DefaultGraphService
from potpie_context_engine.testing import build_test_graph_runtime


def request():
    return RecordRequest(
        pot_id="capture",
        record_type="fix",
        summary="Retry pool exhaustion",
        details={
            "root_cause": "Leaked sockets",
            "fix_steps": ["Close sockets in finally"],
        },
        scope={"service": "checkout"},
        source_refs=("fixture:incident:7",),
        idempotency_key="capture:incident:7",
    )


def test_explicit_retry_keeps_original_receipt_and_rejects_changed_content():
    runtime = build_test_graph_runtime()
    first = runtime.record(request())
    assert first.accepted and first.mutations_applied > 0
    replay = runtime.record(request())
    assert replay.accepted and replay.status == "duplicate"
    assert replay.mutations_applied == 0
    assert replay.metadata["mutation_id"] == first.metadata["mutation_id"]
    assert replay.metadata["plan_id"] == first.metadata["plan_id"]
    changed = runtime.record(
        replace(request(), details={"root_cause": "Different cause"})
    )
    assert not changed.accepted
    assert "different content" in changed.detail
    # A refused key-reuse attempt must not poison the original retry identity.
    assert runtime.record(request()).accepted


def test_retry_survives_runtime_and_backend_reconstruction(tmp_path):
    def open_runtime():
        return build_graph_runtime(
            EmbeddedGraphBackend(home=tmp_path / "graph"),
            LocalSqliteGraphPlanStore(home=tmp_path / "plans"),
        )

    first = open_runtime().record(request())
    assert first.accepted
    recovered = open_runtime()
    replay = recovered.record(request())
    assert replay.accepted and replay.status == "duplicate"
    assert replay.metadata["mutation_id"] == first.metadata["mutation_id"]
    assert not recovered.record(replace(request(), summary="Changed summary")).accepted
    read = recovered.read(
        GraphReadRequest(
            pot_id="capture",
            subgraph="debugging",
            view="prior_occurrences",
            scope={"service": "checkout"},
            detail="full",
        )
    )
    assert "Leaked sockets" in str(read.to_dict())
    assert "Changed summary" not in str(read.to_dict())


def test_unwired_service_refuses_to_claim_retry_safety():
    runtime = build_test_graph_runtime()
    graph = DefaultGraphService(backend=runtime.backend)
    with pytest.raises(ValueError, match="build_graph_runtime"):
        graph.record(request())


async def test_legacy_store_cannot_advertise_atomic_reservation():
    from potpie_context_engine.testing import InMemoryGraphPlanStore, build_test_backend

    class LegacyPlanStore:
        """A supported store from before atomic reservation was added."""

        def __init__(self):
            self.store = InMemoryGraphPlanStore()

        def save(self, record):
            return self.store.save(record)

        def get(self, **kwargs):
            return self.store.get(**kwargs)

        def list(self, **kwargs):
            return self.store.list(**kwargs)

        def compare_and_set(self, **kwargs):
            return self.store.compare_and_set(**kwargs)

    runtime = build_graph_runtime(build_test_backend(), LegacyPlanStore())
    result = runtime.record(request())
    assert not result.accepted
    assert "atomic request reservation" in result.detail
    with pytest.raises(ValueError, match="atomic request reservation"):
        await runtime.plan_store.reserve_idempotency_async()


@pytest.mark.parametrize("keyed", [True, False])
def test_record_that_loses_a_race_is_saved_and_its_retry_is_a_duplicate(keyed):
    runtime = build_test_graph_runtime()
    mine = request() if keyed else replace(request(), idempotency_key=None)
    graph = runtime.graph
    workbench = graph.record_workbench if keyed else graph._mutation_workbench
    original_commit = workbench.commit
    raced = []

    def commit_after_another_writer(plan_id, **kwargs):
        # Another agent records on the same pot between propose and commit.
        if not raced:
            raced.append(True)
            other = runtime.record(
                replace(
                    request(),
                    summary="Other agent note",
                    scope={"service": "billing"},
                    idempotency_key=None,
                )
            )
            assert other.accepted
        return original_commit(plan_id, **kwargs)

    workbench.commit = commit_after_another_writer
    first = runtime.record(mine)
    workbench.commit = original_commit
    assert first.accepted and first.status == "recorded"
    assert first.mutations_applied > 0
    replay = runtime.record(mine)
    assert replay.accepted and replay.status == "duplicate"
    assert replay.metadata["mutation_id"] == first.metadata["mutation_id"]


def test_automatic_record_identity_covers_details():
    from potpie_context_engine.core.agent_context_port import (
        build_context_record_source_id,
    )

    def source_id(details):
        return build_context_record_source_id(
            record_type="fix",
            summary="s",
            scope={},
            source_refs=[],
            idempotency_key=None,
            details=details,
        )

    assert source_id({"root_cause": "a"}) != source_id({"root_cause": "b"})
    # Records without details keep the identity they had before.
    assert (
        source_id({})
        == "context_record:fix:"
        + __import__("hashlib")
        .sha256(b'{"record_type":"fix","scope":{},"source_refs":[],"summary":"s"}')
        .hexdigest()[:24]
    )


def test_plan_taken_over_from_a_stale_commit_is_not_retried():
    runtime = build_test_graph_runtime()
    workbench = runtime.graph.record_workbench
    original_commit = workbench.commit
    calls = []

    def stale_takeover(plan_id, **kwargs):
        # Another writer lands, and this plan still holds an earlier caller's
        # commit attempt, which may yet write: retrying could write twice.
        if calls:
            return original_commit(plan_id, **kwargs)
        calls.append(plan_id)
        other = runtime.record(
            replace(
                request(),
                summary="Other",
                scope={"service": "billing"},
                idempotency_key=None,
            )
        )
        assert other.accepted
        store = workbench.plan_store
        stored = store.get(pot_id="capture", plan_id=plan_id)
        store.save(replace(stored, commit_attempt_id="earlier-caller"))
        result = original_commit(plan_id, **kwargs)
        stored = store.get(pot_id="capture", plan_id=plan_id)
        store.save(replace(stored, commit_attempt_id="earlier-caller"))
        return result

    workbench.commit = stale_takeover
    result = runtime.record(request())
    workbench.commit = original_commit
    assert not result.accepted
    plans = workbench.plan_store.list(pot_id="capture")
    assert not any(
        ":attempt:" in str(p.original_payload.get("idempotency_key")) for p in plans
    )


def test_plan_committed_by_another_caller_after_conflict_is_not_retried():
    runtime = build_test_graph_runtime()
    workbench = runtime.graph.record_workbench
    original_commit = workbench.commit
    landed = []

    def finished_elsewhere(plan_id, **kwargs):
        # A stale earlier caller's commit of this plan lands and is reconciled,
        # while this caller's own commit reports a conflict.
        result = original_commit(plan_id, **kwargs)
        assert result.ok and result.status == "committed"
        landed.append(result.mutation_id)
        return replace(result, ok=False, status="conflict")

    workbench.commit = finished_elsewhere
    outcome = runtime.record(request())
    workbench.commit = original_commit
    assert outcome.accepted and outcome.status == "duplicate"
    assert outcome.metadata["mutation_id"] == landed[0]
    plans = workbench.plan_store.list(pot_id="capture")
    assert not any(
        ":attempt:" in str(p.original_payload.get("idempotency_key")) for p in plans
    )


def test_record_saved_before_details_joined_its_key_replays_as_duplicate(
    monkeypatch,
):
    from potpie_context_engine.application.services import graph_service

    runtime = build_test_graph_runtime()
    mine = replace(request(), idempotency_key=None)
    current = graph_service.build_context_record_source_id

    def before_upgrade(**kwargs):
        kwargs.pop("details", None)
        return current(**kwargs)

    monkeypatch.setattr(graph_service, "build_context_record_source_id", before_upgrade)
    first = runtime.record(mine)
    monkeypatch.setattr(graph_service, "build_context_record_source_id", current)
    assert first.accepted and first.status == "recorded"
    version = runtime.backend.mutation.current_version("capture")

    replay = runtime.record(mine)
    assert replay.accepted and replay.status == "duplicate"
    assert replay.metadata["mutation_id"] == first.metadata["mutation_id"]
    assert runtime.backend.mutation.current_version("capture") == version
    # Edited details are still a different record, not a refused key reuse.
    edited = runtime.record(
        replace(mine, details={**mine.details, "root_cause": "Leaked file handles"})
    )
    assert edited.accepted and edited.status == "recorded"


def test_write_that_lands_but_reports_a_conflict_is_not_written_again(monkeypatch):
    from potpie_context_engine.core.errors import GraphMutationVersionConflict

    runtime = build_test_graph_runtime()
    mutation = runtime.backend.mutation
    apply = mutation.compare_and_apply
    calls = []

    def lands_then_conflicts(*args, expected_version, **kwargs):
        # The write completes, then a backend observer fails as if the
        # version had moved underneath it.
        result = apply(*args, expected_version=expected_version, **kwargs)
        calls.append(result.mutation_id)
        raise GraphMutationVersionConflict(
            expected=expected_version, current=expected_version + 1
        )

    monkeypatch.setattr(mutation, "compare_and_apply", lands_then_conflicts)
    outcome = runtime.record(request())
    assert len(calls) == 1
    assert outcome.accepted
    assert outcome.metadata["mutation_id"] == calls[0]
    assert mutation.current_version("capture") == 1


def _automatic_ids(record):
    from potpie_context_engine.core.agent_context_port import (
        build_context_record_source_id,
    )

    identity = dict(
        record_type=record.record_type,
        summary=record.summary,
        scope=dict(record.scope),
        source_refs=list(record.source_refs),
        idempotency_key=None,
    )
    return (
        build_context_record_source_id(**identity),
        build_context_record_source_id(**identity, details=dict(record.details)),
    )


def test_ingestion_replay_of_a_pre_upgrade_record_is_a_duplicate():
    # Ingestion forwards the automatic id as the record's key; with no source
    # refs the lowering hashes that key into the claims it writes.
    runtime = build_test_graph_runtime()
    record = replace(request(), source_refs=(), idempotency_key=None)
    legacy_id, current_id = _automatic_ids(record)
    first = runtime.record(replace(record, idempotency_key=legacy_id))
    assert first.accepted and first.status == "recorded"
    version = runtime.backend.mutation.current_version("capture")
    replay = runtime.record(replace(record, idempotency_key=current_id))
    assert replay.accepted and replay.status == "duplicate"
    assert replay.metadata["mutation_id"] == first.metadata["mutation_id"]
    assert runtime.backend.mutation.current_version("capture") == version


def test_pending_pre_upgrade_record_is_finished_under_its_old_key():
    from potpie_context_engine.application.services.record_capture import _payload
    from potpie_context_engine.core.record_to_semantic import (
        record_to_semantic_request,
    )

    runtime = build_test_graph_runtime()
    mine = replace(request(), idempotency_key=None)
    legacy_id, _ = _automatic_ids(mine)
    workbench = runtime.graph._mutation_workbench
    # Before the upgrade the record was proposed under its old key, but its
    # commit never ran.
    semantic = record_to_semantic_request(
        mine,
        record_type="fix",
        source_id=legacy_id,
        definition=runtime.graph.definition,
    )
    pending = workbench.propose(
        _payload(mine, semantic), pot_id="capture", approved_by=semantic.approved_by
    )
    assert pending.ok

    saved = runtime.record(mine)
    assert saved.accepted and saved.record_id == legacy_id
    assert saved.metadata["plan_id"] == pending.plan_id
    keys = {
        p.original_payload.get("idempotency_key")
        for p in workbench.plan_store.list(pot_id="capture")
    }
    assert keys == {legacy_id}
    assert runtime.backend.mutation.current_version("capture") == 1
