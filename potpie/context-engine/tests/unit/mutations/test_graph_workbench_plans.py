from __future__ import annotations

import json
import multiprocessing
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest
from potpie_context_engine.core.graph_plans import (
    GraphMutationPlanRecord,
    GraphMutationPlanStatus,
)
from potpie_context_engine.core.ports.claim_query import ClaimQueryFilter
from potpie_context_engine.core.workbench_service import (
    GraphWorkbenchService,
)

from potpie_context_engine.adapters.outbound.graph.backends.embedded_backend import (
    EmbeddedGraphBackend,
)
from potpie_context_engine.adapters.outbound.graph.backends.in_memory_backend import (
    InMemoryGraphBackend,
)
from potpie_context_engine.adapters.outbound.graph.plan_stores.local_sqlite import (
    LocalSqliteGraphPlanStore,
)


pytestmark = pytest.mark.unit

POT = "p"


class _MemoryPlanStore:
    def __init__(self) -> None:
        self.records: dict[tuple[str, str], GraphMutationPlanRecord] = {}
        self.lock = threading.Lock()

    def reserve_idempotency(self, *, record, idempotency_key, request_fingerprint):
        from potpie_context_engine.core.mutation_execution import (
            request_fingerprint as fingerprint,
        )

        with self.lock:
            for existing in self.records.values():
                if (
                    existing.pot_id == record.pot_id
                    and existing.reserves_idempotency
                    and existing.original_payload.get("idempotency_key")
                    == idempotency_key
                ):
                    if fingerprint(existing.original_payload) != request_fingerprint:
                        raise ValueError("idempotency_key has different content")
                    return existing, False
            self.records[(record.pot_id, record.plan_id)] = record
            return record, True

    def save(self, record: GraphMutationPlanRecord) -> None:
        with self.lock:
            self.records[(record.pot_id, record.plan_id)] = record

    def get(self, *, pot_id: str, plan_id: str) -> GraphMutationPlanRecord | None:
        with self.lock:
            return self.records.get((pot_id, plan_id))

    def compare_and_set(
        self,
        *,
        expected: GraphMutationPlanRecord,
        replacement: GraphMutationPlanRecord,
    ) -> bool:
        key = (expected.pot_id, expected.plan_id)
        with self.lock:
            if self.records.get(key) != expected:
                return False
            self.records[key] = replacement
            return True

    def list(
        self,
        *,
        pot_id: str,
        plan_id: str | None = None,
        mutation_id: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        limit: int | None = None,
    ) -> tuple[GraphMutationPlanRecord, ...]:
        with self.lock:
            records = [
                record for (pid, _), record in self.records.items() if pid == pot_id
            ]
        if plan_id:
            records = [record for record in records if record.plan_id == plan_id]
        if mutation_id:
            records = [
                record for record in records if record.mutation_id == mutation_id
            ]
        if since or until:
            records = [
                record
                for record in records
                if _record_in_window(record, since=since, until=until)
            ]
        records.sort(
            key=lambda record: record.committed_at or record.created_at,
            reverse=True,
        )
        if limit is not None and limit >= 0:
            records = records[:limit]
        return tuple(records)


class _RacingPlanStore(_MemoryPlanStore):
    def __init__(self) -> None:
        super().__init__()
        self.commit_claims = threading.Barrier(2)
        self.claim_rejected = threading.Event()
        self.rejected_claim_observed = threading.Event()

    def get(self, *, pot_id: str, plan_id: str) -> GraphMutationPlanRecord | None:
        record = super().get(pot_id=pot_id, plan_id=plan_id)
        if (
            self.claim_rejected.is_set()
            and record is not None
            and record.status == GraphMutationPlanStatus.committing.value
        ):
            self.rejected_claim_observed.set()
        return record

    def compare_and_set(
        self,
        *,
        expected: GraphMutationPlanRecord,
        replacement: GraphMutationPlanRecord,
    ) -> bool:
        if replacement.status == GraphMutationPlanStatus.committing.value:
            self.commit_claims.wait(timeout=5)
        claimed = super().compare_and_set(
            expected=expected,
            replacement=replacement,
        )
        if replacement.status == GraphMutationPlanStatus.committing.value:
            if claimed:
                assert self.rejected_claim_observed.wait(timeout=5)
            else:
                self.claim_rejected.set()
        return claimed


class _ProcessRacingLocalStore(LocalSqliteGraphPlanStore):
    __slots__ = ("loaded",)

    def __init__(self, *, home, loaded) -> None:
        super().__init__(home=home)
        self.loaded = loaded

    def _load(self):
        state = super()._load()
        try:
            self.loaded.wait(timeout=1)
        except threading.BrokenBarrierError:
            pass
        return state


def _local_json_cas_worker(
    home,
    expected,
    replacement,
    ready,
    loaded,
    results,
) -> None:
    store = _ProcessRacingLocalStore(home=home, loaded=loaded)
    ready.wait(timeout=5)
    try:
        changed = store.compare_and_set(
            expected=expected,
            replacement=replacement,
        )
    except Exception as exc:
        results.put(("error", repr(exc)))
    else:
        results.put(("ok", changed))


def _embedded_commit_worker(home, plans_home, plan_id, ready, results) -> None:
    service = GraphWorkbenchService(
        backend=EmbeddedGraphBackend(home=home),
        plan_store=LocalSqliteGraphPlanStore(home=plans_home),
    )
    ready.wait(timeout=5)
    result = service.commit(plan_id, pot_id=POT)
    results.put((result.status, result.ok))


def _idempotency_propose_worker(home, seconds, ready, results) -> None:
    service = GraphWorkbenchService(
        backend=InMemoryGraphBackend(),
        plan_store=LocalSqliteGraphPlanStore(home=home),
    )
    ready.wait(timeout=5)
    proposal = service.propose(
        _timeout_payload(seconds, idempotency_key="request:race"), pot_id=POT
    )
    results.put((proposal.status, proposal.ok, proposal.plan_id))


class _RaiseOnceMutation:
    @property
    def capabilities(self):
        return self.inner.capabilities

    def __init__(self, inner, *, after_side_effect: bool) -> None:
        self.inner = inner
        self.after_side_effect = after_side_effect
        self.mutation_ids: list[str | None] = []
        self.raised = False

    def current_version(self, pot_id):
        return self.inner.current_version(pot_id)

    def compare_and_apply(self, plan, **kwargs):
        provenance = kwargs.get("provenance_context")
        self.mutation_ids.append(
            provenance.mutation_id if provenance is not None else None
        )
        if not self.raised:
            self.raised = True
            if self.after_side_effect:
                self.inner.compare_and_apply(plan, **kwargs)
            raise RuntimeError("injected mutation failure")
        return self.inner.compare_and_apply(plan, **kwargs)

    def lookup_execution(self, plan, **kwargs):
        return self.inner.lookup_execution(plan, **kwargs)


def _service() -> tuple[GraphWorkbenchService, InMemoryGraphBackend, _MemoryPlanStore]:
    backend = InMemoryGraphBackend()
    store = _MemoryPlanStore()
    return GraphWorkbenchService(backend=backend, plan_store=store), backend, store


def test_concurrent_commit_claims_a_plan_before_mutating() -> None:
    mutation_count = 0
    mutation_lock = threading.Lock()

    def count_mutation() -> None:
        nonlocal mutation_count
        with mutation_lock:
            mutation_count += 1

    backend = InMemoryGraphBackend(on_change=count_mutation)
    store = _RacingPlanStore()
    workbench = GraphWorkbenchService(backend=backend, plan_store=store)
    proposal = workbench.propose(_link_payload(), pot_id=POT)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(workbench.commit, proposal.plan_id, pot_id=POT)
        second = pool.submit(workbench.commit, proposal.plan_id, pot_id=POT)
        results = (first.result(), second.result())

    assert sum(result.ok for result in results) == 1
    winner = next(result for result in results if result.ok)
    loser = next(result for result in results if not result.ok)
    assert winner.mutation_id
    assert loser.mutation_id == winner.mutation_id
    assert "concurrent" in (loser.detail or "")
    stored = store.get(pot_id=POT, plan_id=proposal.plan_id)
    assert stored is not None
    assert stored.status == "committed"
    assert mutation_count == 1
    assert {result.mutation_id for result in results if result.mutation_id} == {
        stored.mutation_id
    }


def test_crashed_committing_plan_has_single_stale_recovery_claimer() -> None:
    mutation_count = 0
    mutation_lock = threading.Lock()

    def count_mutation() -> None:
        nonlocal mutation_count
        with mutation_lock:
            mutation_count += 1

    backend = InMemoryGraphBackend(on_change=count_mutation)
    store = _RacingPlanStore()
    workbench = GraphWorkbenchService(
        backend=backend,
        plan_store=store,
        commit_claim_timeout_seconds=1,
    )
    proposal = workbench.propose(_link_payload(), pot_id=POT)
    proposed = store.get(pot_id=POT, plan_id=proposal.plan_id)
    assert proposed is not None
    store.save(
        replace(
            proposed,
            status=GraphMutationPlanStatus.committing.value,
            mutation_id=proposed.mutation_id,
            commit_attempt_id="attempt:crashed-worker",
            commit_attempt_started_at=datetime.now(timezone.utc)
            - timedelta(seconds=10),
        )
    )

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(
            workbench.commit,
            proposal.plan_id,
            pot_id=POT,
            recover_stale=True,
        )
        second = pool.submit(
            workbench.commit,
            proposal.plan_id,
            pot_id=POT,
            recover_stale=True,
        )
        results = (first.result(), second.result())

    assert sum(result.ok for result in results) == 1
    assert mutation_count == 1
    assert {result.mutation_id for result in results} == {proposed.mutation_id}
    stored = store.get(pot_id=POT, plan_id=proposal.plan_id)
    assert stored is not None
    assert stored.status == GraphMutationPlanStatus.committed.value
    assert stored.commit_attempt_id is None
    assert stored.commit_attempt_started_at is None


def test_stale_recovery_during_backend_callback_does_not_reapply() -> None:
    callback_entered = threading.Event()
    release_callback = threading.Event()
    mutation_count = 0

    def block_after_mutation() -> None:
        nonlocal mutation_count
        mutation_count += 1
        callback_entered.set()
        assert release_callback.wait(timeout=10)

    backend = InMemoryGraphBackend(on_change=block_after_mutation)
    store = _MemoryPlanStore()
    workbench = GraphWorkbenchService(
        backend=backend,
        plan_store=store,
        commit_claim_timeout_seconds=0,
    )
    proposal = workbench.propose(_link_payload(), pot_id=POT)

    with ThreadPoolExecutor(max_workers=2) as pool:
        owner = pool.submit(workbench.commit, proposal.plan_id, pot_id=POT)
        assert callback_entered.wait(timeout=10)
        active = store.get(pot_id=POT, plan_id=proposal.plan_id)
        assert active is not None
        store.save(
            replace(
                active,
                commit_attempt_started_at=datetime.now(timezone.utc)
                - timedelta(seconds=10),
            )
        )
        recovering = pool.submit(
            workbench.commit,
            proposal.plan_id,
            pot_id=POT,
            recover_stale=True,
        ).result(timeout=10)
        release_callback.set()
        committed = owner.result(timeout=10)

    assert recovering.ok is True
    assert recovering.status == GraphMutationPlanStatus.committed.value
    assert committed.ok is True
    assert recovering.mutation_id == committed.mutation_id
    assert mutation_count == 1
    assert len(backend.claim_query.find_claims(ClaimQueryFilter(pot_id=POT))) == 1


def _link_payload(
    subject: str = "service:payments-api", object_: str = "service:ledger-api"
) -> dict:
    return {
        "operations": [
            {
                "op": "link_entities",
                "subgraph": "infra_topology",
                "subject": {"key": subject, "type": "Service"},
                "predicate": "DEPENDS_ON",
                "object": {"key": object_, "type": "Service"},
                "truth": "source_observation",
                "evidence": [{"source_ref": "repo:manifest"}],
                "description": f"{subject} depends on {object_}",
            }
        ]
    }


def _timeout_payload(seconds: int, *, idempotency_key: str | None = None) -> dict:
    payload = _link_payload()
    payload["operations"][0]["description"] = f"Ledger timeout is {seconds} seconds"
    if idempotency_key is not None:
        payload["idempotency_key"] = idempotency_key
    return payload


def _entity_only_payload() -> dict:
    return {
        "operations": [
            {
                "op": "upsert_entity",
                "subject": {
                    "key": "feature:widget-cache",
                    "type": "Feature",
                    "name": "Widget cache",
                    "summary": "caches rendered widgets",
                    "description": "retrieval card for the widget cache feature",
                },
            }
        ]
    }


def _bare_event_payload() -> dict:
    return {
        "operations": [
            {
                "op": "append_event",
                "verb": "merged_pr",
                "occurred_at": "2026-08-01T10:00:00Z",
                "description": "merged PR 42 fixing the widget cache",
                "evidence": [{"source_ref": "github:acme/widgets#pr/42"}],
            }
        ]
    }


def _timeline_event_payload() -> dict:
    return {
        "operations": [
            {
                "op": "append_event",
                "verb": "merged_pr",
                "occurred_at": "2026-08-01T10:00:00Z",
                "description": "merged PR 42 fixing the widget cache",
                "actor": {"key": "person:alice", "type": "Person"},
                "targets": [{"key": "service:payments-api", "type": "Service"}],
                "evidence": [{"source_ref": "github:acme/widgets#pr/42"}],
            }
        ]
    }


def _owner_payload(team: str) -> dict:
    return {
        "operations": [
            {
                "op": "link_entities",
                "subgraph": "owners",
                "subject": {"key": "service:payments-api", "type": "Service"},
                "predicate": "OWNED_BY",
                "object": {"key": team, "type": "Team"},
                "truth": "source_observation",
                "evidence": [{"source_ref": "repo:owners"}],
                "description": f"payments-api is owned by {team}",
            }
        ]
    }


def _end_relation_payload() -> dict:
    return {
        "operations": [
            {
                "op": "end_relation_validity",
                "subgraph": "infra_topology",
                "subject": {"key": "service:payments-api", "type": "Service"},
                "predicate": "DEPENDS_ON",
                "object": {"key": "service:ledger-api", "type": "Service"},
                "reason": "dependency removed",
            }
        ]
    }


def _patch_entity_payload() -> dict:
    return {
        "operations": [
            {
                "op": "patch_entity",
                "subject": {"key": "service:payments-api", "type": "Service"},
                "patch": {"summary": "Payments API service"},
                "expected_entity_version": "entity-version:1",
                "reason": "tighten display metadata",
            }
        ]
    }


def _transition_state_payload() -> dict:
    return {
        "operations": [
            {
                "op": "transition_state",
                "subject": {"key": "decision:adr-1", "type": "Decision"},
                "from_state": "proposed",
                "to_state": "accepted",
                "expected_entity_version": "entity-version:2",
                "reason": "ADR approved by maintainers",
                "observed_at": "2026-06-15T10:00:00+00:00",
            }
        ]
    }


def _supersede_claim_payload() -> dict:
    return {
        "operations": [
            {
                "op": "supersede_claim",
                "subgraph": "infra_topology",
                "subject": {"key": "service:payments-api", "type": "Service"},
                "predicate": "DEPENDS_ON",
                "object": {"key": "service:ledger-api", "type": "Service"},
                "superseded_by": {"key": "service:ledger-v2", "type": "Service"},
                "reason": "dependency target changed",
                "description": "payments-api now depends on ledger-v2",
            }
        ]
    }


def _merge_duplicate_entities_payload() -> dict:
    return {
        "operations": [
            {
                "op": "merge_duplicate_entities",
                "subject": {"key": "service:payments-api-v1", "type": "Service"},
                "object": {"key": "service:payments-api", "type": "Service"},
                "external_ids": {
                    "losing": {"source": "manifest:payments-api-v1.yaml"},
                    "winning": {"source": "manifest:payments-api.yaml"},
                },
                "reason": "manifests refer to the same deployable service",
                "description": "payments-api-v1 is a duplicate identity for payments-api",
            }
        ]
    }


def test_propose_persists_plan_without_writing_graph_facts() -> None:
    workbench, backend, store = _service()

    proposal = workbench.propose(_link_payload(), pot_id=POT)

    assert proposal.ok is True
    assert proposal.status == "validated"
    assert store.get(pot_id=POT, plan_id=proposal.plan_id) is not None
    assert backend.claim_query.find_claims(ClaimQueryFilter(pot_id=POT)) == []


def test_commit_applies_exact_stored_plan_by_id() -> None:
    workbench, backend, _store = _service()
    proposal = workbench.propose(_link_payload(), pot_id=POT)

    result = workbench.commit(proposal.plan_id, pot_id=POT)

    assert result.ok is True
    assert result.status == "committed"
    assert result.mutation_id
    rows = backend.claim_query.find_claims(ClaimQueryFilter(pot_id=POT))
    assert len(rows) == 1
    assert rows[0].predicate == "DEPENDS_ON"


def test_retrying_committed_plan_returns_persisted_receipt() -> None:
    workbench, _backend, store = _service()
    proposal = workbench.propose(_link_payload(), pot_id=POT)
    committed = workbench.commit(proposal.plan_id, pot_id=POT)
    stored = store.get(pot_id=POT, plan_id=proposal.plan_id)

    retried = workbench.commit(proposal.plan_id, pot_id=POT)

    assert stored is not None
    assert retried.ok is True
    assert retried.status == GraphMutationPlanStatus.committed.value
    assert retried.mutation_id == committed.mutation_id == stored.mutation_id
    assert retried.applied_at == committed.applied_at == stored.committed_at
    assert retried.expected_subgraph_versions == stored.expected_subgraph_versions
    assert retried.current_subgraph_versions == stored.current_subgraph_versions
    assert retried.new_subgraph_versions == stored.final_subgraph_versions
    assert retried.diff == stored.diff
    assert retried.claim_keys == committed.claim_keys


def test_backend_exception_before_side_effect_releases_plan_for_retry() -> None:
    workbench, backend, store = _service()
    flaky = _RaiseOnceMutation(backend.mutation, after_side_effect=False)
    backend._mutation = flaky
    proposal = workbench.propose(_link_payload(), pot_id=POT)

    failed = workbench.commit(proposal.plan_id, pot_id=POT)
    failed_record = store.get(pot_id=POT, plan_id=proposal.plan_id)

    assert failed.ok is False
    assert failed.status == GraphMutationPlanStatus.error.value
    assert failed.mutation_id
    assert failed_record is not None
    assert failed_record.status == GraphMutationPlanStatus.error.value
    assert failed_record.commit_attempt_id is None
    assert failed_record.commit_attempt_started_at is None
    assert failed.detail == "backend_exception: backend mutation failed unexpectedly"
    assert failed_record.detail == failed.detail
    assert "injected mutation failure" not in failed.detail
    assert backend.claim_query.find_claims(ClaimQueryFilter(pot_id=POT)) == []

    retried = workbench.commit(proposal.plan_id, pot_id=POT)

    assert retried.ok is True
    assert retried.mutation_id == failed.mutation_id
    assert flaky.mutation_ids == [failed.mutation_id, failed.mutation_id]


def test_retry_after_confirmed_absence_rechecks_graph_versions() -> None:
    workbench, backend, _store = _service()
    flaky = _RaiseOnceMutation(backend.mutation, after_side_effect=False)
    backend._mutation = flaky
    stale = workbench.propose(_link_payload(), pot_id=POT)

    failed = workbench.commit(stale.plan_id, pot_id=POT)
    fresh = workbench.propose(
        _link_payload(subject="service:api", object_="service:db"),
        pot_id=POT,
    )
    assert workbench.commit(fresh.plan_id, pot_id=POT).ok

    retried = workbench.commit(stale.plan_id, pot_id=POT)

    assert failed.status == GraphMutationPlanStatus.error.value
    assert retried.ok is False
    assert retried.status == GraphMutationPlanStatus.conflict.value
    assert retried.expected_subgraph_versions["_global"] == 0
    assert retried.current_subgraph_versions["_global"] > 0
    assert flaky.mutation_ids.count(failed.mutation_id) == 1


def test_backend_exception_after_side_effect_records_commit_once() -> None:
    mutation_count = 0

    def count_mutation() -> None:
        nonlocal mutation_count
        mutation_count += 1

    backend = InMemoryGraphBackend(on_change=count_mutation)
    store = _MemoryPlanStore()
    workbench = GraphWorkbenchService(backend=backend, plan_store=store)
    flaky = _RaiseOnceMutation(backend.mutation, after_side_effect=True)
    backend._mutation = flaky
    proposal = workbench.propose(_link_payload(), pot_id=POT)

    # The write landed before the error, so the commit reports it as landed.
    first = workbench.commit(proposal.plan_id, pot_id=POT)
    rows_after_first = backend.claim_query.find_claims(ClaimQueryFilter(pot_id=POT))
    retried = workbench.commit(proposal.plan_id, pot_id=POT)
    rows_after_retry = backend.claim_query.find_claims(ClaimQueryFilter(pot_id=POT))

    assert first.ok is True
    assert first.status == GraphMutationPlanStatus.committed.value
    assert first.mutation_id
    assert len(rows_after_first) == 1
    assert rows_after_first[0].mutation_id == first.mutation_id
    assert retried.ok is True
    assert retried.mutation_id == first.mutation_id
    assert flaky.mutation_ids == [first.mutation_id]
    assert mutation_count == 1
    assert len(rows_after_retry) == 1
    assert rows_after_retry[0].mutation_id == first.mutation_id
    stored = store.get(pot_id=POT, plan_id=proposal.plan_id)
    assert stored is not None
    assert stored.status == GraphMutationPlanStatus.committed.value


def test_commit_verify_reads_back_claim_and_quality_summary() -> None:
    workbench, _backend, _store = _service()
    proposal = workbench.propose(_link_payload(), pot_id=POT)

    result = workbench.commit(proposal.plan_id, pot_id=POT, verify=True)

    assert result.ok is True
    assert result.verification is not None
    assert result.verification.ok is True
    assert result.verification.status == "ok"
    assert result.verification.readback_count == 1
    assert result.verification.readback_claim_keys == proposal.claim_keys
    assert result.verification.missing_claim_keys == ()
    assert result.verification.quality_status == "ok"
    assert result.to_dict()["verification"]["readback_count"] == 1


def test_commit_verify_says_when_a_plan_asserted_no_claims() -> None:
    # An entity-only plan reads nothing back, so the plain "ok" it used to
    # report was verification of nothing at all.
    workbench, backend, _store = _service()
    proposal = workbench.propose(_entity_only_payload(), pot_id=POT)
    assert proposal.claim_keys == ()

    result = workbench.commit(proposal.plan_id, pot_id=POT, verify=True)

    assert result.ok is True
    assert result.verification is not None
    assert result.verification.status == "no_claims"
    assert result.verification.readback_count == 0
    assert "no claim keys" in (result.verification.detail or "")
    assert result.verification.warnings
    assert result.recommended_next_action
    assert backend.claim_query.find_claims(ClaimQueryFilter(pot_id=POT)) == []


def test_propose_rejects_an_event_that_would_write_nothing() -> None:
    # append_event lowers to one claim per actor/target/mention. With none it
    # lowered to zero, committed clean, verified ok — and never reached the
    # timeline. The write is refused at the door instead.
    workbench, backend, _store = _service()

    proposal = workbench.propose(_bare_event_payload(), pot_id=POT)

    assert proposal.ok is False
    assert proposal.status == "invalid"
    assert any(issue.get("code") == "empty_event" for issue in proposal.issues)
    assert backend.claim_query.find_claims(ClaimQueryFilter(pot_id=POT)) == []


def test_commit_verify_reads_back_a_timeline_event(tmp_path) -> None:
    del tmp_path
    workbench, backend, _store = _service()
    proposal = workbench.propose(_timeline_event_payload(), pot_id=POT)
    assert proposal.ok is True
    assert proposal.claim_keys

    result = workbench.commit(proposal.plan_id, pot_id=POT, verify=True)

    assert result.ok is True
    assert result.verification is not None
    assert result.verification.status == "ok"
    assert result.verification.readback_count == len(proposal.claim_keys)
    assert backend.claim_query.find_claims(ClaimQueryFilter(pot_id=POT))


def test_commit_verify_flags_orphan_regression_after_singleton_supersession() -> None:
    workbench, backend, _store = _service()
    first = workbench.propose(_owner_payload("team:platform"), pot_id=POT)
    committed_first = workbench.commit(first.plan_id, pot_id=POT, verify=True)
    assert committed_first.verification is not None
    assert committed_first.verification.ok is True

    second = workbench.propose(_owner_payload("team:product"), pot_id=POT)
    committed_second = workbench.commit(second.plan_id, pot_id=POT, verify=True)

    assert committed_second.ok is True
    assert committed_second.verification is not None
    assert committed_second.verification.ok is False
    assert committed_second.verification.status == "degraded"
    # The prior owner is retained but invalidated, matching native singleton
    # semantics. Its newly orphaned entity still produces a quality regression.
    assert "conflicting_claims" not in committed_second.verification.quality_regressions
    assert "orphan_entities" in committed_second.verification.quality_regressions
    current = backend.claim_query.find_claims(
        ClaimQueryFilter(pot_id=POT, predicate_in=("OWNED_BY",))
    )
    assert [row.object_key for row in current] == ["team:product"]
    history = backend.claim_query.find_claims(
        ClaimQueryFilter(
            pot_id=POT, predicate_in=("OWNED_BY",), include_invalidated=True
        )
    )
    assert len(history) == 2
    assert committed_second.recommended_next_action


def test_commit_rejects_stale_plan_after_graph_version_changes() -> None:
    workbench, _backend, _store = _service()
    stale = workbench.propose(_link_payload(), pot_id=POT)
    fresh = workbench.propose(
        _link_payload(subject="service:api", object_="service:db"),
        pot_id=POT,
    )
    committed = workbench.commit(fresh.plan_id, pot_id=POT)
    assert committed.ok is True

    result = workbench.commit(stale.plan_id, pot_id=POT)

    assert result.ok is False
    assert result.status == "conflict"
    assert result.expected_subgraph_versions["_global"] == 0
    assert result.current_subgraph_versions["_global"] > 0


def test_commit_rejects_stale_same_count_claim_refresh() -> None:
    workbench, backend, _store = _service()
    initial = workbench.propose(_timeout_payload(10), pot_id=POT)
    assert workbench.commit(initial.plan_id, pot_id=POT).ok

    stale = workbench.propose(_timeout_payload(10), pot_id=POT)
    fresh = workbench.propose(_timeout_payload(10), pot_id=POT)
    assert workbench.commit(fresh.plan_id, pot_id=POT).ok
    assert len(backend.claim_query.find_claims(ClaimQueryFilter(pot_id=POT))) == 1

    rejected = workbench.commit(stale.plan_id, pot_id=POT)
    assert rejected.status == "conflict"
    rows = backend.claim_query.find_claims(ClaimQueryFilter(pot_id=POT))
    assert rows[0].fact == "Ledger timeout is 10 seconds"


def test_competing_plans_compare_and_apply_once_per_backend_instance() -> None:
    workbench, backend, _store = _service()
    first = workbench.propose(_timeout_payload(20), pot_id=POT)
    second = workbench.propose(_timeout_payload(30), pot_id=POT)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = tuple(
            future.result()
            for future in (
                pool.submit(workbench.commit, first.plan_id, pot_id=POT),
                pool.submit(workbench.commit, second.plan_id, pot_id=POT),
            )
        )

    assert sorted(result.status for result in results) == ["committed", "conflict"]
    rows = backend.claim_query.find_claims(ClaimQueryFilter(pot_id=POT))
    assert len(rows) == 1


def test_entity_only_update_advances_version_and_rejects_stale_plan() -> None:
    workbench, backend, _store = _service()
    stale_payload = _entity_only_payload()
    stale_payload["operations"][0]["subject"]["summary"] = "stale summary"
    fresh_payload = _entity_only_payload()
    fresh_payload["operations"][0]["subject"]["summary"] = "fresh summary"
    stale = workbench.propose(stale_payload, pot_id=POT)
    fresh = workbench.propose(fresh_payload, pot_id=POT)

    assert workbench.commit(fresh.plan_id, pot_id=POT).ok
    rejected = workbench.commit(stale.plan_id, pot_id=POT)

    assert rejected.status == "conflict"
    props = backend.claim_query.entity_properties(
        pot_id=POT, entity_key="feature:widget-cache"
    )
    assert props["summary"] == "fresh summary"


def test_embedded_competing_processes_atomically_compare_and_apply(tmp_path) -> None:
    graph_home = tmp_path / "graph"
    plans_home = tmp_path / "plans"
    service = GraphWorkbenchService(
        backend=EmbeddedGraphBackend(home=graph_home),
        plan_store=LocalSqliteGraphPlanStore(home=plans_home),
    )
    first = service.propose(_timeout_payload(20), pot_id=POT)
    second = service.propose(_timeout_payload(30), pot_id=POT)
    context = multiprocessing.get_context("spawn")
    ready = context.Barrier(2)
    results = context.Queue()
    processes = [
        context.Process(
            target=_embedded_commit_worker,
            args=(graph_home, plans_home, plan_id, ready, results),
        )
        for plan_id in (first.plan_id, second.plan_id)
    ]
    for process in processes:
        process.start()
    outcomes = [results.get(timeout=15) for _ in processes]
    for process in processes:
        process.join(timeout=15)
        assert process.exitcode == 0

    assert sorted(outcomes) == [("committed", True), ("conflict", False)]
    backend = EmbeddedGraphBackend(home=graph_home)
    assert backend.mutation.current_version(POT) == 1
    assert len(backend.claim_query.find_claims(ClaimQueryFilter(pot_id=POT))) == 1


def test_verify_detects_out_of_band_content_change_at_same_claim_key() -> None:
    workbench, backend, _store = _service()
    first = workbench.propose(_timeout_payload(10), pot_id=POT)
    assert workbench.commit(first.plan_id, pot_id=POT, verify=True).ok
    second = workbench.propose(_timeout_payload(30), pot_id=POT)
    assert not second.ok
    assert "explicit correction" in (second.detail or "")
    # Corruption outside the supported mutation boundary must still be detected.
    from dataclasses import replace

    backend.store.rows[0] = replace(
        backend.store.rows[0], fact="unexpected overwritten content"
    )

    verification = workbench.verify_commit(first.plan_id, pot_id=POT)
    assert verification.ok is False
    assert verification.status == "degraded"
    assert verification.content_readback["mismatches"]


def test_verify_detects_later_entity_property_change() -> None:
    workbench, backend, _store = _service()
    proposal = workbench.propose(_entity_only_payload(), pot_id=POT)
    assert workbench.commit(proposal.plan_id, pot_id=POT, verify=True).ok
    backend.store.set_entity_properties(
        pot_id=POT,
        entity_key="feature:widget-cache",
        properties={"summary": "changed after commit"},
    )

    verification = workbench.verify_commit(proposal.plan_id, pot_id=POT)

    assert verification.ok is False
    assert verification.content_readback["mismatches"]
    assert verification.content_readback["mismatches"][0]["entity_key"] == (
        "feature:widget-cache"
    )


def test_idempotency_key_replay_reuses_plan_and_changed_body_is_rejected() -> None:
    workbench, _backend, _store = _service()
    first = workbench.propose(
        _timeout_payload(10, idempotency_key="request:timeout"), pot_id=POT
    )
    replay = workbench.propose(
        _timeout_payload(10, idempotency_key="request:timeout"), pot_id=POT
    )
    conflict = workbench.propose(
        _timeout_payload(30, idempotency_key="request:timeout"), pot_id=POT
    )

    assert replay.plan_id == first.plan_id
    assert conflict.ok is False
    assert conflict.status == "invalid"
    assert "different content" in (conflict.detail or "")


def test_idempotency_key_binding_survives_plan_store_restart(tmp_path) -> None:
    backend = InMemoryGraphBackend()
    first_service = GraphWorkbenchService(
        backend=backend, plan_store=LocalSqliteGraphPlanStore(home=tmp_path)
    )
    first = first_service.propose(
        _timeout_payload(10, idempotency_key="request:persisted"), pot_id=POT
    )

    restarted = GraphWorkbenchService(
        backend=backend, plan_store=LocalSqliteGraphPlanStore(home=tmp_path)
    )
    replay = restarted.propose(
        _timeout_payload(10, idempotency_key="request:persisted"), pot_id=POT
    )
    conflict = restarted.propose(
        _timeout_payload(30, idempotency_key="request:persisted"), pot_id=POT
    )

    assert replay.plan_id == first.plan_id
    assert conflict.status == "invalid"


def test_conflicted_idempotent_request_requires_new_identity_after_restart(
    tmp_path,
) -> None:
    backend = InMemoryGraphBackend()
    store = LocalSqliteGraphPlanStore(home=tmp_path)
    service = GraphWorkbenchService(backend=backend, plan_store=store)
    stale = service.propose(
        _timeout_payload(20, idempotency_key="request:roll-forward"), pot_id=POT
    )
    intervening = service.propose(
        _link_payload(subject="service:api", object_="service:db"), pot_id=POT
    )
    assert service.commit(intervening.plan_id, pot_id=POT).ok
    assert service.commit(stale.plan_id, pot_id=POT).status == "conflict"

    restarted = GraphWorkbenchService(
        backend=backend, plan_store=LocalSqliteGraphPlanStore(home=tmp_path)
    )
    fresh = restarted.propose(
        _timeout_payload(20, idempotency_key="request:roll-forward"), pot_id=POT
    )

    assert fresh.plan_id == stale.plan_id
    assert not fresh.ok
    assert restarted.commit(fresh.plan_id, pot_id=POT).status == "conflict"
    fresh = restarted.propose(
        _timeout_payload(20, idempotency_key="request:new-preparation"), pot_id=POT
    )
    assert fresh.plan_id != stale.plan_id
    assert restarted.commit(fresh.plan_id, pot_id=POT).ok


def test_idempotency_key_different_bodies_race_atomically_across_processes(
    tmp_path,
) -> None:
    context = multiprocessing.get_context("spawn")
    ready = context.Barrier(2)
    results = context.Queue()
    processes = [
        context.Process(
            target=_idempotency_propose_worker,
            args=(tmp_path, seconds, ready, results),
        )
        for seconds in (10, 30)
    ]
    for process in processes:
        process.start()
    outcomes = [results.get(timeout=15) for _ in processes]
    for process in processes:
        process.join(timeout=15)
        assert process.exitcode == 0

    assert sorted((status, ok) for status, ok, _ in outcomes) == [
        ("invalid", False),
        ("validated", True),
    ]
    # The loser either lost the atomic reservation and stored nothing, or saw
    # the winner's plan first and stored a refused audit plan. Either way only
    # one plan owns the key.
    stored = LocalSqliteGraphPlanStore(home=tmp_path).list(pot_id=POT)
    assert [record.reserves_idempotency for record in stored].count(True) == 1


def test_medium_risk_plan_requires_approval_before_commit() -> None:
    workbench, _backend, _store = _service()
    seeded = workbench.propose(_link_payload(), pot_id=POT)
    assert workbench.commit(seeded.plan_id, pot_id=POT).ok
    proposal = workbench.propose(_end_relation_payload(), pot_id=POT)

    assert proposal.ok is True
    assert proposal.status == "review_required"
    blocked = workbench.commit(proposal.plan_id, pot_id=POT)
    assert blocked.ok is False
    assert blocked.status == "review_required"
    assert "approval required" in (blocked.detail or "")

    approved = workbench.commit(
        proposal.plan_id,
        pot_id=POT,
        approved_by="user:alice",
    )

    assert approved.ok is True
    assert approved.status == "committed"
    assert approved.approval is not None
    assert approved.approval.approved_by == "user:alice"


def test_patch_entity_plan_requires_approval_then_updates_entity_metadata() -> None:
    workbench, backend, _store = _service()
    proposal = workbench.propose(_patch_entity_payload(), pot_id=POT)

    assert proposal.ok is True
    assert proposal.status == "review_required"
    assert proposal.risk == "medium"
    assert proposal.diff.entity_upserts == 1
    blocked = workbench.commit(proposal.plan_id, pot_id=POT)
    assert blocked.ok is False
    assert "approval required" in (blocked.detail or "")

    committed = workbench.commit(
        proposal.plan_id,
        pot_id=POT,
        approved_by="user:alice",
    )

    assert committed.ok is True
    props = backend.store.entity_properties(
        pot_id=POT,
        entity_key="service:payments-api",
    )
    assert props["summary"] == "Payments API service"
    assert props["last_semantic_op"] == "patch_entity"
    history = workbench.history(pot_id=POT, entity_key="service:payments-api")
    assert any(entry.plan_id == proposal.plan_id for entry in history.entries)


def test_transition_state_commits_entity_state_and_audit_claim() -> None:
    workbench, backend, _store = _service()
    proposal = workbench.propose(_transition_state_payload(), pot_id=POT)

    assert proposal.ok is True
    assert proposal.status == "review_required"
    assert proposal.claim_keys
    committed = workbench.commit(
        proposal.plan_id,
        pot_id=POT,
        approved_by="user:alice",
    )

    assert committed.ok is True
    props = backend.store.entity_properties(pot_id=POT, entity_key="decision:adr-1")
    assert props["lifecycle_state"] == "accepted"
    assert props["previous_lifecycle_state"] == "proposed"
    rows = backend.claim_query.find_claims(ClaimQueryFilter(pot_id=POT))
    assert len(rows) == 1
    assert rows[0].predicate == "MENTIONS"
    assert rows[0].object_key == "decision:adr-1"
    assert rows[0].truth == "timeline_event"
    history = workbench.history(pot_id=POT, mutation_id=committed.mutation_id)
    assert {entry.kind for entry in history.entries} == {"plan", "claim"}


def test_supersede_claim_requires_approval_then_replaces_live_claim() -> None:
    workbench, backend, _store = _service()
    original = workbench.propose(_link_payload(), pot_id=POT)
    workbench.commit(original.plan_id, pot_id=POT)

    proposal = workbench.propose(_supersede_claim_payload(), pot_id=POT)

    assert proposal.ok is True
    assert proposal.status == "review_required"
    assert proposal.risk == "high"
    assert proposal.diff.edge_upserts == 2  # replacement and reviewed SUPERSEDES effect
    assert proposal.diff.invalidations == 1
    blocked = workbench.commit(proposal.plan_id, pot_id=POT)
    assert blocked.ok is False
    assert "approval required" in (blocked.detail or "")

    committed = workbench.commit(
        proposal.plan_id,
        pot_id=POT,
        approved_by="user:alice",
    )

    assert committed.ok is True
    live_rows = backend.claim_query.find_claims(ClaimQueryFilter(pot_id=POT))
    assert len(live_rows) == 2
    assert any(row.predicate == "SUPERSEDES" for row in live_rows)
    live_rows = [row for row in live_rows if row.predicate == "DEPENDS_ON"]
    assert live_rows[0].predicate == "DEPENDS_ON"
    assert live_rows[0].object_key == "service:ledger-v2"
    all_rows = backend.claim_query.find_claims(
        ClaimQueryFilter(pot_id=POT, include_invalidated=True)
    )
    assert len(all_rows) == 3
    all_rows = [row for row in all_rows if row.predicate == "DEPENDS_ON"]
    assert any(
        row.object_key == "service:ledger-api" and row.invalid_at for row in all_rows
    )
    history = workbench.history(pot_id=POT, entity_key="service:ledger-api")
    assert any(entry.plan_id == proposal.plan_id for entry in history.entries)


def test_merge_duplicate_entities_requires_approval_and_writes_merge_record() -> None:
    workbench, backend, _store = _service()
    proposal = workbench.propose(_merge_duplicate_entities_payload(), pot_id=POT)

    assert proposal.ok is True
    assert proposal.status == "review_required"
    assert proposal.risk == "high"
    assert proposal.diff.edge_upserts == 1
    assert proposal.diff.invalidations == 0
    blocked = workbench.commit(proposal.plan_id, pot_id=POT)
    assert blocked.ok is False
    assert "approval required" in (blocked.detail or "")

    committed = workbench.commit(
        proposal.plan_id,
        pot_id=POT,
        approved_by="user:alice",
    )

    assert committed.ok is True
    props = backend.store.entity_properties(
        pot_id=POT,
        entity_key="service:payments-api-v1",
    )
    assert props["merged_into"] == "service:payments-api"
    assert props["merge_status"] == "merged_duplicate"
    rows = backend.claim_query.find_claims(ClaimQueryFilter(pot_id=POT))
    assert len(rows) == 1
    assert rows[0].predicate == "RELATED_TO"
    assert rows[0].subject_key == "service:payments-api-v1"
    assert rows[0].object_key == "service:payments-api"
    assert rows[0].properties["merge_record"] is True
    history = workbench.history(pot_id=POT, entity_key="service:payments-api-v1")
    assert any(entry.plan_id == proposal.plan_id for entry in history.entries)


def test_local_sqlite_plan_store_round_trips_lowered_plan(tmp_path) -> None:
    store = LocalSqliteGraphPlanStore(home=tmp_path)
    workbench = GraphWorkbenchService(
        backend=InMemoryGraphBackend(),
        plan_store=store,
    )
    proposal = workbench.propose(_link_payload(), pot_id=POT)

    reloaded = LocalSqliteGraphPlanStore(home=tmp_path).get(
        pot_id=POT,
        plan_id=proposal.plan_id,
    )

    assert reloaded is not None
    assert reloaded.plan_id == proposal.plan_id
    assert reloaded.lowered_batch is not None
    assert reloaded.lowered_batch.edge_upserts[0].edge_type == "DEPENDS_ON"


def test_local_sqlite_plan_store_rejects_a_stale_state_transition(tmp_path) -> None:
    first_store = LocalSqliteGraphPlanStore(home=tmp_path)
    workbench = GraphWorkbenchService(
        backend=InMemoryGraphBackend(),
        plan_store=first_store,
    )
    proposal = workbench.propose(_link_payload(), pot_id=POT)
    expected = first_store.get(pot_id=POT, plan_id=proposal.plan_id)
    assert expected is not None
    attempt_started_at = datetime.now(timezone.utc)
    claimed = replace(
        expected,
        status=GraphMutationPlanStatus.committing.value,
        mutation_id=expected.mutation_id,
        commit_attempt_id="attempt:local-cas",
        commit_attempt_started_at=attempt_started_at,
    )

    second_store = LocalSqliteGraphPlanStore(home=tmp_path)
    assert second_store.compare_and_set(
        expected=expected,
        replacement=claimed,
    )
    assert not first_store.compare_and_set(
        expected=expected,
        replacement=replace(expected, status=GraphMutationPlanStatus.expired.value),
    )
    reloaded = first_store.get(pot_id=POT, plan_id=proposal.plan_id)
    assert reloaded is not None
    assert reloaded.mutation_id == expected.mutation_id
    assert reloaded.commit_attempt_id == "attempt:local-cas"
    assert reloaded.commit_attempt_started_at == attempt_started_at


def test_local_sqlite_plan_store_compare_and_set_is_process_safe(tmp_path) -> None:
    store = LocalSqliteGraphPlanStore(home=tmp_path)
    workbench = GraphWorkbenchService(
        backend=InMemoryGraphBackend(),
        plan_store=store,
    )
    proposal = workbench.propose(_link_payload(), pot_id=POT)
    expected = store.get(pot_id=POT, plan_id=proposal.plan_id)
    assert expected is not None
    replacements = (
        replace(expected, status=GraphMutationPlanStatus.committing.value),
        replace(expected, status=GraphMutationPlanStatus.expired.value),
    )

    context = multiprocessing.get_context("spawn")
    ready = context.Barrier(2)
    loaded = context.Barrier(2)
    results = context.Queue()
    processes = [
        context.Process(
            target=_local_json_cas_worker,
            args=(tmp_path, expected, replacement, ready, loaded, results),
        )
        for replacement in replacements
    ]
    for process in processes:
        process.start()
    try:
        for process in processes:
            process.join(timeout=10)
        outcomes = [results.get(timeout=2) for _ in processes]
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=2)
        results.close()

    assert all(process.exitcode == 0 for process in processes)
    assert sorted(outcomes) == [("ok", False), ("ok", True)]
    current = store.get(pot_id=POT, plan_id=proposal.plan_id)
    assert current is not None
    assert current.status in {
        GraphMutationPlanStatus.committing.value,
        GraphMutationPlanStatus.expired.value,
    }


def test_history_by_plan_shows_validation_commit_and_sources() -> None:
    workbench, _backend, _store = _service()
    proposal = workbench.propose(_link_payload(), pot_id=POT)
    committed = workbench.commit(proposal.plan_id, pot_id=POT)

    history = workbench.history(pot_id=POT, plan_id=proposal.plan_id)

    assert history.ok is True
    plan_entries = [entry for entry in history.entries if entry.kind == "plan"]
    assert len(plan_entries) == 1
    entry = plan_entries[0]
    assert entry.plan_id == proposal.plan_id
    assert entry.status == "committed"
    assert entry.mutation_id == committed.mutation_id
    assert "repo:manifest" in entry.source_refs
    assert entry.payload["validation_issues"] == []
    assert entry.payload["diff"]["claim_keys"] == list(committed.claim_keys)


def test_history_by_mutation_returns_plan_and_claim_rows() -> None:
    workbench, _backend, _store = _service()
    proposal = workbench.propose(_link_payload(), pot_id=POT)
    committed = workbench.commit(proposal.plan_id, pot_id=POT)

    history = workbench.history(pot_id=POT, mutation_id=committed.mutation_id)

    assert {entry.kind for entry in history.entries} == {"plan", "claim"}
    claim_entry = next(entry for entry in history.entries if entry.kind == "claim")
    assert claim_entry.mutation_id == committed.mutation_id
    assert claim_entry.claim_key in committed.claim_keys
    assert claim_entry.source_refs == ("repo:manifest",)


def test_plan_only_history_preserves_plan_when_claims_fill_the_page() -> None:
    workbench, _backend, _store = _service()
    proposal = workbench.propose(_link_payload(), pot_id=POT)
    committed = workbench.commit(proposal.plan_id, pot_id=POT)

    history = workbench.history(pot_id=POT, limit=1, include_claims=False)

    assert len(history.entries) == 1
    entry = history.entries[0]
    assert entry.kind == "plan"
    assert entry.status == "committed"
    assert entry.plan_id == proposal.plan_id
    assert entry.mutation_id == committed.mutation_id
    assert entry.payload["diff"]["claims_asserted"] == len(committed.claim_keys)
    assert workbench.history(pot_id="other", include_claims=False).entries == ()


def test_history_by_entity_includes_invalidated_claims() -> None:
    workbench, backend, _store = _service()
    first = workbench.propose(_link_payload(), pot_id=POT)
    workbench.commit(first.plan_id, pot_id=POT)
    end = workbench.propose(_end_relation_payload(), pot_id=POT)
    workbench.commit(end.plan_id, pot_id=POT, approved_by="user:alice")

    before = len(backend.claim_query.find_claims(ClaimQueryFilter(pot_id=POT)))
    history = workbench.history(pot_id=POT, entity_key="service:payments-api")
    after = len(backend.claim_query.find_claims(ClaimQueryFilter(pot_id=POT)))

    assert before == after
    claim_entries = [entry for entry in history.entries if entry.kind == "claim"]
    assert any(entry.status == "invalidated" for entry in claim_entries)
    assert any("service:payments-api" in entry.entity_keys for entry in history.entries)


def test_local_sqlite_plan_store_lists_history_records(tmp_path) -> None:
    store = LocalSqliteGraphPlanStore(home=tmp_path)
    workbench = GraphWorkbenchService(
        backend=InMemoryGraphBackend(),
        plan_store=store,
    )
    proposal = workbench.propose(_link_payload(), pot_id=POT)
    committed = workbench.commit(proposal.plan_id, pot_id=POT)

    records = LocalSqliteGraphPlanStore(home=tmp_path).list(
        pot_id=POT,
        mutation_id=committed.mutation_id,
    )

    assert len(records) == 1
    assert records[0].plan_id == proposal.plan_id


def _record_in_window(
    record: GraphMutationPlanRecord,
    *,
    since: datetime | None,
    until: datetime | None,
) -> bool:
    times = (record.created_at, record.committed_at)
    for value in times:
        if value is None:
            continue
        if since is not None and value < since:
            continue
        if until is not None and value > until:
            continue
        return True
    return False


# --- pre-approval on propose, conflict diagnostics, next actions --------------


def test_propose_with_approved_by_pre_approves_a_medium_risk_plan() -> None:
    """Two calls for a medium-risk write, not three: the approval rides on the
    plan, so the commit that follows needs no ``--approved-by`` of its own."""
    workbench, _backend, _store = _service()
    seeded = workbench.propose(_link_payload(), pot_id=POT)
    assert workbench.commit(seeded.plan_id, pot_id=POT).ok

    proposal = workbench.propose(
        _end_relation_payload(), pot_id=POT, approved_by="user:alice"
    )

    assert proposal.ok is True
    assert proposal.status == "validated"
    assert proposal.approval is not None
    assert proposal.approval.approved_by == "user:alice"
    assert proposal.to_dict()["approval"]["approved_by"] == "user:alice"
    assert proposal.recommended_next_action == (
        f"Commit with `potpie graph commit {proposal.plan_id} --verify`."
    )

    committed = workbench.commit(proposal.plan_id, pot_id=POT)

    assert committed.ok is True
    assert committed.status == "committed"
    assert committed.approval is not None
    assert committed.approval.approved_by == "user:alice"


def test_propose_without_approval_says_which_commit_will_go_through() -> None:
    workbench, _backend, _store = _service()
    seeded = workbench.propose(_link_payload(), pot_id=POT)
    assert workbench.commit(seeded.plan_id, pot_id=POT).ok

    proposal = workbench.propose(_end_relation_payload(), pot_id=POT)

    assert proposal.status == "review_required"
    assert proposal.approval is None
    assert proposal.to_dict()["approval"] is None
    assert proposal.recommended_next_action == (
        f"Review the plan, then run `potpie graph commit {proposal.plan_id} "
        "--approved-by <user-ref> --verify`."
    )
    assert "--allow-review-required" not in " ".join(proposal.warnings)

    blocked = workbench.commit(proposal.plan_id, pot_id=POT)

    assert blocked.status == "review_required"
    assert blocked.recommended_next_action == proposal.recommended_next_action


def test_a_validated_plan_recommends_a_verified_commit() -> None:
    workbench, _backend, _store = _service()

    proposal = workbench.propose(_link_payload(), pot_id=POT)

    assert proposal.status == "validated"
    assert proposal.recommended_next_action == (
        f"Commit with `potpie graph commit {proposal.plan_id} --verify`."
    )


def test_a_conflict_names_the_commits_that_landed_in_between() -> None:
    workbench, _backend, _store = _service()
    stale = workbench.propose(_link_payload(), pot_id=POT)
    fresh = workbench.propose(
        _link_payload(subject="service:api", object_="service:db"),
        pot_id=POT,
    )
    assert workbench.commit(fresh.plan_id, pot_id=POT).ok is True

    result = workbench.commit(stale.plan_id, pot_id=POT)

    assert result.ok is False
    assert result.status == "conflict"
    assert result.detail is not None
    assert "_global moved from 0 to " in result.detail
    assert f"1 commit(s) landed in between: {fresh.plan_id}" in result.detail
    assert "Plans pin the whole pot's version" in result.detail
    assert "nothing from this plan was applied" in result.detail
    assert result.recommended_next_action == (
        "Use a fresh idempotency_key and re-run `potpie graph propose`, then commit the new "
        "plan_id; nothing from this plan was applied."
    )


def test_deferred_verification_returns_receipt_and_retry_never_writes_twice(
    monkeypatch, tmp_path
) -> None:
    from potpie_context_engine.core import workbench_service

    workbench, backend, store = _service()
    proposal = workbench.propose(_link_payload(), pot_id=POT)
    store = LocalSqliteGraphPlanStore(home=tmp_path)
    # Seed the persisted store before committing, so both CAS transitions are exercised.
    store.save(workbench.plan_store.get(plan_id=proposal.plan_id, pot_id=POT))
    workbench.plan_store = store
    original_verify = workbench_service._verify_ingestion_commit

    def blocked_verification(*args, **kwargs):
        raise AssertionError("verification ran before receipt was returned")

    monkeypatch.setattr(
        workbench_service, "_verify_ingestion_commit", blocked_verification
    )
    receipt = workbench.commit(
        proposal.plan_id, pot_id=POT, verify=True, defer_verification=True
    )
    assert receipt.ok and receipt.verification is None
    record = store.get(plan_id=proposal.plan_id, pot_id=POT)
    assert record.verification_quality_before is not None
    # Persisted baseline survives a real JSON round trip/restart.
    restored = GraphMutationPlanRecord.from_dict(
        json.loads(json.dumps(record.to_dict()))
    )
    assert restored.verification_quality_before == record.verification_quality_before
    store.save(restored)
    assert (
        workbench.commit_status(proposal.plan_id, pot_id=POT).mutation_id
        == receipt.mutation_id
    )
    assert (
        workbench.commit_status(proposal.plan_id, pot_id="other").status == "not_found"
    )

    def forbidden_apply(*args, **kwargs):
        raise AssertionError("retry applied the mutation again")

    monkeypatch.setattr(type(backend.mutation), "apply", forbidden_apply)
    monkeypatch.setattr(workbench_service, "_verify_ingestion_commit", original_verify)
    verified = workbench.verify_commit(proposal.plan_id, pot_id=POT)
    assert verified.ok and verified.readback_count == 1
    retry = workbench.commit(proposal.plan_id, pot_id=POT, verify=True)
    assert retry.mutation_id == receipt.mutation_id
    assert retry.verification.ok and retry.verification.readback_count == 1


def test_separate_verification_preserves_quality_regression() -> None:
    workbench, _, _ = _service()
    first = workbench.propose(_owner_payload("team:platform"), pot_id=POT)
    assert workbench.commit(first.plan_id, pot_id=POT).ok
    second = workbench.propose(_owner_payload("team:backend"), pot_id=POT)
    assert workbench.commit(
        second.plan_id, pot_id=POT, verify=True, defer_verification=True
    ).ok
    verification = workbench.verify_commit(second.plan_id, pot_id=POT)
    assert verification.status == "degraded"
    assert verification.quality_regressions


def test_verification_without_baseline_does_not_invent_quality_delta() -> None:
    workbench, _, _ = _service()
    proposal = workbench.propose(_link_payload(), pot_id=POT)
    assert (
        workbench.verify_commit(proposal.plan_id, pot_id=POT).status == "not_committed"
    )
    workbench.commit(proposal.plan_id, pot_id=POT)
    verification = workbench.verify_commit(proposal.plan_id, pot_id=POT)
    assert verification.readback_count == 1
    assert verification.quality_delta == {}
    assert any("baseline unavailable" in warning for warning in verification.warnings)


@pytest.mark.parametrize(
    "status", ["conflict", "expired", "invalid", "abandoned", "error"]
)
def test_commit_status_preserves_durable_failure_and_repair(status) -> None:
    workbench, _, store = _service()
    proposal = workbench.propose(_link_payload(), pot_id=POT)
    record = store.get(plan_id=proposal.plan_id, pot_id=POT)
    store.save(replace(record, status=status, detail="original failure detail"))
    result = workbench.commit_status(proposal.plan_id, pot_id=POT)
    assert not result.ok and result.status == status
    assert result.detail == "original failure detail"
    assert "recover_stale" not in result.recommended_next_action
    assert (
        "backend readiness" if status == "error" else "fresh proposal"
    ) in result.recommended_next_action


def test_empty_prepared_commit_gets_authoritative_receipt_without_revision() -> None:
    from dataclasses import replace
    from potpie_context_engine.core.mutation_execution import batch_fingerprint
    from potpie_context_engine.core.reconciliation import MutationBatch

    workbench, backend, store = _service()
    proposal = workbench.propose(_link_payload(), pot_id=POT)
    record = store.get(pot_id=POT, plan_id=proposal.plan_id)
    batch = MutationBatch()
    record = replace(
        record,
        lowered_batch=batch,
        prepared=replace(
            record.prepared,
            batch_fingerprint=batch_fingerprint(batch),
        ),
    )
    store.save(record)
    result = workbench.commit(record.plan_id, pot_id=POT)
    assert result.ok
    assert backend.mutation.current_version(POT) == 0
    lookup = backend.mutation.lookup_execution(
        batch, expected_pot_id=POT, mutation_id=result.mutation_id
    )
    assert lookup.state == "completed"
    assert (
        lookup.result.execution.version_before
        == lookup.result.execution.version_after
        == 0
    )
    assert (
        workbench.commit(record.plan_id, pot_id=POT).mutation_id == result.mutation_id
    )


def test_proposals_read_only_the_claims_they_name(monkeypatch) -> None:
    from potpie_context_engine.adapters.outbound.graph.in_memory_reader import (
        InMemoryClaimQueryStore,
    )

    workbench, _backend, _store = _service()
    seeded = workbench.propose(_link_payload(), pot_id=POT)
    assert workbench.commit(seeded.plan_id, pot_id=POT).ok
    filters: list[ClaimQueryFilter] = []
    find_claims = InMemoryClaimQueryStore.find_claims

    def recording(self, filter_):
        filters.append(filter_)
        return find_claims(self, filter_)

    monkeypatch.setattr(InMemoryClaimQueryStore, "find_claims", recording)

    proposal = workbench.propose(_end_relation_payload(), pot_id=POT)

    assert proposal.ok is True
    assert filters
    axes = ("predicate_in", "subject_key_in", "object_key_in", "claim_key_in")
    axes += ("record_id_in",)
    assert all(any(getattr(f, axis) for axis in axes) for f in filters)
