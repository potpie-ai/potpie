# ruff: noqa: F811 - imported pytest fixtures are injected as test parameters.
"""Modern native receipts prevent deleted or regressed revision reuse."""

import pytest

from potpie_context_engine.adapters.outbound.graph.falkordb_atomic import _ensure_state
from potpie_context_engine.core.mutation_execution import MutationPersistenceError
from potpie_context_engine.core.reconciliation import MutationBatch

from tests.integration.backends.test_falkordb_reliability import (
    backend,
    batch,
    context,
    graph as graph,
    snapshot,
)

pytestmark = pytest.mark.integration


def _two_receipts(graph):
    store, first, second = backend(graph), batch(), batch("second")
    store.mutation.compare_and_apply(
        first,
        expected_pot_id="p",
        expected_version=0,
        provenance_context=context(first),
    )
    store.mutation.compare_and_apply(
        second,
        expected_pot_id="p",
        expected_version=1,
        provenance_context=context(second, "m2", version=1, query=store.claim_query),
    )
    return store, first, second


def test_missing_revision_below_receipts_blocks_every_write_path(graph):
    store, first, _ = _two_receipts(graph)
    graph.query("MATCH (v:PotpieRevision {pot_id:'p'}) DELETE v")
    before, third = snapshot(graph), batch("must not commit")
    operations = (
        lambda: store.mutation.current_version("p"),
        lambda: store.mutation.lookup_execution(
            first, expected_pot_id="p", mutation_id="m1"
        ),
        lambda: store.mutation.lookup_execution(
            third, expected_pot_id="p", mutation_id="unseen"
        ),
        lambda: _ensure_state(graph, "p"),
        lambda: store.mutation.compare_and_apply(
            third,
            expected_pot_id="p",
            expected_version=0,
            provenance_context=context(third, "m3"),
        ),
        lambda: store.mutation.reset_pot("p", mutation_id="reset-corrupt"),
        lambda: store.snapshot.export_data(pot_id="p"),
    )
    for operation in operations:
        with pytest.raises(MutationPersistenceError, match="durable execution"):
            operation()
        assert snapshot(graph) == before


@pytest.mark.parametrize(("corruption", "version"), (("zero", 0), ("regressed", 1)))
def test_regressed_revision_is_caught_by_its_receipts_and_whole_pot_checks(
    graph, corruption, version
):
    # Writes check only their own receipt, so a revision below some other
    # receipt is reported by doctor, repair and export rather than per write.
    store, _, second = _two_receipts(graph)
    graph.query(
        "MATCH (v:PotpieRevision {pot_id:'p'}) SET v.version=$version",
        params={"version": version},
    )
    before = snapshot(graph)
    with pytest.raises(MutationPersistenceError, match="durable execution floor 2"):
        store.mutation.lookup_execution(second, expected_pot_id="p", mutation_id="m2")
    with pytest.raises(MutationPersistenceError, match="durable execution floor 2"):
        store.snapshot.export_data(pot_id="p")
    (issue,) = store.analytics.integrity("p")
    assert "durable execution floor 2" in issue
    (finding,) = store.analytics.repair("p").findings
    assert finding.target == "pot_integrity"
    # Export refuses this pot, so repair must not point to it as the backup.
    assert "`potpie graph export` refuses this pot" in finding.recommended_next_action
    assert snapshot(graph) == before


def test_versions_reused_after_a_regression_stay_reported_once_writes_catch_up(
    graph,
):
    # Writes check only their own receipt, so after the revision regresses to 1
    # they reuse version 2. The floor check passes again once the revision is
    # back at 2, so whole-pot checks must catch the reused version itself.
    store, _, _ = _two_receipts(graph)
    graph.query("MATCH (v:PotpieRevision {pot_id:'p'}) SET v.version=1")
    third = batch("third")
    store.mutation.compare_and_apply(
        third,
        expected_pot_id="p",
        expected_version=1,
        provenance_context=context(third, "m3", version=1, query=store.claim_query),
    )
    assert store.mutation.current_version("p") == 2
    with pytest.raises(MutationPersistenceError, match="more than one"):
        store.snapshot.export_data(pot_id="p")
    (issue,) = store.analytics.integrity("p")
    assert issue.startswith("receipts:")
    assert "revision 2 was produced by more than one execution receipt" in issue


def test_no_op_receipts_may_share_a_version(graph):
    store, empty = backend(graph), MutationBatch()
    for mutation_id in ("m1", "m2"):
        store.mutation.compare_and_apply(
            empty,
            expected_pot_id="p",
            expected_version=0,
            provenance_context=context(empty, mutation_id),
        )
    assert store.analytics.integrity("p") == ()


def test_modern_empty_receipt_requires_revision_even_when_floor_is_zero(graph):
    store, empty = backend(graph), MutationBatch()
    store.mutation.compare_and_apply(
        empty,
        expected_pot_id="p",
        expected_version=0,
        provenance_context=context(empty),
    )
    graph.query("MATCH (v:PotpieRevision {pot_id:'p'}) DELETE v")
    with pytest.raises(MutationPersistenceError, match="durable execution"):
        store.mutation.current_version("p")
    with pytest.raises(MutationPersistenceError, match="durable execution"):
        _ensure_state(graph, "p")
    assert graph.ro_query(
        "MATCH (v:PotpieRevision {pot_id:'p'}) RETURN count(v)"
    ).result_set == [[0]]


def test_revision_floor_is_pot_scoped(graph):
    store, plan = backend(graph), batch()
    store.mutation.compare_and_apply(
        plan, expected_pot_id="p", expected_version=0, provenance_context=context(plan)
    )
    graph.query("MATCH (v:PotpieRevision {pot_id:'p'}) DELETE v")
    assert store.mutation.current_version("unrelated") == 0
    _ensure_state(graph, "unrelated")
    assert store.mutation.current_version("unrelated") == 0


def test_journal_publication_cannot_advance_regressed_revision(graph):
    store, plan = backend(graph), batch()
    store.journal.activate(pot_id="p", rollback_enabled=True)
    store.mutation.compare_and_apply(
        plan, expected_pot_id="p", expected_version=0, provenance_context=context(plan)
    )
    graph.query("MATCH (v:PotpieRevision {pot_id:'p'}) SET v.version=0")
    before = snapshot(graph)
    with pytest.raises(MutationPersistenceError, match="durable execution floor 1"):
        store.journal.set_rollback_enabled(pot_id="p", enabled=False)
    assert snapshot(graph) == before


def test_duplicate_nested_json_key_cannot_lower_modern_receipt_revision_floor(graph):
    store, first = backend(graph), batch()
    store.mutation.compare_and_apply(
        first,
        expected_pot_id="p",
        expected_version=0,
        provenance_context=context(first),
    )
    payload = graph.ro_query(
        "MATCH (r:PotpieMutationReceipt {pot_id:'p',mutation_id:'m1'}) RETURN r.payload"
    ).result_set[0][0]
    marker = '"version_after": 1'
    assert payload.count(marker) == 1
    damaged = payload.replace(marker, '"version_after": 1, "version_after": 0')
    graph.query(
        "MATCH (r:PotpieMutationReceipt {pot_id:'p',mutation_id:'m1'}),"
        "(v:PotpieRevision {pot_id:'p'}) SET r.payload=$payload,v.version=0",
        params={"payload": damaged},
    )
    # Reading that receipt fails closed; whole-pot checks report it too.
    before = snapshot(graph)
    with pytest.raises(
        MutationPersistenceError, match="malformed native execution receipt"
    ) as raised:
        store.mutation.lookup_execution(first, expected_pot_id="p", mutation_id="m1")
    assert isinstance(raised.value.__cause__, ValueError)
    assert "duplicate storage key: version_after" in str(raised.value.__cause__)
    (issue,) = store.analytics.integrity("p")
    assert "malformed native execution receipt" in issue
    assert snapshot(graph) == before


def test_integrity_report_survives_the_missing_revision_it_reports(graph, tmp_path):
    from potpie_context_engine.adapters.outbound.graph.plan_stores import (
        LocalSqliteGraphPlanStore,
    )
    from potpie_context_engine.core.workbench_service import GraphWorkbenchService

    store, _, _ = _two_receipts(graph)
    graph.query("MATCH (v:PotpieRevision {pot_id:'p'}) DELETE v")
    workbench = GraphWorkbenchService(
        backend=store, plan_store=LocalSqliteGraphPlanStore(home=tmp_path)
    )
    report = workbench.quality(pot_id="p", report="integrity")
    assert [finding.kind for finding in report.findings] == ["pot_integrity"]
    assert "durable execution" in report.findings[0].summary
    assert report.subgraph_versions == {}
    with pytest.raises(MutationPersistenceError, match="durable execution"):
        workbench.quality(pot_id="p", report="stale-facts")
