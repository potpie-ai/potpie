"""Real private FalkorDBLite checks for atomic batch application."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from potpie_context_engine.core.errors import GraphMutationVersionConflict
from potpie_context_engine.core.graph_mutations import (
    EdgeUpsert,
    EntityUpsert,
    ProvenanceContext,
)
from potpie_context_engine.core.ports.claim_query import ClaimQueryFilter
from potpie_context_engine.core.reconciliation import MutationBatch
from potpie_context_engine.adapters.outbound.graph.backends.falkordb_backend import (
    FalkorDBGraphBackend,
)

from tests.embedded_falkordb import embedded_falkordb

pytest.importorskip("redislite.falkordb_client")
pytestmark = pytest.mark.integration


class Settings:
    def is_enabled(self):
        return True

    def falkordb_graph_name(self):
        return "atomic"


@pytest.fixture()
def graph(tmp_path: Path):
    # Parallel applies leave a multi-connection pool, which redislite's own
    # close() would leave running.
    with embedded_falkordb(tmp_path / "atomic.db") as db:
        yield db.select_graph("atomic")


def _plan(value: str) -> MutationBatch:
    return MutationBatch(
        entity_upserts=[
            EntityUpsert("service:web", ("Entity", "Service"), {"description": value})
        ]
    )


def _context(mid: str) -> ProvenanceContext:
    return ProvenanceContext(mutation_id=mid, source_event_id=f"source:{mid}")


def test_stale_parallel_apply_has_one_winner(graph) -> None:
    backend = FalkorDBGraphBackend(Settings(), graph_provider=lambda _pot: graph)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(
                backend.mutation.compare_and_apply,
                _plan(value),
                expected_pot_id="p",
                expected_version=0,
                provenance_context=_context(value),
            )
            for value in ("first", "second")
        ]
    outcomes = []
    for future in futures:
        try:
            outcomes.append(future.result().ok)
        except GraphMutationVersionConflict:
            outcomes.append(False)
    assert sorted(outcomes) == [False, True]
    assert backend.mutation.current_version("p") == 1


def test_entity_update_and_receipt_survive_backend_recreation(graph) -> None:
    first = FalkorDBGraphBackend(Settings(), graph_provider=lambda _pot: graph)
    result = first.mutation.compare_and_apply(
        _plan("updated"),
        expected_pot_id="p",
        expected_version=0,
        provenance_context=_context("m1"),
    )
    second = FalkorDBGraphBackend(Settings(), graph_provider=lambda _pot: graph)
    replay = second.mutation.compare_and_apply(
        _plan("updated"),
        expected_pot_id="p",
        expected_version=0,
        provenance_context=_context("m1"),
    )
    assert replay == result
    assert second.mutation.current_version("p") == 1
    props = second.claim_query.entity_properties(pot_id="p", entity_key="service:web")
    assert props["description"] == "updated"


def test_same_source_environment_claim_keys_remain_distinct(graph) -> None:
    backend = FalkorDBGraphBackend(Settings(), graph_provider=lambda _pot: graph)
    plan = MutationBatch(
        entity_upserts=[
            EntityUpsert("service:web", ("Entity", "Service")),
            EntityUpsert("service:db", ("Entity", "Service")),
        ],
        edge_upserts=[
            EdgeUpsert(
                "DEPENDS_ON",
                "service:web",
                "service:db",
                {
                    "source_ref": "config:shared",
                    "claim_key": f"claim:{env}",
                    "environment": env,
                    "truth": "source_observation",
                },
            )
            for env in ("prod", "staging")
        ],
    )
    result = backend.mutation.compare_and_apply(
        plan,
        expected_pot_id="p",
        expected_version=0,
        provenance_context=_context("scoped"),
    )
    assert result.mutation_summary.edge_upserts_applied == 2
    rows = backend.claim_query.find_claims(
        ClaimQueryFilter(pot_id="p", predicate_in=("DEPENDS_ON",))
    )
    assert {(row.environment, row.claim_key) for row in rows} == {
        ("prod", "claim:prod"),
        ("staging", "claim:staging"),
    }


def test_reset_advances_revision_preserves_receipt_and_blocks_stale_write(
    graph,
) -> None:
    backend = FalkorDBGraphBackend(Settings(), graph_provider=lambda _pot: graph)
    plan = _plan("before reset")
    original = backend.mutation.compare_and_apply(
        plan,
        expected_pot_id="p",
        expected_version=0,
        provenance_context=_context("original"),
    )
    report = backend.mutation.reset_pot("p")
    assert report["ok"] and report["version"] == 2
    assert not backend.claim_query.entity_properties(
        pot_id="p", entity_key="service:web"
    )
    with pytest.raises(GraphMutationVersionConflict):
        backend.mutation.compare_and_apply(
            _plan("stale"),
            expected_pot_id="p",
            expected_version=1,
            provenance_context=_context("stale"),
        )
    replay = backend.mutation.compare_and_apply(
        plan,
        expected_pot_id="p",
        expected_version=0,
        provenance_context=_context("original"),
    )
    assert replay == original
    assert not backend.claim_query.entity_properties(
        pot_id="p", entity_key="service:web"
    )


def test_raw_invalidation_is_atomic_and_advances_revision(graph) -> None:
    backend = FalkorDBGraphBackend(Settings(), graph_provider=lambda _pot: graph)
    plan = MutationBatch(
        entity_upserts=[
            EntityUpsert("service:web", ("Entity", "Service")),
            EntityUpsert("service:db", ("Entity", "Service")),
        ],
        edge_upserts=[
            EdgeUpsert(
                "DEPENDS_ON",
                "service:web",
                "service:db",
                {"claim_key": "claim:dependency", "source_ref": "config:one"},
            )
        ],
    )
    backend.mutation.compare_and_apply(
        plan,
        expected_pot_id="p",
        expected_version=0,
        provenance_context=_context("seed"),
    )
    assert (
        backend.mutation.invalidate(
            pot_id="p", claim_keys=["claim:dependency"], reason="retired"
        )
        == 1
    )
    assert backend.mutation.current_version("p") == 2
    rows = backend.claim_query.find_claims(
        ClaimQueryFilter(pot_id="p", include_invalidated=True)
    )
    assert len(rows) == 1
    assert rows[0].invalid_at is not None


@pytest.mark.parametrize("expiry_days", [7, -1], ids=["future", "expired"])
def test_evidence_marker_refresh_preserves_invalidation_and_claim(
    graph, expiry_days
) -> None:
    backend = FalkorDBGraphBackend(Settings(), graph_provider=lambda _pot: graph)
    invalid_at = (datetime.now(timezone.utc) + timedelta(days=expiry_days)).isoformat()

    def batch(properties):
        return MutationBatch(
            entity_upserts=[
                EntityUpsert("document:guide", ("Entity", "Document")),
                EntityUpsert("service:api", ("Entity", "Service")),
            ],
            edge_upserts=[
                EdgeUpsert(
                    "DOCUMENTS",
                    "document:guide",
                    "service:api",
                    {
                        "claim_key": "claim:guide-api",
                        "source_ref": "resource:guide",
                        "fact": "Guide documents API behavior",
                        **properties,
                    },
                )
            ],
        )

    backend.mutation.apply(
        batch(
            {
                "invalid_at": invalid_at,
                "valid_at": (
                    datetime.now(timezone.utc) - timedelta(days=30)
                ).isoformat(),
                "invalidation_reason": "scheduled source retirement",
                "invalidated_by": "refresh:scheduled",
            }
        ),
        expected_pot_id="marker",
        provenance_context=_context("marker-seed"),
    )
    before = backend.claim_query.find_claims(
        ClaimQueryFilter(
            pot_id="marker",
            claim_key_in=("claim:guide-api",),
            include_invalidated=True,
        )
    )[0]
    review = batch(
        {
            "evidence_review_required": True,
            "evidence_review_reason": "source version changed",
        }
    )
    review.edge_upserts[0].metadata_review_record_id = before.record_id
    backend.mutation.apply(
        review,
        expected_pot_id="marker",
        provenance_context=_context("marker-refresh"),
    )

    rows = backend.claim_query.find_claims(
        ClaimQueryFilter(
            pot_id="marker",
            claim_key_in=("claim:guide-api",),
            include_invalidated=True,
        )
    )
    assert len(rows) == 1
    assert rows[0].invalid_at.isoformat() == invalid_at
    assert rows[0].fact == "Guide documents API behavior"
    assert rows[0].properties["invalidation_reason"] == "scheduled source retirement"
    assert rows[0].properties["evidence_review_required"] is True
    assert rows[0].properties.get("revived_at") == before.properties.get("revived_at")

    backend.mutation.apply(
        batch({}),
        expected_pot_id="marker",
        provenance_context=_context("ordinary-reassert"),
    )
    reasserted = backend.claim_query.find_claims(
        ClaimQueryFilter(
            pot_id="marker",
            claim_key_in=("claim:guide-api",),
            include_invalidated=True,
        )
    )
    old = next(row for row in reasserted if row.record_id == before.record_id)
    assert old.invalid_at.isoformat() == invalid_at
    if expiry_days > 0:
        assert len(reasserted) == 1
    else:
        assert len(reasserted) == 2
        current = next(row for row in reasserted if row.record_id != before.record_id)
        assert current.invalid_at is None


def test_single_query_failure_rolls_back_graph_revision_and_receipt(
    graph, monkeypatch
) -> None:
    from potpie_context_engine.adapters.outbound.graph import falkordb_atomic

    original = falkordb_atomic._compile

    def broken(*args, **kwargs):
        query, params, result = original(*args, **kwargs)
        return (
            query.replace("RETURN v.version", "WITH v RETURN keys(1)"),
            params,
            result,
        )

    monkeypatch.setattr(falkordb_atomic, "_compile", broken)
    backend = FalkorDBGraphBackend(Settings(), graph_provider=lambda _pot: graph)
    mixed = MutationBatch(
        entity_upserts=[
            EntityUpsert("service:web", ("Entity", "Service")),
            EntityUpsert("service:db", ("Entity", "Service")),
        ],
        edge_upserts=[EdgeUpsert("DEPENDS_ON", "service:web", "service:db")],
    )
    with pytest.raises(Exception):
        backend.mutation.compare_and_apply(
            mixed,
            expected_pot_id="p",
            expected_version=0,
            provenance_context=_context("failed"),
        )
    assert backend.mutation.current_version("p") == 0
    assert not backend.claim_query.entity_properties(
        pot_id="p", entity_key="service:web"
    )
    assert (
        backend.mutation.lookup_execution(
            mixed, expected_pot_id="p", mutation_id="failed"
        ).state
        == "absent"
    )


def test_receipt_from_the_earlier_engine_does_not_block_later_writes(graph) -> None:
    # Exactly what the engine before execution metadata stored for one entity
    # upsert: no execution block and no affected claim identities.
    payload = (
        '{"downgrades": [], "error": null, "mutation_id": "m-old", '
        '"mutation_summary": {"edge_deletes_applied": 0, "edge_upserts_applied": 0, '
        '"entity_upserts_applied": 1, "invalidations_applied": 0, "stamp_counts": {}}, '
        '"ok": true, "reconciliation_errors": []}'
    )
    graph.query(
        "CREATE (:PotpieRevision {pot_id:'p',version:1}) "
        "CREATE (:PotpieMutationReceipt {pot_id:'p',mutation_id:'m-old',"
        "fingerprint:'be999963facec879dad3d7509c6871f3baf64d7d',payload:$payload,"
        "entities:1,edges:0,deletes:0,invalidations:0})",
        params={"payload": payload},
    )
    backend = FalkorDBGraphBackend(Settings(), graph_provider=lambda _pot: graph)

    result = backend.mutation.compare_and_apply(
        _plan("after upgrade"),
        expected_pot_id="p",
        expected_version=1,
        provenance_context=_context("m-new"),
    )

    assert result.ok and backend.mutation.current_version("p") == 2
    props = backend.claim_query.entity_properties(pot_id="p", entity_key="service:web")
    assert props["description"] == "after upgrade"


def test_replaying_a_reset_recorded_before_execution_metadata_fails_typed(
    graph,
) -> None:
    from potpie_context_engine.core.mutation_execution import (
        MutationPersistenceError,
    )

    backend = FalkorDBGraphBackend(Settings(), graph_provider=lambda _pot: graph)
    backend.mutation.reset_pot("p", mutation_id="reset-1")
    # Rewrite its receipt as the earlier engine stored receipts.
    graph.query(
        "MATCH (r:PotpieMutationReceipt {mutation_id:'reset-1'}) "
        "SET r.payload='{\"mutation_summary\": {}}', "
        "r.affected_claim_record_ids=NULL"
    )

    with pytest.raises(MutationPersistenceError):
        backend.mutation.reset_pot("p", mutation_id="reset-1")


@pytest.mark.parametrize("preserve_labels", [False, True])
def test_entity_properties_cannot_move_the_entity_they_update(
    graph, preserve_labels
) -> None:
    backend = FalkorDBGraphBackend(Settings(), graph_provider=lambda _pot: graph)
    backend.mutation.compare_and_apply(
        _plan("original"),
        expected_pot_id="p",
        expected_version=0,
        provenance_context=_context("create"),
    )
    hostile = {"entity_key": "service:other", "group_id": "q", "description": "new"}
    backend.mutation.compare_and_apply(
        MutationBatch(
            entity_upserts=[
                EntityUpsert(
                    "service:web",
                    () if preserve_labels else ("Entity", "Service"),
                    hostile,
                    preserve_labels=preserve_labels,
                )
            ]
        ),
        expected_pot_id="p",
        expected_version=1,
        provenance_context=_context("update"),
    )

    moved = backend.claim_query.entity_properties(pot_id="p", entity_key="service:web")
    assert (moved["entity_key"], moved["group_id"]) == ("service:web", "p")
    assert moved["description"] == "new"
    assert not backend.claim_query.entity_properties(
        pot_id="p", entity_key="service:other"
    )
    assert not backend.claim_query.entity_properties(
        pot_id="q", entity_key="service:other"
    )


@pytest.mark.parametrize("journaled", [False, True])
def test_claim_writes_that_miss_the_plan_roll_back_without_a_receipt(
    graph, monkeypatch, journaled
) -> None:
    from potpie_context_engine.adapters.outbound.graph import (
        falkordb_claims,
        falkordb_journal,
    )
    from potpie_context_engine.core.mutation_execution import (
        MutationPersistenceError,
    )

    # A claim whose endpoint is gone matches nothing, as a stale or racing
    # read would. Journaled writes publish through their own query.
    if journaled:
        publish = falkordb_journal._publish_query

        def lose_one_claim(*args, **kwargs):
            query, params = publish(*args, **kwargs)
            for rows in params.values():
                for row in rows if isinstance(rows, list) else ():
                    if isinstance(row, dict) and "src" in row:
                        row["src"] = "record:gone"
            return query, params

        monkeypatch.setattr(falkordb_journal, "_publish_query", lose_one_claim)
    else:
        encode = falkordb_claims.encode_native_claims

        def lose_one_claim(graph, pipe, plan, params, *args, **kwargs):
            encode(graph, pipe, plan, params, *args, **kwargs)
            params["claim_creates"].append(
                {**params["claim_creates"][0], "source": "service:gone"}
            )

        monkeypatch.setattr(falkordb_claims, "encode_native_claims", lose_one_claim)
    backend = FalkorDBGraphBackend(Settings(), graph_provider=lambda _pot: graph)
    if journaled:
        backend.journal.activate(pot_id="p", rollback_enabled=True)
    mixed = MutationBatch(
        entity_upserts=[
            EntityUpsert("service:web", ("Entity", "Service")),
            EntityUpsert("service:db", ("Entity", "Service")),
        ],
        edge_upserts=[EdgeUpsert("DEPENDS_ON", "service:web", "service:db")],
    )
    with pytest.raises(MutationPersistenceError, match="planned claims"):
        backend.mutation.compare_and_apply(
            mixed,
            expected_pot_id="p",
            expected_version=0,
            provenance_context=_context("lossy"),
        )

    assert backend.mutation.current_version("p") == 0
    assert not backend.claim_query.find_claims(ClaimQueryFilter(pot_id="p"))
    for upsert in mixed.entity_upserts:
        assert not backend.claim_query.entity_properties(
            pot_id="p", entity_key=upsert.entity_key
        )
    assert (
        backend.mutation.lookup_execution(
            mixed, expected_pot_id="p", mutation_id="lossy"
        ).state
        == "absent"
    )
