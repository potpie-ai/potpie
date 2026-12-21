//! Shared conformance test suite for every `potpie-store-api` implementation.
//!
//! Each backend crate (`potpie-store-memory`, LMDB, SQLite, redb, FalkorDB)
//! calls these functions in its test suite to prove behavioral equivalence
//! with the Phase 0 TLA+ models (`GraphWrite`, `IdempotencyKeyV2`,
//! `JournalRestore`) and query/snapshot/vector contracts.

use std::collections::BTreeMap;

use potpie_core::claims::UtcMicros;
use potpie_core::journal::{ResourceGuard, RestoreMode};
use potpie_core::mutations::{
    EdgeUpsert, EntityUpsert, MutationBatch,
};
use potpie_core::ontology::EntityLabel;
use roaring::RoaringBitmap;

use crate::{
    ClaimQuery, ClaimQueryFilter, EntityKey, Fingerprint, GraphAnalytics, GraphInspection,
    GraphJournal, GraphMutationDoor, GraphSnapshot, MutationExecutionLookup, MutationId, PlanId,
    PlanRecord, PlanStatus, PlanStore, PotId, PreparedMutation, ProvenanceContext, ReserveOutcome,
    Revision, StoreError, VectorIndex, WriteDisposition,
};

fn sample_batch(service_name: &str, team_name: &str, anchor: UtcMicros) -> MutationBatch {
    let svc_key = format!("service:{service_name}");
    let team_key = format!("team:{team_name}");
    let mut edge_props = BTreeMap::new();
    edge_props.insert(
        "claim_key".into(),
        serde_json::json!(format!(
            "claim:pot-conformance:code_topology:{svc_key}:OWNED_BY:{team_key}:src1"
        )),
    );
    edge_props.insert("subgraph".into(), serde_json::json!("code_topology"));
    edge_props.insert("truth".into(), serde_json::json!("authoritative_fact"));
    edge_props.insert("evidence_strength".into(), serde_json::json!("deterministic"));
    edge_props.insert("confidence".into(), serde_json::json!(1.0));
    edge_props.insert(
        "fact".into(),
        serde_json::json!(format!("{svc_key} owned by {team_key}")),
    );
    edge_props.insert("source_identity_stable".into(), serde_json::json!(true));
    edge_props.insert("source_system".into(), serde_json::json!("github"));
    edge_props.insert("source_ref".into(), serde_json::json!("CODEOWNERS"));
    edge_props.insert("valid_at".into(), serde_json::json!(anchor.to_iso8601()));
    edge_props.insert("observed_at".into(), serde_json::json!(anchor.to_iso8601()));

    MutationBatch {
        reset_pot: false,
        entity_upserts: vec![
            EntityUpsert {
                entity_key: svc_key.clone(),
                labels: vec![EntityLabel::Service],
                properties: BTreeMap::from([(
                    "name".to_string(),
                    serde_json::json!(service_name),
                )]),
            },
            EntityUpsert {
                entity_key: team_key.clone(),
                labels: vec![EntityLabel::Team],
                properties: BTreeMap::from([(
                    "name".to_string(),
                    serde_json::json!(team_name),
                )]),
            },
        ],
        edge_upserts: vec![EdgeUpsert {
            edge_type: "OWNED_BY".into(),
            from_entity_key: svc_key,
            to_entity_key: team_key,
            properties: edge_props,
        }],
        invalidations: vec![],
        claim_resolutions: vec![],
    }
}

/// Verify `GraphWrite.tla` + `JournalRestore.tla` write door contract on any backend.
pub fn verify_mutation_door_contract<S: GraphMutationDoor + GraphJournal + ClaimQuery>(store: &S) {
    let pot = PotId::from("pot-conformance");
    let t1 = UtcMicros::from_secs(1_700_000_100);
    let t2 = UtcMicros::from_secs(1_700_000_200);

    assert_eq!(store.current_version(&pot).unwrap(), Revision(0));

    let p1 = PreparedMutation::from_batch(
        Some(MutationId::from("mut-1")),
        sample_batch("api", "core", t1),
    );
    let prov = ProvenanceContext {
        actor_user_id: Some("alice".into()),
        message: Some("initial write".into()),
        committed_at: Some(t1),
        ..Default::default()
    };

    // Wrong expected version fails before applying.
    assert!(matches!(
        store.compare_and_apply(&pot, Revision(99), &p1, Some(&prov)),
        Err(StoreError::VersionConflict {
            expected: Revision(99),
            actual: Revision(0)
        })
    ));

    // Apply at revision 0 succeeds with WriteDisposition::Applied -> revision 1.
    let res1 = store
        .compare_and_apply(&pot, Revision(0), &p1, Some(&prov))
        .unwrap();
    assert_eq!(res1.disposition, WriteDisposition::Applied);
    assert_eq!(res1.revision, Revision(1));
    assert_eq!(store.current_version(&pot).unwrap(), Revision(1));

    // Exact replay with STALE expected_version(0) still returns Replayed (receipt-before-CAS!).
    let replay = store
        .compare_and_apply(&pot, Revision(0), &p1, Some(&prov))
        .unwrap();
    assert_eq!(replay.disposition, WriteDisposition::Replayed);
    assert_eq!(replay.revision, Revision(1));
    assert_eq!(store.current_version(&pot).unwrap(), Revision(1));

    // Different batch reusing same mutation_id fails with MutationExecutionReuse.
    let p_reuse = PreparedMutation::from_batch(
        Some(MutationId::from("mut-1")),
        sample_batch("billing", "payments", t2),
    );
    assert!(matches!(
        store.compare_and_apply(&pot, Revision(1), &p_reuse, Some(&prov)),
        Err(StoreError::MutationExecutionReuse { .. })
    ));

    // lookup_execution reports Found for matching fingerprint and FingerprintMismatch otherwise.
    assert!(matches!(
        store
            .lookup_execution(&pot, &MutationId::from("mut-1"), &p1.batch_fingerprint)
            .unwrap(),
        MutationExecutionLookup::Found(_)
    ));
    assert!(matches!(
        store
            .lookup_execution(&pot, &MutationId::from("mut-1"), &p_reuse.batch_fingerprint)
            .unwrap(),
        MutationExecutionLookup::FingerprintMismatch { .. }
    ));

    // Resource guard blocks reset_pot (JournalRestore.tla ResetBlockedWhileGuardActive).
    store
        .set_resource_guard(
            &pot,
            Some(ResourceGuard {
                operation_id: "op-import-1".into(),
                owner: "worker-1".into(),
                generation: 1,
                status: "incomplete".into(),
            }),
        )
        .unwrap();
    assert!(matches!(
        store.reset_pot(&pot, Some(&MutationId::from("mut-reset"))),
        Err(StoreError::ResourceGuardActive { .. })
    ));

    // Clearing guard allows reset_pot; wipes live claims but preserves prior receipts!
    store.set_resource_guard(&pot, None).unwrap();
    let reset_res = store
        .reset_pot(&pot, Some(&MutationId::from("mut-reset")))
        .unwrap();
    assert_eq!(reset_res.disposition, WriteDisposition::Applied);
    assert_eq!(reset_res.revision, Revision(2));

    let live_claims = store
        .find_claims(&ClaimQueryFilter {
            pot_id: pot.0.clone(),
            ..Default::default()
        })
        .unwrap();
    assert!(live_claims.is_empty());

    // Prior receipt from mut-1 MUST survive reset_pot (`ReceiptsNeverLost`).
    assert!(matches!(
        store
            .lookup_execution(&pot, &MutationId::from("mut-1"), &p1.batch_fingerprint)
            .unwrap(),
        MutationExecutionLookup::Found(_)
    ));
}

/// Verify `IdempotencyKeyV2.tla` reservation, ownership, and failed-owner retirement contract.
pub fn verify_plan_store_idempotency_v2<P: PlanStore>(store: &P) {
    let pot = PotId::from("pot-idem");
    let now = UtcMicros::from_secs(1_700_000_000);
    let fp_a = Fingerprint::from("fp-a");
    let fp_b = Fingerprint::from("fp-b");

    let plan1 = PlanRecord {
        plan_id: PlanId::from("plan-1"),
        pot_id: pot.clone(),
        idempotency_key: Some("k1".into()),
        request_fingerprint: fp_a.clone(),
        batch_fingerprint: Some(Fingerprint::from("bf-1")),
        status: PlanStatus::Proposed,
        reserves_idempotency: true,
        mutation_id: Some(MutationId::from("m1")),
        committed_revision: None,
        created_at: now,
        updated_at: now,
    };

    // First reservation owns k1.
    let out1 = store
        .reserve_idempotency(&plan1, "k1", &fp_a, false)
        .unwrap();
    assert!(matches!(out1, ReserveOutcome::Reserved(ref r) if r.plan_id == plan1.plan_id));

    // Same fingerprint returns ExistingOwner (even if caller passes a new plan_id).
    let plan2 = PlanRecord {
        plan_id: PlanId::from("plan-2"),
        ..plan1.clone()
    };
    let out2 = store
        .reserve_idempotency(&plan2, "k1", &fp_a, false)
        .unwrap();
    assert!(matches!(out2, ReserveOutcome::ExistingOwner(ref r) if r.plan_id == plan1.plan_id));

    // Different fingerprint fails with IdempotencyConflict.
    let plan_bad = PlanRecord {
        plan_id: PlanId::from("plan-bad"),
        request_fingerprint: fp_b.clone(),
        ..plan1.clone()
    };
    assert!(matches!(
        store.reserve_idempotency(&plan_bad, "k1", &fp_b, true),
        Err(StoreError::IdempotencyConflict { .. })
    ));

    // Transition plan1 to Conflict via CAS.
    let mut plan1_conflict = plan1.clone();
    plan1_conflict.status = PlanStatus::Conflict;
    assert!(store.compare_and_set(&plan1, &plan1_conflict).unwrap());
    // Stale CAS fails.
    assert!(!store.compare_and_set(&plan1, &plan1_conflict).unwrap());

    // Without retire_failed_owner, existing failed owner is returned as-is.
    let out_keep = store
        .reserve_idempotency(&plan2, "k1", &fp_a, false)
        .unwrap();
    assert!(matches!(
        out_keep,
        ReserveOutcome::ExistingOwner(ref r) if r.plan_id == plan1.plan_id && r.status == PlanStatus::Conflict
    ));

    // With retire_failed_owner=true (`IdempotencyKeyV2.tla` FailedRequestCanBeRetried),
    // plan1 is atomically demoted (`reserves_idempotency = false`) and plan2 becomes owner.
    let out_retry = store
        .reserve_idempotency(&plan2, "k1", &fp_a, true)
        .unwrap();
    assert!(matches!(out_retry, ReserveOutcome::Reserved(ref r) if r.plan_id == plan2.plan_id));

    let reloaded1 = store.get(&pot, &plan1.plan_id).unwrap().unwrap();
    assert!(!reloaded1.reserves_idempotency);
    let current_owner = store.get_reservation(&pot, "k1").unwrap().unwrap();
    assert_eq!(current_owner.plan_id, plan2.plan_id);
    assert!(current_owner.reserves_idempotency);

    // Once plan2 is Committed, retire_failed_owner=true MUST NOT retire it.
    let mut plan2_committed = plan2.clone();
    plan2_committed.status = PlanStatus::Committed;
    plan2_committed.committed_revision = Some(Revision(1));
    assert!(store.compare_and_set(&plan2, &plan2_committed).unwrap());

    let plan3 = PlanRecord {
        plan_id: PlanId::from("plan-3"),
        ..plan2.clone()
    };
    let out_committed = store
        .reserve_idempotency(&plan3, "k1", &fp_a, true)
        .unwrap();
    assert!(matches!(
        out_committed,
        ReserveOutcome::ExistingOwner(ref r) if r.plan_id == plan2.plan_id && r.status == PlanStatus::Committed
    ));
}

/// Verify Snapshot v2 export/import, inspection BFS/path, and analytics.
pub fn verify_snapshot_and_query_contract<
    S: GraphMutationDoor + ClaimQuery + GraphInspection + GraphAnalytics + GraphSnapshot,
>(
    store: &S,
) {
    let pot_a = PotId::from("pot-snap-a");
    let pot_b = PotId::from("pot-snap-b");
    let t1 = UtcMicros::from_secs(1_700_000_000);

    // Create a 2-hop chain: service:web -> service:api -> team:core
    let mut batch = sample_batch("api", "core", t1);
    batch.entity_upserts.push(EntityUpsert {
        entity_key: "service:web".into(),
        labels: vec![EntityLabel::Service],
        properties: BTreeMap::new(),
    });
    let mut dep_props = BTreeMap::new();
    dep_props.insert(
        "claim_key".into(),
        serde_json::json!("claim:pot-snap-a:infra_topology:service:web:DEPENDS_ON:service:api:s1"),
    );
    dep_props.insert("subgraph".into(), serde_json::json!("infra_topology"));
    dep_props.insert("truth".into(), serde_json::json!("authoritative_fact"));
    dep_props.insert("evidence_strength".into(), serde_json::json!("deterministic"));
    dep_props.insert("valid_at".into(), serde_json::json!(t1.to_iso8601()));
    batch.edge_upserts.push(EdgeUpsert {
        edge_type: "DEPENDS_ON".into(),
        from_entity_key: "service:web".into(),
        to_entity_key: "service:api".into(),
        properties: dep_props,
    });

    let prepared = PreparedMutation::from_batch(Some(MutationId::from("m-snap")), batch);
    store
        .compare_and_apply(&pot_a, Revision(0), &prepared, None)
        .unwrap();

    // Counts & freshness
    let counts = store.counts(&pot_a).unwrap();
    assert_eq!(counts.entity_count, 3);
    assert_eq!(counts.active_claim_count, 2);
    let fresh = store.freshness(&pot_a).unwrap();
    assert_eq!(fresh.revision, Revision(1));

    // Neighborhood depth 1 vs depth 2
    let hop1 = store
        .neighborhood(&pot_a, &EntityKey::from("service:web"), 1, None)
        .unwrap();
    assert_eq!(hop1.entities.len(), 2);
    let hop2 = store
        .neighborhood(&pot_a, &EntityKey::from("service:web"), 2, None)
        .unwrap();
    assert_eq!(hop2.entities.len(), 3);

    // Shortest path service:web -> team:core
    let found = store
        .path(
            &pot_a,
            &EntityKey::from("service:web"),
            &EntityKey::from("team:core"),
            4,
        )
        .unwrap();
    assert!(found.is_some());
    assert_eq!(found.unwrap().claims.len(), 2);

    // Export Snapshot v2 from pot_a and import into pot_b
    let exported = store.export_snapshot(&pot_a).unwrap();
    assert_eq!(exported.format_version, "2");
    assert_eq!(exported.entities.len(), 3);
    assert_eq!(exported.claims.len(), 2);

    let imported = store
        .import_snapshot(&pot_b, &exported, Revision(0))
        .unwrap();
    assert_eq!(imported.disposition, WriteDisposition::Applied);
    assert_eq!(store.counts(&pot_b).unwrap().entity_count, 3);
    assert_eq!(store.counts(&pot_b).unwrap().active_claim_count, 2);
}

/// Verify `JournalRestore.tla`: commit history, preview, stale-HEAD refusal, and revert.
pub fn verify_journal_restore_contract<S: GraphMutationDoor + GraphJournal + GraphAnalytics>(
    store: &S,
) {
    let pot = PotId::from("pot-journal");
    let t1 = UtcMicros::from_secs(1_700_000_100);
    let t2 = UtcMicros::from_secs(1_700_000_200);

    store.set_rollback_enabled(&pot, true).unwrap();

    let p1 = PreparedMutation::from_batch(
        Some(MutationId::from("jm-1")),
        sample_batch("api", "core", t1),
    );
    let r1 = store
        .compare_and_apply(&pot, Revision(0), &p1, None)
        .unwrap();
    let c1 = r1.result.commit_id.expect("journal must record commit_id");

    let p2 = PreparedMutation::from_batch(
        Some(MutationId::from("jm-2")),
        sample_batch("billing", "payments", t2),
    );
    let r2 = store
        .compare_and_apply(&pot, Revision(1), &p2, None)
        .unwrap();
    let c2 = r2.result.commit_id.expect("journal must record commit_id");

    let commits = store.list_commits(&pot, 10).unwrap();
    assert_eq!(commits.len(), 2);
    assert_eq!(commits[0].commit_id, c2);
    assert_eq!(commits[1].commit_id, c1);
    assert_eq!(store.counts(&pot).unwrap().entity_count, 4);

    // Create preview to revert c2, then also test stale-HEAD refusal after concurrent write.
    let preview_c2 = store
        .create_restore_preview(&pot, &c2, RestoreMode::Revert)
        .unwrap();
    assert!(preview_c2.plan.verify_inverse_hash());

    // Apply preview -> reverts billing & payments back to state after c1
    let applied = store
        .apply_restore_preview(&pot, &preview_c2.preview_id)
        .unwrap();
    assert_eq!(applied.disposition, WriteDisposition::Applied);
    assert_eq!(store.counts(&pot).unwrap().entity_count, 2);
    assert_eq!(store.counts(&pot).unwrap().active_claim_count, 1);

    // Re-applying the now-stale preview must fail (`RestoreMatchesHeadAndHash`)
    assert!(matches!(
        store.apply_restore_preview(&pot, &preview_c2.preview_id),
        Err(StoreError::PreviewStale { .. })
    ));

    // Create a rollback preview to c1, then advance HEAD with a concurrent write -> preview must fail stale.
    let preview_rb = store
        .create_restore_preview(&pot, &c1, RestoreMode::Rollback)
        .unwrap();
    let p3 = PreparedMutation::from_batch(
        Some(MutationId::from("jm-3")),
        sample_batch("search", "infra", UtcMicros::from_secs(1_700_000_300)),
    );
    let rev_now = store.current_version(&pot).unwrap();
    store
        .compare_and_apply(&pot, rev_now, &p3, None)
        .unwrap();
    assert!(matches!(
        store.apply_restore_preview(&pot, &preview_rb.preview_id),
        Err(StoreError::PreviewStale { .. })
    ));
}

/// Verify pre-filtered `RoaringBitmap` vector search contract.
pub fn verify_vector_index_contract<V: VectorIndex>(index: &V) {
    let pot = PotId::from("pot-vec");
    index.upsert(&pot, 1, &[1.0, 0.0, 0.0]).unwrap();
    index.upsert(&pot, 2, &[0.8, 0.6, 0.0]).unwrap();
    index.upsert(&pot, 3, &[0.0, 1.0, 0.0]).unwrap();

    let mut mask = RoaringBitmap::new();
    mask.insert(2);
    mask.insert(3);

    // Even though id=1 is an exact match for [1, 0, 0], the bitmap excludes it.
    let hits = index.search_filtered(&pot, &[1.0, 0.0, 0.0], &mask, 5).unwrap();
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0].0, 2);
    assert!((hits[0].1 - 0.8).abs() < 1e-5);
    assert_eq!(hits[1].0, 3);
    assert!(hits[1].1.abs() < 1e-5);

    // Empty mask returns empty without error.
    let empty = RoaringBitmap::new();
    assert!(index
        .search_filtered(&pot, &[1.0, 0.0, 0.0], &empty, 5)
        .unwrap()
        .is_empty());

    // Removal takes effect immediately.
    index.remove(&pot, 2).unwrap();
    let after_rm = index.search_filtered(&pot, &[1.0, 0.0, 0.0], &mask, 5).unwrap();
    assert_eq!(after_rm.len(), 1);
    assert_eq!(after_rm[0].0, 3);
}
