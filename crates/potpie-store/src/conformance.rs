//! Shared conformance test suite for every implementation of the store traits.
//!
//! Each backend crate (the memory store, LMDB, SQLite, FalkorDB, Postgres)
//! calls these functions in its test suite to prove behavioral equivalence
//! with the Phase 0 TLA+ models (`GraphWrite`, `IdempotencyKeyV2`,
//! `JournalRestore`) and query/snapshot/vector contracts.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use potpie_core::claims::UtcMicros;
use potpie_core::document::{ResourceId, Source};
use potpie_core::identity::claim_record_id;
use potpie_core::inspection::{Overview, Walk};
use potpie_core::journal::{ResourceGuard, RestoreMode};
use potpie_core::mutations::{
    EdgeUpsert, EntityUpsert, InvalidationOp, MutationBatch, MutationRisk,
};
use potpie_core::ontology::EntityLabel;
use potpie_core::search::QueryWords;
use potpie_core::snapshot::SnapshotV2;

use potpie_core::visibility::{Allowed, Origin};

use crate::delta::{settle_batch, StoredClaims};
use crate::restore::{CommitFilter, RestoreRequest};
use crate::{
    ClaimIndex, ClaimIndexStatus, ClaimQuery, ClaimQueryFilter, ClaimSummary, Documents, Embedder,
    EntityKey, Fingerprint, GraphAnalytics, GraphInspection, GraphJournal, GraphMutationDoor,
    GraphSlice, GraphSnapshot, Lookup, MutationExecutionLookup, MutationId, Near, PlanId,
    PlanRecord, PlanStatus, PlanStore, PotId, PreparedMutation, ProvenanceContext, Reader,
    ResourceIndex, ResourceStore, Revision, StoreError, WriteDisposition,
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
    edge_props.insert(
        "evidence_strength".into(),
        serde_json::json!("deterministic"),
    );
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
        entity_upserts: vec![
            EntityUpsert {
                entity_key: svc_key.clone(),
                labels: vec![EntityLabel::Service],
                properties: BTreeMap::from([("name".to_string(), serde_json::json!(service_name))]),
            },
            EntityUpsert {
                entity_key: team_key.clone(),
                labels: vec![EntityLabel::Team],
                properties: BTreeMap::from([("name".to_string(), serde_json::json!(team_name))]),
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
        reviews: vec![],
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
        store.reset_pot(&pot, Some(&MutationId::from("mut-reset")), None),
        Err(StoreError::ResourceGuardActive { .. })
    ));

    // Clearing guard allows reset_pot; wipes live claims but preserves prior receipts!
    store.set_resource_guard(&pot, None).unwrap();
    let reset_res = store
        .reset_pot(&pot, Some(&MutationId::from("mut-reset")), None)
        .unwrap();
    assert_eq!(reset_res.disposition, WriteDisposition::Applied);
    assert_eq!(reset_res.revision, Revision(2));

    let live_claims = store
        .find_claims(&Reader::whole(&pot), &ClaimQueryFilter::default())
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

/// Verify that a write stores its claims as they were settled (`CLM-6` to
/// `CLM-8`), and that settling a batch stores nothing.
pub fn verify_settled_write_contract<S: GraphMutationDoor + ClaimQuery>(store: &S) {
    let pot = PotId::from("pot-settled");
    let at = |secs| UtcMicros::from_secs(1_700_000_000 + secs);
    let settle = |id: &str, mut batch: MutationBatch, now: i64| {
        let revision = store.current_version(&pot).unwrap();
        let mutation_id = MutationId::from(id);
        let mut claims = StoredClaims {
            graph: store,
            reader: Reader::whole(&pot),
        };
        settle_batch(&mut claims, &pot, &mutation_id, &mut batch, at(now))?;
        assert_eq!(store.current_version(&pot).unwrap(), revision);
        Ok::<_, StoreError>((
            revision,
            PreparedMutation::from_batch(Some(mutation_id), batch),
        ))
    };
    let write = |id: &str, batch: MutationBatch, now: i64| {
        let (revision, prepared) = settle(id, batch, now)?;
        store.compare_and_apply(&pot, revision, &prepared, None)
    };
    let owners = || {
        let mut owners: Vec<_> = store
            .find_claims(
                &Reader::whole(&pot),
                &ClaimQueryFilter {
                    subject_keys: vec!["service:api".into()],
                    include_invalidated: true,
                    ..Default::default()
                },
            )
            .unwrap()
            .into_iter()
            .map(|claim| {
                (
                    claim.object_key,
                    claim.interval.valid_at,
                    claim.interval.end(),
                )
            })
            .collect();
        owners.sort();
        owners
    };

    // The same claim, said again, keeps its record.
    write("s-1", sample_batch("api", "core", at(0)), 0).unwrap();
    let first = claim_record_id(pot.as_str(), "s-1", 0);
    write("s-2", sample_batch("api", "core", at(10)), 10).unwrap();
    assert_eq!(owners(), [("team:core".to_owned(), Some(at(0)), None)]);
    let missing = "no-such-record".to_owned();
    let stored = store
        .claims_by_id(&Reader::whole(&pot), &[missing, first.clone()])
        .unwrap();
    assert_eq!(stored.len(), 1);
    assert_eq!(stored[0].mutation_id.as_deref(), Some("s-2"));

    // A new owner ends the old one, whose record stays readable.
    write("s-3", sample_batch("api", "infra", at(20)), 20).unwrap();
    let handed_over = [
        ("team:core".to_owned(), Some(at(0)), Some(at(20))),
        ("team:infra".to_owned(), Some(at(20)), None),
    ];
    assert_eq!(owners(), handed_over);
    assert_eq!(
        store
            .claims_by_id(&Reader::whole(&pot), &[first])
            .unwrap()
            .len(),
        1
    );

    // A third owner from the same moment has no place in that history.
    let refused = write("s-4", sample_batch("api", "data", at(20)), 20);
    assert!(matches!(refused, Err(StoreError::Lifecycle(_))));
    assert_eq!(owners(), handed_over);

    // A retraction names the exact records that it closes.
    let retraction = MutationBatch {
        invalidations: vec![potpie_core::mutations::InvalidationOp {
            target_entity_key: Some("service:api".into()),
            valid_to: at(30),
            ..Default::default()
        }],
        ..MutationBatch::default()
    };
    // It leaves alone what it does not mean.
    let mut elsewhere = retraction.clone();
    elsewhere.invalidations[0].environment = Some("staging".into());
    let (_, elsewhere) = settle("s-5", elsewhere, 30).unwrap();
    let missed = &elsewhere.batch.invalidations[0].target_claim_record_ids;
    assert!(missed.is_empty());
    let (revision, prepared) = settle("s-5", retraction, 30).unwrap();
    let closed = &prepared.batch.invalidations[0].target_claim_record_ids;
    assert_eq!(closed, &[claim_record_id(pot.as_str(), "s-3", 0)]);

    // What was settled at one revision is never written at another.
    write("s-6", sample_batch("web", "core", at(30)), 30).unwrap();
    assert!(matches!(
        store.compare_and_apply(&pot, revision, &prepared, None),
        Err(StoreError::VersionConflict { .. })
    ));

    // CLM-9: an end counts once it has come.
    let mut lasting = sample_batch("lease", "core", at(100));
    let properties = &mut lasting.edge_upserts[0].properties;
    properties.insert(
        "valid_until".into(),
        serde_json::json!(at(200).to_iso8601()),
    );
    write("s-7", lasting, 100).unwrap();
    let held = |active_at: Option<i64>| {
        let filter = ClaimQueryFilter {
            subject_keys: vec!["service:lease".into()],
            active_at: active_at.map(at),
            ..Default::default()
        };
        let claims = store.find_claims(&Reader::whole(&pot), &filter).unwrap();
        claims.len()
    };
    assert_eq!([99, 100, 199, 200].map(|now| held(Some(now))), [0, 1, 1, 0]);
    assert_eq!(held(None), 1);

    let retract = |id: &str, end: i64, now: i64| {
        let batch = MutationBatch {
            invalidations: vec![InvalidationOp {
                target_entity_key: Some("service:lease".into()),
                valid_to: at(end),
                ..Default::default()
            }],
            ..MutationBatch::default()
        };
        write(id, batch, now).unwrap().result.claims_closed
    };
    // A retraction moves an end that is still ahead forward, and only forward.
    assert_eq!(retract("s-8", 250, 110), 0);
    assert_eq!(retract("s-9", 180, 110), 1);
    assert_eq!([179, 180].map(|now| held(Some(now))), [1, 0]);
    assert_eq!(held(None), 0);
    assert_eq!(retract("s-10", 150, 120), 1);
    assert_eq!([149, 150].map(|now| held(Some(now))), [1, 0]);
    // An end that has come stays where it is.
    assert_eq!(retract("s-11", 130, 160), 0);
    assert_eq!(held(Some(149)), 1);
}

/// Verify that a stored plan keeps its change, and `IdempotencyKeyV2.tla` for
/// the plan that owns a key.
pub fn verify_plan_store_contract<P: PlanStore>(store: &P) {
    let pot = PotId::from("pot-idem");
    let change = sample_batch("api", "core", UtcMicros::from_secs(1_700_000_000));
    let plan = |id: &str, request: &str| PlanRecord {
        plan_id: PlanId::from(id),
        pot_id: pot.clone(),
        mutation_id: MutationId::from(id),
        idempotency_key: Some("k1".into()),
        reserves_idempotency: true,
        request_fingerprint: Fingerprint::from(request),
        batch_fingerprint: Fingerprint::from("bf-1"),
        status: PlanStatus::Validated,
        risk: MutationRisk::Low,
        approval: None,
        expected_revision: Revision(0),
        committed_revision: None,
        provenance: ProvenanceContext::default(),
        created_at: UtcMicros(1),
        expires_at: UtcMicros(9),
        updated_at: UtcMicros(1),
    };
    let moved = |from: &PlanRecord, status: PlanStatus| {
        let to = PlanRecord {
            status,
            ..from.clone()
        };
        assert!(store.compare_and_set(from, &to).unwrap());
        // The plan is no longer what the caller read.
        assert!(!store.compare_and_set(from, &to).unwrap());
        to
    };
    let first = plan("plan-1", "a");
    assert_eq!(store.add(&first, &change).unwrap(), None);
    assert_eq!(
        store.get(&pot, &first.plan_id).unwrap(),
        Some(first.clone())
    );

    // The same request finds the first plan. Another request may not use its key.
    let second = plan("plan-2", "a");
    let other = MutationBatch::default();
    assert_eq!(store.add(&second, &other).unwrap(), Some(first.clone()));
    assert!(matches!(
        store.add(&plan("plan-bad", "b"), &other),
        Err(StoreError::IdempotencyConflict { .. })
    ));
    assert_eq!(store.list(&pot).unwrap(), std::slice::from_ref(&first));
    assert_eq!(store.change(&pot, &second.plan_id).unwrap(), None);

    // A plan that failed gives its key to the next one.
    let failed = moved(&first, PlanStatus::Conflict);
    assert_eq!(store.add(&second, &other).unwrap(), None);
    let retired = PlanRecord {
        reserves_idempotency: false,
        ..failed
    };
    assert_eq!(store.get(&pot, &first.plan_id).unwrap(), Some(retired));
    // Its change is still the one that was planned.
    assert_eq!(store.change(&pot, &first.plan_id).unwrap(), Some(change));

    let owner = store.owner_of(&pot, "k1").unwrap();
    assert_eq!(owner.as_ref(), Some(&second));
    assert_eq!(store.owner_of(&pot, "k2").unwrap(), None);

    // A plan that landed keeps its key until its commit is undone.
    let landed = moved(&second, PlanStatus::Committed);
    let third = plan("plan-3", "a");
    assert_eq!(store.add(&third, &other).unwrap(), Some(landed.clone()));
    moved(&landed, PlanStatus::Undone);
    assert_eq!(store.add(&third, &other).unwrap(), None);
    assert_eq!(store.owner_of(&pot, "k1").unwrap(), Some(third));

    // Without a key, nothing is shared.
    for id in ["free-1", "free-2"] {
        let free = PlanRecord {
            idempotency_key: None,
            reserves_idempotency: false,
            ..plan(id, "a")
        };
        assert_eq!(store.add(&free, &other).unwrap(), None);
    }
    assert_eq!(store.list(&pot).unwrap().len(), 5);
}

/// Verify `CLM-9` for the counts: a claim is active until its end has come.
fn verify_counts_of_a_claim_with_an_end<S: GraphMutationDoor + GraphAnalytics>(store: &S) {
    let pot = PotId::from("pot-counts");
    let start = UtcMicros::from_secs(1_700_000_000);
    let end = UtcMicros::from_secs(4_102_444_800);
    let mut batch = sample_batch("api", "core", start);
    let until = serde_json::json!(end.to_iso8601());
    batch.edge_upserts[0]
        .properties
        .insert("valid_until".into(), until);
    let prepared = PreparedMutation::from_batch(Some(MutationId::from("m-counts")), batch);
    store
        .compare_and_apply(&pot, Revision(0), &prepared, None)
        .unwrap();
    let active = |at| {
        let counts = store.counts(&Reader::whole(&pot), at).unwrap();
        counts.active_claim_count
    };
    assert_eq!(active(UtcMicros(end.0 - 1)), 1);
    assert_eq!(active(end), 0);
}

/// A moment after every time that these checks write.
fn later() -> UtcMicros {
    UtcMicros::from_secs(2_000_000_000)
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
    dep_props.insert(
        "evidence_strength".into(),
        serde_json::json!("deterministic"),
    );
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
    let counts = store.counts(&Reader::whole(&pot_a), later()).unwrap();
    assert_eq!(counts.entity_count, 3);
    assert_eq!(counts.active_claim_count, 2);
    verify_counts_of_a_claim_with_an_end(store);
    let summary = store.claim_summary(&Reader::whole(&pot_a)).unwrap();
    let start = Some(t1);
    assert_eq!(
        summary,
        ClaimSummary {
            claims: 2,
            entities: 3,
            predicates: 2,
            invalidated: 0,
            stamped: 2,
            oldest: start,
            newest: start,
        }
    );

    // Neighborhood depth 1 vs depth 2
    let hop1 = store
        .neighborhood(
            &Reader::whole(&pot_a),
            &Walk::new("service:web", 1, "both", &[], 50, t1),
        )
        .unwrap();
    assert_eq!(hop1.entities.len(), 2);
    let hop2 = store
        .neighborhood(
            &Reader::whole(&pot_a),
            &Walk::new("service:web", 2, "both", &[], 50, t1),
        )
        .unwrap();
    assert_eq!(hop2.entities.len(), 3);

    // A key that no store can hold finds nothing, and is no failure.
    for key in [String::new(), "x".repeat(4096)] {
        let filter = ClaimQueryFilter {
            subject_keys: vec![key.clone()],
            ..Default::default()
        };
        assert!(store
            .find_claims(&Reader::whole(&pot_a), &filter)
            .unwrap()
            .is_empty());
        let walk = Walk::new(&key, 1, "both", &[], 50, t1);
        assert_eq!(
            store.neighborhood(&Reader::whole(&pot_a), &walk).unwrap(),
            GraphSlice::default()
        );
        let keys = [EntityKey(key)];
        assert!(store
            .entity_labels(&Reader::whole(&pot_a), &keys)
            .unwrap()
            .is_empty());
        let properties = store
            .entity_properties_many(&Reader::whole(&pot_a), &keys)
            .unwrap();
        assert!(properties.is_empty());
    }

    // Export Snapshot v2 from pot_a and import into pot_b
    let exported = store.export_snapshot(&pot_a).unwrap();
    assert_eq!(exported.format_version, "2");
    assert_eq!(exported.entities.len(), 3);
    assert_eq!(exported.claims.len(), 2);
    let mut file = Vec::new();
    assert_eq!(store.write_snapshot(&pot_a, &mut file).unwrap(), (3, 2));
    assert_eq!(file, serde_json::to_vec(&exported).unwrap());

    let imported = store
        .import_snapshot(&pot_b, &exported, Revision(0), None, None)
        .unwrap();
    assert_eq!(imported.disposition, WriteDisposition::Applied);
    assert_eq!(
        store
            .counts(&Reader::whole(&pot_b), later())
            .unwrap()
            .entity_count,
        3
    );
    assert_eq!(
        store
            .counts(&Reader::whole(&pot_b), later())
            .unwrap()
            .active_claim_count,
        2
    );

    // A repeated import finds its receipt, also after the pot has moved on.
    let pot_c = PotId::from("pot-snap-c");
    let id = MutationId::from("import-1");
    let import = |content: &str| {
        let content = Fingerprint::from(content);
        let provenance = ProvenanceContext {
            committed_at: Some(t1),
            ..Default::default()
        };
        store.import_snapshot(
            &pot_c,
            &exported,
            Revision(0),
            Some((&id, &content)),
            Some(&provenance),
        )
    };
    let first = import("a").unwrap();
    let again = import("a").unwrap();
    assert_eq!(again.disposition, WriteDisposition::Replayed);
    assert_eq!(
        (again.revision, &again.result),
        (first.revision, &first.result)
    );
    assert!(matches!(
        import("b"),
        Err(StoreError::MutationExecutionReuse { .. })
    ));

    verify_snapshot_merge(store);
}

/// Verify `SNP-2` and `SNP-3`: a snapshot merges into a pot that has records.
fn verify_snapshot_merge<S: GraphMutationDoor + ClaimQuery + GraphSnapshot>(store: &S) {
    let t1 = UtcMicros::from_secs(1_700_000_000);
    let write = |pot: &PotId, mutation: &str, batch: MutationBatch| {
        let prepared = PreparedMutation::from_batch(Some(MutationId::from(mutation)), batch);
        let revision = store.current_version(pot).unwrap();
        store
            .compare_and_apply(pot, revision, &prepared, None)
            .unwrap();
    };
    let settled = |pot: &PotId, mutation: &str, mut batch: MutationBatch| {
        let mut view = StoredClaims {
            graph: store,
            reader: Reader::whole(pot),
        };
        settle_batch(&mut view, pot, &MutationId::from(mutation), &mut batch, t1).unwrap();
        write(pot, mutation, batch);
    };
    let import = |pot: &PotId, snapshot: &SnapshotV2| {
        let revision = store.current_version(pot).unwrap();
        store.import_snapshot(pot, snapshot, revision, None, None)
    };
    let id_of = |snapshot: &SnapshotV2, key: &str| {
        let mut entities = snapshot.entities.iter();
        let entity = entities.find(|one| one.key == key).unwrap();
        entity.properties["record_id"].clone()
    };
    let (mine, theirs) = (PotId::from("pot-merge-a"), PotId::from("pot-merge-b"));
    settled(&mine, "m-a", sample_batch("api", "core", t1));
    settled(&theirs, "m-b", sample_batch("search", "core", t1));

    // `team:core` is in both. It is one entity, and it keeps its ID.
    let mut snapshot = store.export_snapshot(&mine).unwrap();
    let before = store.export_snapshot(&theirs).unwrap();
    // Pots and snapshots of earlier versions number their entities from 1.
    for (entity, other) in snapshot
        .entities
        .iter_mut()
        .zip(before.entities.iter().rev())
    {
        let id = other.properties["record_id"].clone();
        entity.properties.insert("record_id".into(), id);
    }
    import(&theirs, &snapshot).unwrap();
    let merged = store.export_snapshot(&theirs).unwrap();
    assert_eq!((merged.entities.len(), merged.claims.len()), (3, 2));
    for key in ["service:search", "team:core"] {
        assert_eq!(id_of(&merged, key), id_of(&before, key), "{key}");
    }

    // The merged pot writes on, and its snapshot has each ID once.
    settled(&theirs, "m-c", sample_batch("web", "infra", t1));
    let merged = store.export_snapshot(&theirs).unwrap();
    let ids = merged.entities.iter();
    let ids: BTreeSet<_> = ids
        .map(|one| one.properties["record_id"].to_string())
        .collect();
    assert_eq!(ids.len(), 5, "{ids:?}");
    let fresh = PotId::from("pot-merge-c");
    import(&fresh, &merged).unwrap();
    import(&fresh, &merged).unwrap();

    // An entity that says something else in the target is still a conflict.
    snapshot.entities[0]
        .properties
        .insert("name".into(), serde_json::json!("other"));
    assert!(matches!(
        import(&theirs, &snapshot),
        Err(StoreError::Snapshot(_))
    ));

    // Claims of a legacy snapshot without IDs never replace a claim of the pot.
    let legacy = |service: &str| {
        let source = PotId::from(format!("pot-legacy-{service}").as_str());
        write(&source, "m", sample_batch(service, "core", t1));
        let mut snapshot = store.export_snapshot(&source).unwrap();
        for claim in &mut snapshot.claims {
            claim.record_id = None;
        }
        snapshot
    };
    let (source, target) = (PotId::from("pot-legacy-a"), PotId::from("pot-legacy-b"));
    import(&source, &legacy("api")).unwrap();
    import(&target, &store.export_snapshot(&source).unwrap()).unwrap();
    import(&target, &legacy("search")).unwrap();
    let all = store
        .find_claims(&Reader::whole(&target), &ClaimQueryFilter::default())
        .unwrap();
    assert_eq!(all.len(), 2);
}

/// Verify `INS-1`, `INS-3`, `INS-4` and `INS-5`: what a drawing of the graph
/// shows, and what a cut keeps.
pub fn verify_inspection_contract<S: GraphMutationDoor + GraphInspection>(store: &S) {
    let pot = PotId::from("pot-inspection");
    let (start, now) = (UtcMicros::from_secs(1_000), UtcMicros::from_secs(2_000));
    let mut batch = MutationBatch::default();
    let service = |name: &str| format!("service:{name}");
    for name in ["a", "b", "c", "d", "e", "f", "past", "planned", "alone"] {
        batch.entity_upserts.push(EntityUpsert {
            entity_key: service(name),
            labels: vec![EntityLabel::Service],
            properties: BTreeMap::new(),
        });
    }
    for (key, label) in [
        ("docsection:guide", EntityLabel::DocumentSection),
        ("team:core", EntityLabel::Team),
    ] {
        batch.entity_upserts.push(EntityUpsert {
            entity_key: key.to_owned(),
            labels: vec![label],
            properties: BTreeMap::new(),
        });
    }
    let mut claim = |predicate: &str, from: String, to: String, valid_at, valid_until| {
        let time = |at: Option<UtcMicros>| serde_json::json!(at.map(UtcMicros::to_iso8601));
        batch.edge_upserts.push(EdgeUpsert {
            edge_type: predicate.to_owned(),
            properties: BTreeMap::from([
                (
                    "claim_key".to_owned(),
                    serde_json::json!(format!("{from}|{to}")),
                ),
                ("valid_at".to_owned(), time(Some(valid_at))),
                ("valid_until".to_owned(), time(valid_until)),
            ]),
            from_entity_key: from,
            to_entity_key: to,
        });
    };
    // Written out of order, so that a store cannot answer in the order it saved.
    for (from, to) in [("e", "f"), ("d", "e"), ("c", "d"), ("b", "c"), ("a", "b")] {
        claim("DEPENDS_ON", service(from), service(to), start, None);
    }
    claim("OWNED_BY", service("a"), "team:core".into(), start, None);
    let guide = || "docsection:guide".to_owned();
    claim("DOCUMENTS", guide(), service("f"), start, None);
    claim(
        "DEPENDS_ON",
        service("b"),
        service("past"),
        start,
        Some(now),
    );
    let later = UtcMicros::from_secs(3_000);
    claim("DEPENDS_ON", service("b"), service("planned"), later, None);
    let prepared = PreparedMutation::from_batch(None, batch);
    store
        .compare_and_apply(&pot, Revision(0), &prepared, None)
        .unwrap();

    let shown = |slice: crate::GraphSlice| {
        let short = |key: &str| key.rsplit(':').next().unwrap().to_owned();
        let nodes: Vec<_> = slice.entities.iter().map(|one| short(&one.key.0)).collect();
        let edges = slice.claims.iter();
        let edges: Vec<_> = edges
            .map(|one| format!("{}>{}", short(&one.subject_key), short(&one.object_key)))
            .collect();
        (nodes.join(" "), edges.join(" "), slice.truncated)
    };
    let walk = |root: &str, depth, direction: &str, predicates: &[&str], limit| {
        let predicates: Vec<_> = predicates.iter().map(|&one| one.to_owned()).collect();
        let walk = Walk::new(&service(root), depth, direction, &predicates, limit, now);
        let (nodes, edges, truncated) =
            shown(store.neighborhood(&Reader::whole(&pot), &walk).unwrap());
        format!("{nodes} | {edges} | {truncated}")
    };
    // `past` ended at this very moment, and `planned` has not begun.
    assert_eq!(walk("b", 1, "both", &[], 50), "a b c | a>b b>c | false");
    assert_eq!(walk("b", 1, "out", &[], 50), "b c | b>c | false");
    assert_eq!(walk("b", 1, "in", &[], 50), "a b | a>b | false");
    assert_eq!(walk("b", 1, "sideways", &[], 50), "b |  | false");
    assert_eq!(
        walk("a", 2, "both", &["owned_by"], 50),
        "a core | a>core | false"
    );
    assert_eq!(walk("b", 1, "both", &["OwNeD_By"], 0), "b |  | false");
    assert_eq!(walk("a", 1, "out", &["OwNeD_By"], 0), "a |  | true");
    assert_eq!(
        walk("b", 2, "in", &["missing", "dEpEnDs_On"], 1),
        "a b | a>b | false"
    );
    assert_eq!(walk("b", 1, "both", &[], 2), "a b c | a>b b>c | false");
    assert_eq!(walk("b", 1, "both", &[], 1), "a b | a>b | true");
    assert_eq!(walk("b", 1, "both", &[], 0), "b |  | true");
    assert_eq!(walk("b", 1, "both", &[], -1), "b |  | true");
    // Each hop has its own order: `a>core` comes a hop after `b>c`.
    assert_eq!(
        walk("b", 2, "both", &[], 50),
        "a b c d core | a>b b>c a>core c>d | false"
    );
    // Four hops from `a` leave out `e>f`. From `b` they leave out nothing.
    let four = "a b c d e | a>b b>c c>d d>e";
    let calls = ["DEPENDS_ON"];
    assert_eq!(walk("a", 4, "out", &calls, 50), format!("{four} | false"));
    assert_eq!(walk("a", 5, "out", &calls, 50), format!("{four} | true"));
    let rest = "b c d e f | b>c c>d d>e e>f | false";
    assert_eq!(walk("b", 5, "out", &calls, 50), rest);
    assert_eq!(walk("nobody", 1, "both", &[], 50), " |  | false");

    let whole = |ended, limit| {
        let view = Overview::new(ended, limit, now);
        let (nodes, edges, truncated) = shown(store.overview(&Reader::whole(&pot), &view).unwrap());
        assert_eq!(nodes, "a alone b c d e f past planned core guide");
        format!("{edges} | {truncated}")
    };
    let current = "a>b a>core b>c c>d d>e e>f guide>f | false";
    assert_eq!(whole(false, None), current);
    assert_eq!(whole(false, Some(-1)), current);
    assert_eq!(whole(false, Some(7)), current);
    assert_eq!(whole(false, Some(6)), "a>b a>core b>c c>d d>e e>f | true");
    assert_eq!(whole(false, Some(2)), "a>b a>core | true");
    assert_eq!(
        whole(true, None),
        "a>b a>core b>c b>past b>planned c>d d>e e>f guide>f | false"
    );
}

/// Verify `JRN-4` to `JRN-8` and `JournalRestore.tla`.
pub fn verify_journal_restore_contract<
    S: GraphMutationDoor + GraphJournal + GraphAnalytics + ClaimQuery + GraphSnapshot,
>(
    store: &S,
) {
    let pot = PotId::from("pot-journal");
    let now = UtcMicros::from_secs(1_700_000_000);
    let write = |id: &str, batch: MutationBatch| -> String {
        let revision = store.current_version(&pot).unwrap();
        let write = PreparedMutation::from_batch(Some(MutationId::from(id)), batch);
        let origin = if id.starts_with("agent") {
            "agent"
        } else {
            "import"
        };
        let provenance = ProvenanceContext {
            actor_user_id: Some("ada".into()),
            origin: Some(origin.into()),
            committed_at: Some(now),
            ..ProvenanceContext::default()
        };
        let applied = store.compare_and_apply(&pot, revision, &write, Some(&provenance));
        applied.unwrap().result.commit_id.unwrap()
    };
    let head = || store.journal_status(&pot).unwrap().head.unwrap();
    let preview = |id: &str, target: &str, mode| {
        let request = RestoreRequest {
            preview_id: id.to_owned(),
            target_commit_id: target,
            expected_head: &head(),
            mode,
            actor: "ada",
            host: "here",
            now,
        };
        store.create_restore_preview(&pot, &request)
    };
    let apply_as = |id: &str, actor: &str, host: &str, now| {
        store.apply_restore_preview(&pot, id, actor, host, now)
    };
    let apply = |id: &str| apply_as(id, "ada", "here", now);
    fn code<T: std::fmt::Debug>(answer: Result<T, StoreError>) -> &'static str {
        match answer {
            Err(StoreError::Journal(refusal)) => refusal.code,
            other => panic!("expected a refusal, got {other:?}"),
        }
    }
    let at = |seconds: i64| UtcMicros::from_secs(1_700_000_000 + seconds);
    let counts = || {
        let counts = store.counts(&Reader::whole(&pot), later()).unwrap();
        (counts.entity_count, counts.active_claim_count)
    };

    let c1 = write("agent-1", sample_batch("api", "core", at(100)));
    let c2 = write("import-2", sample_batch("billing", "payments", at(200)));
    assert_eq!(counts(), (4, 2));

    // A preview is for the head that its caller saw.
    let request = RestoreRequest {
        preview_id: "p-0".into(),
        target_commit_id: &c1,
        expected_head: &c1,
        mode: RestoreMode::Rollback,
        actor: "ada",
        host: "here",
        now,
    };
    assert_eq!(
        code(store.create_restore_preview(&pot, &request)),
        "preview_stale"
    );
    let unknown = preview("p-0", "commit-gen-1-99", RestoreMode::Revert);
    assert_eq!(code(unknown), "outside_coverage");
    let nothing = preview("p-0", &c2, RestoreMode::Rollback);
    assert_eq!(code(nothing), "invalid_journal");
    assert_eq!(code(apply("p-0")), "preview_not_found");

    // JRN-5: only its owner can apply it, and only in time.
    let (shown, plan) = preview("p-1", &c2, RestoreMode::Revert).unwrap();
    assert!(plan.verify_inverse_hash());
    assert_eq!(shown.target_commit_ids, std::slice::from_ref(&c2));
    let end = shown.expires_at;
    assert_eq!(
        code(apply_as("p-1", "bob", "here", now)),
        "preview_scope_mismatch"
    );
    assert_eq!(
        code(apply_as("p-1", "ada", "there", now)),
        "preview_scope_mismatch"
    );
    assert_eq!(code(apply_as("p-1", "ada", "here", end)), "preview_expired");
    assert_eq!(counts(), (4, 2));
    let applied = apply_as("p-1", "ada", "here", UtcMicros(end.0 - 1)).unwrap();
    assert!(!applied.replayed);
    assert_eq!(applied.claims.len(), 1);
    assert_eq!(applied.commit.commit_id, head());
    assert_eq!(applied.commit.origin, "revert");
    assert_eq!(applied.commit.message, format!("revert {c2}"));
    assert_eq!(counts(), (2, 1));

    // JRN-6: its owner gets the same commit again, whatever happened since.
    let c4 = write("import-3", sample_batch("search", "infra", at(300)));
    let revision = store.current_version(&pot).unwrap();
    let late = apply_as("p-1", "ada", "here", UtcMicros(end.0 + 1)).unwrap();
    assert!(late.replayed);
    assert_eq!(late.commit, applied.commit);
    assert_eq!(
        code(apply_as("p-1", "bob", "here", now)),
        "preview_scope_mismatch"
    );
    assert_eq!(store.current_version(&pot).unwrap(), revision);

    // A write or a guard after the preview stops it.
    preview("p-2", &c1, RestoreMode::Rollback).unwrap();
    let c5 = write("agent-4", sample_batch("index", "platform", at(350)));
    assert_eq!(code(apply("p-2")), "preview_stale");
    preview("p-3", &c4, RestoreMode::Rollback).unwrap();
    let guard = ResourceGuard {
        operation_id: "op-1".into(),
        owner: "ada".into(),
        generation: 0,
        status: "incomplete".into(),
    };
    store.set_resource_guard(&pot, Some(guard)).unwrap();
    assert_eq!(code(apply("p-3")), "resource_incomplete");
    assert_eq!(
        code(preview("p-0", &c4, RestoreMode::Rollback)),
        "resource_incomplete"
    );
    store.set_resource_guard(&pot, None).unwrap();

    // JRN-4: a commit before the head can be undone, unless a later one changed
    // or uses its records.
    preview("p-4", &c1, RestoreMode::Revert).unwrap();
    assert_eq!(counts().0, 6);
    apply("p-4").unwrap();
    assert_eq!(counts().0, 4);
    // A claim cannot come back without its entities: undo both, then ask only
    // for the claim.
    let linked = write("import-5", sample_batch("mail", "platform", at(360)));
    let used = preview("p-0", &c5, RestoreMode::Revert);
    assert_eq!(code(used), "invalid_journal");
    preview("p-5", &linked, RestoreMode::Revert).unwrap();
    let undone = apply("p-5").unwrap().commit.commit_id;
    preview("p-6", &c5, RestoreMode::Revert).unwrap();
    apply("p-6").unwrap();
    assert_eq!(
        code(preview("p-0", &undone, RestoreMode::Revert)),
        "invalid_journal"
    );

    // A rollback over a commit that closed a claim, changed an entity and added
    // records gives back exactly the pot of the target, also in its indexes.
    let open = ClaimQueryFilter {
        predicates: vec!["OWNED_BY".into()],
        ..Default::default()
    };
    let exported = store.export_snapshot(&pot).unwrap();
    let open_claims = store.find_claims(&Reader::whole(&pot), &open).unwrap();
    let target = head();
    let mut closing = sample_batch("ledger", "payments", at(400));
    closing.entity_upserts.push(EntityUpsert {
        entity_key: "team:infra".into(),
        labels: vec![],
        properties: BTreeMap::from([("name".to_owned(), serde_json::json!("renamed"))]),
    });
    closing
        .invalidations
        .push(potpie_core::mutations::InvalidationOp {
            target_edge: Some((
                "OWNED_BY".into(),
                "service:search".into(),
                "team:infra".into(),
            )),
            valid_to: at(400),
            ..Default::default()
        });
    let closed = write("agent-6", closing);
    write("import-7", sample_batch("search", "tools", at(410)));
    // The first owner cannot come back beside the new one.
    let reopened = preview("p-0", &closed, RestoreMode::Revert);
    assert!(matches!(reopened, Err(StoreError::Lifecycle(_))));
    assert_ne!(
        store.find_claims(&Reader::whole(&pot), &open).unwrap(),
        open_claims
    );
    let (shown, _) = preview("p-7", &target, RestoreMode::Rollback).unwrap();
    assert_eq!(shown.target_commit_ids.len(), 2);
    apply("p-7").unwrap();
    assert_eq!(store.export_snapshot(&pot).unwrap(), exported);
    assert_eq!(
        store.find_claims(&Reader::whole(&pot), &open).unwrap(),
        open_claims
    );

    // The journal shows a changed record by its fields.
    let (header, delta) = store.get_commit(&pot, &closed).unwrap().unwrap();
    assert_eq!(header.affected_record_count, delta.len());
    let changes = delta.changes(&pot, 0, usize::MAX);
    let renamed = changes.iter().find(|one| one.logical_key == "team:infra");
    let renamed = renamed.unwrap();
    assert_eq!(renamed.action, "patch");
    assert_eq!(renamed.fields.len(), 1);
    assert_eq!(renamed.fields[0].path, ["properties", "name"]);
    assert_eq!(delta.changes(&pot, 1, 2), changes[1..3]);
    assert_eq!(store.get_commit(&pot, "commit-gen-2-1").unwrap(), None);

    // JRN-8: pages hold each commit once, also when commits are added meanwhile.
    let list = |filter: CommitFilter<'_>| store.list_commits(&pot, &filter).unwrap();
    let whole = list(CommitFilter {
        limit: 200,
        ..CommitFilter::default()
    });
    assert_eq!(whole.next_before, None);
    let sequences: Vec<_> = whole.commits.iter().map(|one| one.sequence).collect();
    let newest = store.journal_status(&pot).unwrap().sequence;
    assert_eq!(sequences, (1..=newest).rev().collect::<Vec<_>>());
    let mut paged = Vec::new();
    let mut before = None;
    loop {
        let page = list(CommitFilter {
            before,
            limit: 3,
            ..CommitFilter::default()
        });
        paged.extend(page.commits);
        if before.is_none() {
            write("import-8", sample_batch("late", "infra", at(500)));
        }
        before = page.next_before;
        if before.is_none() {
            break;
        }
    }
    assert_eq!(paged, whole.commits);
    let agent = list(CommitFilter {
        origin: Some("agent"),
        actor: Some("ada"),
        limit: 2,
        ..CommitFilter::default()
    });
    let ids: Vec<_> = agent.commits.iter().map(|one| &one.commit_id).collect();
    assert_eq!(ids, [&closed, &c5]);
    let rest = list(CommitFilter {
        origin: Some("agent"),
        before: agent.next_before,
        limit: 2,
        ..CommitFilter::default()
    });
    assert_eq!(rest.commits.len(), 1);
    assert_eq!((&rest.commits[0].commit_id, rest.next_before), (&c1, None));
    let billing = list(CommitFilter {
        logical_key: Some("service:billing"),
        limit: 9,
        ..CommitFilter::default()
    });
    assert_eq!(billing.commits.len(), 2);

    // A reset is a barrier, and JRN-7: rollback does not come back.
    preview("p-8", &target, RestoreMode::Rollback).unwrap();
    assert!(!store.disable_rollback(&pot).unwrap().rollback_enabled);
    assert_eq!(code(apply("p-8")), "rollback_disabled");
    assert_eq!(
        code(preview("p-0", &target, RestoreMode::Rollback)),
        "rollback_disabled"
    );
    assert!(apply("p-1").unwrap().replayed);
    write("import-9", sample_batch("last", "infra", at(600)));

    let pot = PotId::from("pot-journal-reset");
    let batch = sample_batch("api", "core", at(100));
    let first = PreparedMutation::from_batch(Some(MutationId::from("r-1")), batch);
    let first = store
        .compare_and_apply(&pot, Revision(0), &first, None)
        .unwrap();
    let first = first.result.commit_id.unwrap();
    let reset = store
        .reset_pot(&pot, None, None)
        .unwrap()
        .result
        .commit_id
        .unwrap();
    let request = RestoreRequest {
        preview_id: "p-9".into(),
        target_commit_id: &first,
        expected_head: &reset,
        ..request
    };
    assert_eq!(
        code(store.create_restore_preview(&pot, &request)),
        "rollback_barrier"
    );
}

/// Counts the letters of a text, and first does what a test asks for.
struct Letters<'a> {
    id: &'a str,
    first: &'a (dyn Fn() -> Result<(), StoreError> + Sync),
}

impl Embedder for Letters<'_> {
    fn embedder_id(&self) -> &str {
        self.id
    }

    fn dimensions(&self) -> usize {
        26
    }

    fn embed(&self, text: &str) -> Result<Vec<f32>, StoreError> {
        (self.first)()?;
        let mut counts = vec![0.0; 26];
        for letter in text.bytes().filter(u8::is_ascii_lowercase) {
            counts[usize::from(letter - b'a')] += 1.0;
        }
        Ok(counts)
    }
}

/// `IDX-1`, `IDX-3`, `IDX-4` and `IDX-8`: which claims wait for a vector, and
/// which ones a search measures.
pub fn verify_claim_index_contract<S>(store: &S)
where
    S: GraphMutationDoor + ClaimQuery + ClaimIndex,
{
    let at = UtcMicros(1_720_000_000_000_000);
    let pot = PotId::from("pot-vectors");
    let write = |service: &str, batch: MutationBatch| {
        let revision = store.current_version(&pot).unwrap();
        let prepared = PreparedMutation::from_batch(Some(MutationId::from(service)), batch);
        store
            .compare_and_apply(&pot, revision, &prepared, None)
            .unwrap();
    };
    let nothing = || Ok(());
    let embedder = Letters {
        id: "letters",
        first: &nothing,
    };
    let every = ClaimQueryFilter {
        include_invalidated: true,
        ..Default::default()
    };
    let search = |embedder: &Letters<'_>, filter: &ClaimQueryFilter, limit: usize| {
        let near = Near {
            embedder_id: embedder.id,
            vector: &embedder.embed("service:zzz owned").unwrap(),
            limit,
        };
        store.find_similar_claims(&Reader::whole(&pot), filter, &near)
    };
    // The services that a search measures, best first.
    let measured = |filter: &ClaimQueryFilter, limit: usize| {
        let found = search(&embedder, filter, limit).unwrap();
        let mut found: Vec<_> = found
            .into_iter()
            .filter_map(|(claim, score)| Some((score?, claim.subject_key)))
            .collect();
        found.sort_by(|a, b| b.0.total_cmp(&a.0));
        found.into_iter().map(|(_, key)| key).collect::<Vec<_>>()
    };
    let pending = || {
        let count = store.pending_claim_count(&pot).unwrap();
        assert_eq!(count, store.claim_index_status(&pot).unwrap().pending);
        count
    };

    assert_eq!(
        store.claim_index_status(&pot).unwrap(),
        ClaimIndexStatus::default()
    );
    for service in ["zzz", "zq", "xk"] {
        write(service, sample_batch(service, "t", at));
    }
    // A search finds what waits, and measures nothing of it.
    assert_eq!(pending(), 3);
    assert_eq!(search(&embedder, &every, 9).unwrap().len(), 3);
    assert_eq!(measured(&every, 9), [""; 0]);

    // A failure leaves the marks, and a budget leaves the rest.
    let fail = || Err(StoreError::Internal("no model".to_owned()));
    let failing = Letters {
        id: "letters",
        first: &fail,
    };
    assert!(store.embed_claims(&pot, &failing, 9).is_err());
    assert_eq!(pending(), 3);
    assert_eq!(store.embed_claims(&pot, &embedder, 1).unwrap(), (1, 2));
    assert_eq!(measured(&every, 9).len(), 1);
    assert_eq!(store.embed_claims(&pot, &embedder, 9).unwrap(), (2, 0));
    let own = Some(("letters".to_owned(), 26));
    assert_eq!(store.claim_index_status(&pot).unwrap().embedder, own);
    let ranked = ["service:zzz", "service:zq", "service:xk"];
    assert_eq!(measured(&every, 9), ranked);
    assert_eq!(measured(&every, 2), ranked[..2]);
    let two = ClaimQueryFilter {
        subject_keys: vec!["service:xk".into(), "service:zq".into()],
        ..every.clone()
    };
    assert_eq!(measured(&two, 1), ["service:zq"]);

    // The end of a claim leaves its text, so its vector stays.
    write(
        "end",
        MutationBatch {
            invalidations: vec![InvalidationOp {
                target_entity_key: Some("service:zq".into()),
                valid_to: UtcMicros(at.0 + 1),
                ..Default::default()
            }],
            ..Default::default()
        },
    );
    assert_eq!(pending(), 0);
    assert_eq!(measured(&every, 9), ranked);
    assert_eq!(
        measured(&ClaimQueryFilter::default(), 9),
        ["service:zzz", "service:xk"]
    );

    // Another embedder needs a new index.
    let other = Letters {
        id: "other",
        first: &nothing,
    };
    let refused = search(&other, &every, 9).unwrap_err();
    assert!(matches!(refused, StoreError::EmbedderMismatch { .. }));
    store.rebuild_claim_index(&pot).unwrap();
    assert_eq!(pending(), 3);
    assert_eq!(measured(&every, 9), [""; 0]);
    assert_eq!(store.embed_claims(&pot, &other, 9).unwrap(), (3, 0));
    let found = search(&other, &every, 9).unwrap();
    assert!(found.iter().all(|(_, score)| score.is_some()));

    // What changes while it is embedded waits for the next time.
    write("late", sample_batch("late", "t", at));
    let reset = || store.reset_pot(&pot, None, None).map(drop);
    let slow = Letters {
        id: "other",
        first: &reset,
    };
    assert_eq!(store.embed_claims(&pot, &slow, 1).unwrap(), (0, 4));
    assert_eq!(store.embed_claims(&pot, &other, 9).unwrap(), (4, 0));
    assert_eq!(search(&other, &every, 9).unwrap().len(), 0);

    // A claim that comes back needs its vector again.
    write("again", sample_batch("zzz", "t", at));
    assert_eq!(pending(), 1);
    assert_eq!(store.embed_claims(&pot, &other, 9).unwrap(), (1, 0));
    let found = search(&other, &every, 9).unwrap();
    assert!(matches!(found.as_slice(), [(_, Some(score))] if *score > 0.0));
}

/// `RET-4` and `RET-6`: which claims compete for an answer.
pub fn verify_candidates_contract<S>(store: &S)
where
    S: GraphMutationDoor + ClaimQuery + ClaimIndex,
{
    let at = UtcMicros(1_720_000_000_000_000);
    let pot = PotId::from("pot-candidates");
    let nothing = || Ok(());
    let embedder = Letters {
        id: "letters",
        first: &nothing,
    };
    let write = |id: &str, batch: MutationBatch| {
        let revision = store.current_version(&pot).unwrap();
        let prepared = PreparedMutation::from_batch(Some(MutationId::from(id)), batch);
        store
            .compare_and_apply(&pot, revision, &prepared, None)
            .unwrap();
        store.embed_claims(&pot, &embedder, usize::MAX).unwrap();
    };
    let say = |service: &str, fact: &str| {
        let mut batch = sample_batch(service, "t", at);
        let properties = &mut batch.edge_upserts[0].properties;
        properties.insert("fact".into(), serde_json::json!(fact));
        batch
    };
    write("rare", say("rare", "Copper latch"));
    write("half", say("half", "copper wire"));
    write("near", say("near", "zzzzz zzzzzz zzzzzzz zzzzzzzz"));
    let mut many = MutationBatch::default();
    for number in 0..40 {
        let one = say(&format!("n{number}"), "a plain latch");
        many.entity_upserts.extend(one.entity_upserts);
        many.edge_upserts.extend(one.edge_upserts);
    }
    write("many", many);
    write("last", say("last", "a plain door"));

    let filter = ClaimQueryFilter {
        active_at: Some(UtcMicros(at.0 + 1)),
        ..Default::default()
    };
    let ask = |reader: &Reader, words: &str, near: &str| {
        let words = QueryWords::new(words);
        let vector = embedder.embed(near).unwrap();
        let lookup = Lookup {
            words: &words,
            near: Some(Near {
                embedder_id: embedder.id,
                vector: &vector,
                limit: 1,
            }),
            whole: 10,
            by_words: 2,
            newest: 1,
        };
        let found = store.find_candidates(reader, &filter, &lookup).unwrap();
        assert!(found.is_whole() || found.claims.len() <= 4);
        // However it was found, it is measured.
        assert!(found.claims.iter().all(|(_, score)| score.is_some()));
        let keys = found.claims.iter().map(|(claim, _)| &claim.subject_key);
        let keys: BTreeSet<_> = keys.map(|key| key.replace("service:", "")).collect();
        (keys, found.allowed)
    };
    let whole = Reader::whole(&pot);
    let (found, allowed) = ask(&whole, "COPPER, latch", "zzzz");
    assert_eq!(allowed, 44);
    for name in ["rare", "half", "near", "last"] {
        assert!(found.contains(name), "{name} is not in {found:?}");
    }
    // A word that nothing has, and one that no key can hold, find nothing.
    let long = "x".repeat(2_000);
    assert!(ask(&whole, &format!("nowhere {long}"), "z")
        .0
        .contains("last"));

    // A claim that ended leaves its place to others.
    let end = InvalidationOp {
        target_entity_key: Some("service:rare".into()),
        valid_to: UtcMicros(at.0 + 1),
        ..Default::default()
    };
    write(
        "end",
        MutationBatch {
            invalidations: vec![end],
            ..Default::default()
        },
    );
    let (found, allowed) = ask(&whole, "copper", "zzzz");
    assert_eq!(allowed, 43);
    assert!(found.contains("half") && !found.contains("rare"));

    // A restricted reader has no part in what they do not see (VIS-4).
    let nobody = Reader {
        allowed: Some(Arc::new(Allowed::only(vec![], &[]).unwrap())),
        ..whole
    };
    let origin = Origin::new(Some(7), None).unwrap();
    let mut hidden = say("hidden", "velvet");
    origin.mark(&mut hidden.edge_upserts[0].properties, None);
    write("hidden", hidden);
    let (found, allowed) = ask(&nobody, "velvet", "velvet");
    assert!(!found.contains("hidden") && allowed == found.len());
}

/// Verify `CLM-9` for every order of a start, two ends and a moment, also before
/// 1970, and for questions about one claim, some and all.
pub fn verify_claim_times_contract<S>(store: &S)
where
    S: GraphMutationDoor + ClaimQuery + ClaimIndex + GraphAnalytics,
{
    let pot = PotId::from("pot-times");
    let reader = Reader::whole(&pot);
    let mut times: Vec<[Option<i64>; 3]> = Vec::new();
    for start in [None, Some(-1), Some(0), Some(1)] {
        for invalid in [None, Some(-1), Some(0), Some(1), Some(2)] {
            for until in [None, Some(-1), Some(0), Some(1), Some(2)] {
                let ends = [invalid, until].into_iter().flatten();
                if ends.into_iter().all(|end| start.is_none_or(|at| at < end)) {
                    times.push([start, invalid, until]);
                }
            }
        }
    }
    let mut batch = MutationBatch::default();
    for (number, times) in times.iter().enumerate() {
        let mut one = sample_batch(&format!("t{number}"), "t", UtcMicros(0));
        let edge = &mut one.edge_upserts[0];
        for (field, time) in ["valid_at", "invalid_at", "valid_until"].iter().zip(times) {
            let time = time.map(|time| UtcMicros(time).to_iso8601());
            let field = (*field).to_owned();
            edge.properties.insert(field, serde_json::json!(time));
        }
        // The two halves have an index key of their own.
        let half = if number % 2 == 0 { "even" } else { "odd" };
        let subgraph = serde_json::json!(half);
        edge.properties.insert("subgraph".into(), subgraph);
        batch.entity_upserts.extend(one.entity_upserts);
        batch.edge_upserts.extend(one.edge_upserts);
    }
    let prepared = PreparedMutation::from_batch(Some(MutationId::from("times")), batch);
    store
        .compare_and_apply(&pot, Revision(0), &prepared, None)
        .unwrap();

    let key = |number: usize| format!("service:t{number}");
    let every = 0..times.len();
    let mut questions: Vec<(ClaimQueryFilter, Vec<usize>)> = Vec::new();
    questions.push((ClaimQueryFilter::default(), every.clone().collect()));
    let odd = ClaimQueryFilter {
        subgraph: Some("odd".into()),
        ..Default::default()
    };
    questions.push((
        odd,
        every.clone().filter(|number| number % 2 == 1).collect(),
    ));
    questions.extend(every.map(|number| {
        let filter = ClaimQueryFilter {
            subject_keys: vec![key(number)],
            ..Default::default()
        };
        (filter, vec![number])
    }));
    let words = QueryWords::new("owned");
    let lookup = Lookup {
        words: &words,
        near: None,
        whole: 0,
        by_words: usize::MAX,
        newest: 0,
    };
    for at in [i64::MIN, -2, -1, 0, 1, 2, i64::MAX] {
        let has_ended = |number: &usize| {
            let [_, invalid, until] = times[*number];
            [invalid, until].into_iter().flatten().any(|end| end <= at)
        };
        for (filter, asked) in &questions {
            let filter = ClaimQueryFilter {
                active_at: Some(UtcMicros(at)),
                ..filter.clone()
            };
            let has_begun = |number: &usize| times[*number][0].is_none_or(|start| start <= at);
            let open = asked.iter().filter(|number| !has_ended(number));
            let held: BTreeSet<_> = open.filter(|one| has_begun(one)).map(|n| key(*n)).collect();
            let found = store.find_claims(&reader, &filter).unwrap().into_iter();
            let found: BTreeSet<_> = found.map(|claim| claim.subject_key).collect();
            assert_eq!(found, held, "at {at} of {filter:?}");
            let found = store.find_candidates(&reader, &filter, &lookup).unwrap();
            let found = found.claims.into_iter();
            let found: BTreeSet<_> = found.map(|(claim, _)| claim.subject_key).collect();
            assert_eq!(found, held, "candidates at {at} of {filter:?}");
        }
        let open = (0..times.len()).filter(|number| !has_ended(number));
        let counts = store.counts(&reader, UtcMicros(at)).unwrap();
        assert_eq!(counts.active_claim_count, open.count(), "at {at}");
        assert_eq!(
            store.totals(&reader, UtcMicros(at)).unwrap(),
            (counts.entity_count, counts.active_claim_count),
            "at {at}"
        );
    }
    // Without a moment there is no clock.
    for (filter, asked) in &questions {
        let kept = asked.iter().filter(|number| times[**number][1].is_none());
        let found = store.find_claims(&reader, filter).unwrap();
        assert_eq!(found.len(), kept.count(), "{filter:?}");
    }
}

/// A pending item for store conformance and cross-store history tests.
pub fn pending_item(pot: &PotId, id: &str, created_at: UtcMicros) -> crate::InboxItem {
    crate::InboxItem {
        item_id: id.to_owned(),
        pot_id: pot.clone(),
        status: crate::InboxStatus::Pending,
        summary: format!("summary of {id}"),
        details: Some("Verify the timeout policy".to_owned()),
        evidence: vec!["github:pr:848".to_owned()],
        source_refs: vec![format!("ref:{id}")],
        suspected_subgraphs: vec!["architecture".to_owned()],
        created_by: [("actor".to_owned(), serde_json::json!({"tags": ["x", 1.5]}))]
            .into_iter()
            .collect(),
        created_at,
        claimed_by: None,
        claimed_at: None,
        claim_expires_at: None,
        closed_by: None,
        closed_at: None,
        linked_plan_id: None,
        linked_mutation_id: None,
        rejection_reason: None,
    }
}

/// Verify that `InboxStore` stores items whole, filters and orders them, and
/// changes each one by the rules INB-1 to INB-4.
pub fn verify_inbox_store_contract<I: crate::InboxStore>(store: &I) {
    use crate::{InboxChange, InboxFilter, InboxRefusal, InboxStatus, InboxStep};

    let pot = PotId::from("pot-inbox");
    let at = |secs| UtcMicros::from_secs(1_700_000_000 + secs);
    let item = |id: &str, created| pending_item(&pot, id, at(created));
    let change = |id: &str, actor: &str, now: i64, step: InboxStep| {
        let change = InboxChange {
            actor: actor.to_owned(),
            now: at(now),
            step,
        };
        store.change_inbox_item(&pot, id, &change).unwrap()
    };
    let claim = |id: &str, actor: &str, now: i64| {
        let lease_end = at(now + 60);
        change(id, actor, now, InboxStep::Claim { lease_end }).unwrap()
    };
    let reject = || InboxStep::Reject {
        reason: "duplicate".to_owned(),
    };

    let first = item("inb-1", 0);
    store.add_inbox_item(&first).unwrap();
    assert_eq!(
        store.get_inbox_item(&pot, "inb-1").unwrap(),
        Some(first.clone())
    );
    assert!(store.add_inbox_item(&first).is_err(), "an ID is used once");
    assert_eq!(
        store
            .get_inbox_item(&PotId::from("pot-other"), "inb-1")
            .unwrap(),
        None
    );
    for missing in ["", "inb-9", &"long".repeat(500)] {
        assert_eq!(store.get_inbox_item(&pot, missing).unwrap(), None);
        assert_eq!(change(missing, "a", 0, reject()), None);
    }

    // The lease keeps others out until the moment it ends.
    assert_eq!(claim("inb-1", "a", 0).1, None);
    assert_eq!(claim("inb-1", "a", 30).1, None, "the holder may renew");
    let (held, refusal) = claim("inb-1", "b", 89);
    assert_eq!(refusal, Some(InboxRefusal::Held));
    assert_eq!(held.claimed_by.as_deref(), Some("a"));
    let (_, refusal) = change("inb-1", "b", 89, reject()).unwrap();
    assert_eq!(refusal, Some(InboxRefusal::Held));
    assert_eq!(store.get_inbox_item(&pot, "inb-1").unwrap(), Some(held));
    assert_eq!(claim("inb-1", "b", 90).1, None);

    let apply = InboxStep::Apply {
        plan_id: Some("plan-99".to_owned()),
        mutation_id: Some("mut-99".to_owned()),
    };
    let (applied, refusal) = change("inb-1", "b", 100, apply).unwrap();
    assert_eq!(refusal, None);
    assert_eq!(applied.status, InboxStatus::Applied);
    assert_eq!(applied.closed_by.as_deref(), Some("b"));
    assert_eq!(applied.linked_plan_id.as_deref(), Some("plan-99"));
    assert_eq!(applied.linked_mutation_id.as_deref(), Some("mut-99"));
    assert_eq!(claim("inb-1", "b", 500).1, Some(InboxRefusal::Final));
    assert_eq!(store.get_inbox_item(&pot, "inb-1").unwrap(), Some(applied));

    // Newest change first: `inb-1` closed at 100, after `inb-3` was created.
    for (id, created) in [("inb-2", 10), ("inb-3", 50)] {
        store.add_inbox_item(&item(id, created)).unwrap();
    }
    let ids = |filter: &InboxFilter, limit| -> Vec<String> {
        let found = store.list_inbox_items(&pot, filter, limit).unwrap();
        found.into_iter().map(|item| item.item_id).collect()
    };
    let every = InboxFilter::default();
    assert_eq!(ids(&every, 10), ["inb-1", "inb-3", "inb-2"]);
    assert_eq!(ids(&every, 2), ["inb-1", "inb-3"]);
    let filtered = |edit: &dyn Fn(&mut InboxFilter)| {
        let mut filter = InboxFilter::default();
        edit(&mut filter);
        ids(&filter, 10)
    };
    assert_eq!(
        filtered(&|f| f.statuses = vec![InboxStatus::Pending]),
        ["inb-3", "inb-2"]
    );
    assert_eq!(
        filtered(&|f| f.claimed_by = Some("b".to_owned())),
        ["inb-1"]
    );
    assert_eq!(
        filtered(&|f| f.source_ref = Some("ref:inb-2".to_owned())),
        ["inb-2"]
    );
    assert_eq!(
        filtered(&|f| f.source_ref = Some("github:pr:848".to_owned())).len(),
        3
    );
    assert!(filtered(&|f| f.suspected_subgraph = Some("other".to_owned())).is_empty());
    // `inb-1` was created before the window and closed after it, but it was
    // claimed at 90.
    assert_eq!(
        filtered(&|f| (f.since, f.until) = (Some(at(50)), Some(at(90)))),
        ["inb-1", "inb-3"]
    );

    // INB-4: of competing workers, one takes the item.
    let (claim, start) = (&claim, std::sync::Barrier::new(4));
    let winners: Vec<&str> = std::thread::scope(|scope| {
        let workers: Vec<_> = ["w1", "w2", "w3", "w4"]
            .into_iter()
            .map(|worker| {
                let start = &start;
                scope.spawn(move || {
                    start.wait();
                    claim("inb-2", worker, 200).1.is_none().then_some(worker)
                })
            })
            .collect();
        workers
            .into_iter()
            .filter_map(|worker| worker.join().unwrap())
            .collect()
    });
    let stored = store.get_inbox_item(&pot, "inb-2").unwrap().unwrap();
    assert_eq!(winners.len(), 1);
    assert_eq!(stored.claimed_by.as_deref(), Some(winners[0]));
}

fn guide(intro: &str) -> Source {
    let meta = serde_json::json!({
        "source_ref": "docs/limits.md",
        "sections": [
            { "slug": "errors", "title": "Error Codes", "summary": "Codes",
              "chunks": [{ "seq": 0, "label": "Quota" }] },
            { "slug": "retry", "title": "Retry Budget", "summary": "Backoff",
              "chunks": [{ "seq": 0, "label": "Backoff" }] },
        ]
    });
    let files = [
        ("meta.json", meta.to_string()),
        ("errors/0000.txt", intro.to_owned()),
        (
            "retry/0000.txt",
            "Use exponential backoff.\n\"api_key\": \"hunter2secret\"".to_owned(),
        ),
    ];
    let files = files.map(|(name, text)| (name.to_owned(), text));
    Source::read(&files.into(), false).unwrap()
}

/// Verify `DOC-3`, `DOC-4` and `DOC-6` to `DOC-9`: revisions, the late half of
/// a reset and of a snapshot import, and an index that follows the texts.
pub fn verify_resource_store_and_index_contract<R: ResourceStore + ResourceIndex>(
    store: &R,
    embedder: &dyn Embedder,
) {
    let (pot, other) = (PotId::from("pot-res"), PotId::from("pot-res-other"));
    let quota = "The gateway returns ERR_QUOTA_EXCEEDED with HTTP 429.";
    let id = |text: &str| ResourceId::parse(text).unwrap();
    let find = |pot: &PotId, query: &str| -> Vec<String> {
        let hits = store.search_resources(pot, query, None, None, 5).unwrap();
        hits.iter().map(|hit| hit.id.to_string()).collect()
    };

    let (first, indexed) = store
        .import(&pot, "limits", guide(quota), Revision(3))
        .unwrap();
    assert_eq!((first.is_new, first.revision.manifest.revision), (true, 1));
    assert_eq!((indexed.chunks, indexed.pending), (2, 2));
    assert_eq!(store.embed_pending(&pot, embedder, 1).unwrap(), (1, 1));
    assert_eq!(store.embed_pending(&pot, embedder, 9).unwrap(), (1, 0));

    // Punctuation of the query language is no error, and pots do not mix.
    let query = r#"ERR_QUOTA_EXCEEDED "unclosed:foo* NOT NEAR"#;
    let hits = store
        .search_resources(&pot, query, None, Some(embedder), 5)
        .unwrap();
    assert_eq!(
        hits[0].id.to_string(),
        "potpie://res/limits/errors/0000@rev1"
    );
    assert_eq!(hits[0].source_ref.as_deref(), Some("docs/limits.md"));
    assert!(hits[0].lexical_rank == Some(1) && hits[0].similarity.is_some());
    assert!(find(&other, "ERR_QUOTA_EXCEEDED").is_empty());
    let elsewhere =
        store.search_resources(&pot, query, Some(&["none".to_owned()]), Some(embedder), 5);
    assert!(elsewhere.unwrap().is_empty());
    // The index never sees a credential.
    assert!(find(&pot, "hunter2secret").is_empty());

    // The same content is the same revision. A changed chunk is indexed alone.
    let (again, indexed) = store
        .import(&pot, "limits", guide(quota), Revision(4))
        .unwrap();
    assert!(!again.is_new);
    assert_eq!((indexed.pending, indexed.removed_chunks), (0, 0));
    let (second, indexed) = store
        .import(
            &pot,
            "limits",
            guide("Now ERR_LIMIT with HTTP 429."),
            Revision(5),
        )
        .unwrap();
    assert_eq!(second.revision.manifest.revision, 2);
    assert_eq!((indexed.pending, indexed.removed_chunks), (1, 1));
    assert!(find(&pot, "ERR_QUOTA_EXCEEDED").is_empty());
    assert_eq!(
        find(&pot, "ERR_LIMIT"),
        ["potpie://res/limits/errors/0000@rev2"]
    );
    let ids = ["errors/0000@rev1", "errors/0000@rev2", "errors/0001"];
    let ids = ids.map(|rest| id(&format!("potpie://res/limits/{rest}")));
    let texts = store.texts(&pot, &ids).unwrap();
    assert_eq!(texts[0].as_deref(), Some(quota));
    assert_eq!(texts[1].as_deref(), Some("Now ERR_LIMIT with HTTP 429."));
    assert_eq!(texts[2], None);

    let pending = |revision| {
        let manifest = store.manifest(&pot, "limits", revision).unwrap().unwrap();
        manifest.pending_review_sections
    };
    assert_eq!(pending(None), ["errors"]);
    store.reviewed(&pot, "limits", 2).unwrap();
    assert!(pending(None).is_empty() && pending(Some(1)).is_empty());

    // A snapshot gives back every revision.
    let saved = store.export(&pot).unwrap();
    assert_eq!(saved["limits"].len(), 2);
    store.publish(&other, &saved, Revision(1)).unwrap();
    assert_eq!(store.export(&other).unwrap(), saved);
    assert_eq!(find(&other, "ERR_LIMIT").len(), 1);
    let (third, _) = store
        .import(&other, "limits", guide("x"), Revision(2))
        .unwrap();
    assert_eq!(third.revision.manifest.revision, 3);
    assert!(store.check_publish(&other, &saved).is_err());

    // The late half of a snapshot import leaves a newer change alone.
    store.publish(&other, &saved, Revision(1)).unwrap();
    assert_eq!(store.export(&other).unwrap()["limits"].len(), 3);
    assert!(store.remove(&other, "limits", Revision(4)).unwrap());
    assert!(!store.remove(&other, "limits", Revision(5)).unwrap());
    store.publish(&other, &saved, Revision(4)).unwrap();
    assert!(store.documents(&other).unwrap().is_empty());
    assert!(find(&other, "x backoff").is_empty());

    // Revisions go on after a deletion.
    let (fourth, _) = store
        .import(&other, "limits", guide("y"), Revision(6))
        .unwrap();
    assert_eq!(fourth.revision.manifest.revision, 4);

    // So does the late half of a reset, and an older snapshot stays gone.
    assert_eq!(store.purge(&other, Revision(6)).unwrap(), 0);
    assert_eq!(store.purge(&other, Revision(7)).unwrap(), 1);
    store.publish(&other, &saved, Revision(6)).unwrap();
    let unknown = Documents::from([("notes".to_owned(), saved["limits"].clone())]);
    store.publish(&other, &unknown, Revision(6)).unwrap();
    assert!(store.documents(&other).unwrap().is_empty());

    // A document that a snapshot finds as it should be is stamped too.
    store.publish(&pot, &saved, Revision(9)).unwrap();
    assert_eq!(store.purge(&pot, Revision(8)).unwrap(), 0);

    let rebuilt = store.rebuild_resource_index(&pot, None).unwrap();
    assert_eq!((rebuilt.len(), rebuilt[0].1.pending), (1, 2));
    let status = store.resource_index_status(&pot).unwrap();
    assert_eq!((status.documents, status.chunks, status.windows), (1, 2, 2));
    assert_eq!((status.pending, status.embedder), (2, None));
    assert_eq!(find(&pot, "ERR_LIMIT").len(), 1);
}

/// `VIS-2` and `VIS-4`: a restricted reader gets the answers of a pot that
/// never had the hidden records.
pub fn verify_visibility_contract<S>(store: &S)
where
    S: GraphMutationDoor + ClaimQuery + GraphInspection + GraphAnalytics,
{
    let at = UtcMicros(1_720_000_000_000_000);
    let (full, part) = (PotId::from("pot-all"), PotId::from("pot-part"));
    let write = |pot: &PotId, service: &str, team: &str, source: i64| {
        let origin = Origin::new(Some(source), None).unwrap();
        let mut batch = sample_batch(service, team, at);
        for one in &mut batch.entity_upserts {
            origin.mark(&mut one.properties, None);
        }
        for one in &mut batch.edge_upserts {
            origin.mark(&mut one.properties, None);
        }
        let id = MutationId(format!("{service}-{team}"));
        let revision = store.current_version(pot).unwrap();
        let prepared = PreparedMutation::from_batch(Some(id), batch);
        store
            .compare_and_apply(pot, revision, &prepared, None)
            .unwrap();
    };
    // The hidden records come first in every order that a cut can use.
    for source in [2, 1] {
        for number in 0..3 {
            let (service, team) = (format!("s{source}{number}"), format!("t{source}"));
            write(&full, &service, &team, 3 - source);
            if source == 2 {
                write(&part, &service, &team, 1);
            }
        }
    }

    let allowed = Allowed::only(vec![1], &[]).unwrap();
    let reader = |pot: &PotId, allowed: Option<Allowed>| Reader {
        pot_id: pot.clone(),
        allowed: allowed.map(Arc::new),
    };
    let restricted = reader(&full, Some(allowed));
    let whole = Reader::whole(&part);
    let nobody = reader(&full, Some(Allowed::only(vec![], &[]).unwrap()));

    let find = |reader: &Reader, limit: Option<usize>| {
        let filter = ClaimQueryFilter {
            limit,
            ..Default::default()
        };
        let claims = store.find_claims(reader, &filter).unwrap();
        let mut subjects: Vec<_> = claims.into_iter().map(|one| one.subject_key).collect();
        subjects.sort();
        subjects
    };
    let subjects = ["service:s20", "service:s21", "service:s22"];
    assert_eq!(find(&restricted, None), subjects);
    assert_eq!(find(&restricted, Some(3)), subjects);
    assert_eq!(find(&restricted, Some(1)).len(), 1);
    assert_eq!(find(&nobody, None), [""; 0]);
    assert_eq!(
        find(&Reader::whole(&full), None).len(),
        6,
        "the hidden claims are stored"
    );

    let drawn = |slice: GraphSlice| {
        let entities: BTreeSet<_> = slice.entities.into_iter().map(|one| one.key).collect();
        let claims = slice.claims.into_iter();
        let claims: BTreeSet<_> = claims
            .map(|one| (one.subject_key, one.object_key))
            .collect();
        (entities, claims, slice.truncated)
    };
    for limit in [2, 3] {
        let overview = |reader: &Reader| {
            let view = Overview::new(false, Some(limit), at);
            drawn(store.overview(reader, &view).unwrap())
        };
        assert_eq!(overview(&restricted), overview(&whole), "limit {limit}");
        assert_eq!(overview(&restricted).2, limit == 2);
        let walk = |reader: &Reader, root: &str| {
            let walk = Walk::new(root, 2, "both", &[], limit, at);
            drawn(store.neighborhood(reader, &walk).unwrap())
        };
        assert_eq!(walk(&restricted, "team:t2"), walk(&whole, "team:t2"));
        assert_eq!(walk(&restricted, "team:t1").0.len(), 0);
        assert_eq!(walk(&nobody, "team:t2").0.len(), 0);
    }
    assert_eq!(
        store.counts(&restricted, later()).unwrap(),
        store.counts(&whole, later()).unwrap()
    );
    assert_eq!(store.totals(&restricted, later()).unwrap(), (4, 3));
    assert_eq!(store.totals(&nobody, later()).unwrap(), (0, 0));
    assert_eq!(
        store.claim_summary(&restricted).unwrap(),
        store.claim_summary(&whole).unwrap()
    );
    let keys = ["service:s10", "service:s20"].map(EntityKey::from);
    let labels = store.entity_labels(&restricted, &keys).unwrap();
    assert!(labels.keys().eq([&keys[1]]));
    let properties = store.entity_properties_many(&restricted, &keys).unwrap();
    assert!(properties.keys().eq([&keys[1]]));
    let all = ClaimQueryFilter::default();
    let all = store.find_claims(&Reader::whole(&full), &all).unwrap();
    let ids: Vec<_> = all.into_iter().map(|one| one.record_id).collect();
    assert_eq!(store.claims_by_id(&restricted, &ids).unwrap().len(), 3);

    // A record that a hidden source also knows is hidden, unless it is known
    // outside of all sources too.
    let hidden = Origin::new(Some(2), None).unwrap();
    for (origin, shown) in [(&hidden, false), (&Origin::default(), true)] {
        let key = EntityKey::from("team:t2");
        let stored = store
            .entity_properties_many(&Reader::whole(&full), std::slice::from_ref(&key))
            .unwrap();
        let mut team = EntityUpsert {
            entity_key: key.0.clone(),
            labels: vec![EntityLabel::Team],
            properties: BTreeMap::new(),
        };
        origin.mark(&mut team.properties, stored.get(&key));
        let batch = MutationBatch {
            entity_upserts: vec![team],
            ..Default::default()
        };
        let revision = store.current_version(&full).unwrap();
        let prepared = PreparedMutation::from_batch(None, batch);
        store
            .compare_and_apply(&full, revision, &prepared, None)
            .unwrap();
        let seen = store.entity_labels(&restricted, &[key]).unwrap();
        assert_eq!(!seen.is_empty(), shown);
    }
}
