//! Shared conformance test suite for every `potpie-store-api` implementation.
//!
//! Each backend crate (`potpie-store-memory`, LMDB, SQLite, redb, FalkorDB)
//! calls these functions in its test suite to prove behavioral equivalence
//! with the Phase 0 TLA+ models (`GraphWrite`, `IdempotencyKeyV2`,
//! `JournalRestore`) and query/snapshot/vector contracts.

use std::collections::BTreeMap;

use potpie_core::claims::UtcMicros;
use potpie_core::identity::claim_record_id;
use potpie_core::inspection::{Overview, Walk};
use potpie_core::journal::{ResourceGuard, RestoreMode};
use potpie_core::mutations::{EdgeUpsert, EntityUpsert, MutationBatch};
use potpie_core::ontology::EntityLabel;
use roaring::RoaringBitmap;

use crate::delta::{settle_batch, StoredClaims};
use crate::{
    ClaimQuery, ClaimQueryFilter, ClaimSummary, EntityKey, Fingerprint, GraphAnalytics,
    GraphInspection, GraphJournal, GraphMutationDoor, GraphSlice, GraphSnapshot,
    MutationExecutionLookup, MutationId, PlanId, PlanRecord, PlanStatus, PlanStore, PotId,
    PreparedMutation, ProvenanceContext, ReserveOutcome, Revision, StoreError, VectorIndex,
    WriteDisposition,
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
            pot_id: &pot,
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
            .find_claims(&ClaimQueryFilter {
                pot_id: pot.0.clone(),
                subject_keys: vec!["service:api".into()],
                include_invalidated: true,
                ..Default::default()
            })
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
    let stored = store.claims_by_id(&pot, &[missing, first.clone()]).unwrap();
    assert_eq!(stored.len(), 1);
    assert_eq!(stored[0].mutation_id.as_deref(), Some("s-2"));

    // A new owner ends the old one, whose record stays readable.
    write("s-3", sample_batch("api", "infra", at(20)), 20).unwrap();
    let handed_over = [
        ("team:core".to_owned(), Some(at(0)), Some(at(20))),
        ("team:infra".to_owned(), Some(at(20)), None),
    ];
    assert_eq!(owners(), handed_over);
    assert_eq!(store.claims_by_id(&pot, &[first]).unwrap().len(), 1);

    // A third owner from the same moment has no place in that history.
    let refused = write("s-4", sample_batch("api", "data", at(20)), 20);
    assert!(matches!(refused, Err(StoreError::Lifecycle(_))));
    assert_eq!(owners(), handed_over);

    // A retraction names the exact records that it closes.
    let retraction = MutationBatch {
        invalidations: vec![potpie_core::mutations::InvalidationOp {
            target_entity_key: Some("service:api".into()),
            target_edge: None,
            reason: "wrong".into(),
            superseded_by_key: None,
            valid_to: at(30),
            replacement_claim_key: None,
            target_claim_keys: vec![],
            target_claim_record_ids: vec![],
        }],
        ..MutationBatch::default()
    };
    let (revision, prepared) = settle("s-5", retraction, 30).unwrap();
    let closed = &prepared.batch.invalidations[0].target_claim_record_ids;
    assert_eq!(closed, &[claim_record_id(pot.as_str(), "s-3", 0)]);

    // What was settled at one revision is never written at another.
    write("s-6", sample_batch("web", "core", at(30)), 30).unwrap();
    assert!(matches!(
        store.compare_and_apply(&pot, revision, &prepared, None),
        Err(StoreError::VersionConflict { .. })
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
    let counts = store.counts(&pot_a).unwrap();
    assert_eq!(counts.entity_count, 3);
    assert_eq!(counts.active_claim_count, 2);
    let summary = store.claim_summary(&pot_a).unwrap();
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
    let fresh = store.freshness(&pot_a).unwrap();
    assert_eq!(fresh.revision, Revision(1));

    // Neighborhood depth 1 vs depth 2
    let hop1 = store
        .neighborhood(&pot_a, &Walk::new("service:web", 1, "both", &[], 50, t1))
        .unwrap();
    assert_eq!(hop1.entities.len(), 2);
    let hop2 = store
        .neighborhood(&pot_a, &Walk::new("service:web", 2, "both", &[], 50, t1))
        .unwrap();
    assert_eq!(hop2.entities.len(), 3);

    // A key that no store can hold finds nothing, and is no failure.
    for key in [String::new(), "x".repeat(4096)] {
        let filter = ClaimQueryFilter {
            pot_id: pot_a.as_str().to_owned(),
            subject_keys: vec![key.clone()],
            ..Default::default()
        };
        assert!(store.find_claims(&filter).unwrap().is_empty());
        let walk = Walk::new(&key, 1, "both", &[], 50, t1);
        assert_eq!(
            store.neighborhood(&pot_a, &walk).unwrap(),
            GraphSlice::default()
        );
        let keys = [EntityKey(key)];
        assert!(store.entity_labels(&pot_a, &keys).unwrap().is_empty());
        let properties = store.entity_properties_many(&pot_a, &keys).unwrap();
        assert!(properties.is_empty());
    }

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
        let (nodes, edges, truncated) = shown(store.neighborhood(&pot, &walk).unwrap());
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
        let (nodes, edges, truncated) = shown(store.overview(&pot, &view).unwrap());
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

/// Verify `JournalRestore.tla`: commit history, preview, stale-HEAD refusal, and revert.
pub fn verify_journal_restore_contract<
    S: GraphMutationDoor + GraphJournal + GraphAnalytics + ClaimQuery + GraphSnapshot,
>(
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
    store.compare_and_apply(&pot, rev_now, &p3, None).unwrap();
    assert!(matches!(
        store.apply_restore_preview(&pot, &preview_rb.preview_id),
        Err(StoreError::PreviewStale { .. })
    ));

    // A rollback over a commit that closed a claim, changed an entity and added
    // records gives back exactly the pot of the target, also in its indexes.
    let open = ClaimQueryFilter {
        pot_id: pot.0.clone(),
        predicates: vec!["OWNED_BY".into()],
        ..Default::default()
    };
    let exported = store.export_snapshot(&pot).unwrap();
    let open_claims = store.find_claims(&open).unwrap();
    let target = store.list_commits(&pot, 1).unwrap()[0].commit_id.clone();
    let closed_at = UtcMicros::from_secs(1_700_000_400);
    let mut closing = sample_batch("ledger", "payments", closed_at);
    closing.entity_upserts.push(EntityUpsert {
        entity_key: "service:search".into(),
        labels: vec![],
        properties: BTreeMap::from([("name".to_owned(), serde_json::json!("renamed"))]),
    });
    closing
        .invalidations
        .push(potpie_core::mutations::InvalidationOp {
            target_entity_key: None,
            target_edge: Some((
                "OWNED_BY".into(),
                "service:search".into(),
                "team:infra".into(),
            )),
            reason: "moved".into(),
            superseded_by_key: None,
            valid_to: closed_at,
            replacement_claim_key: None,
            target_claim_keys: vec![],
            target_claim_record_ids: vec![],
        });
    for (id, batch) in [
        ("jm-4", closing),
        ("jm-5", sample_batch("mail", "infra", closed_at)),
    ] {
        let revision = store.current_version(&pot).unwrap();
        let write = PreparedMutation::from_batch(Some(MutationId::from(id)), batch);
        store
            .compare_and_apply(&pot, revision, &write, None)
            .unwrap();
    }
    assert_ne!(store.find_claims(&open).unwrap(), open_claims);
    let preview = store
        .create_restore_preview(&pot, &target, RestoreMode::Rollback)
        .unwrap();
    assert_eq!(preview.plan.selected_commit_ids.len(), 2);
    store
        .apply_restore_preview(&pot, &preview.preview_id)
        .unwrap();
    assert_eq!(store.export_snapshot(&pot).unwrap(), exported);
    assert_eq!(store.find_claims(&open).unwrap(), open_claims);
}

/// Verify pre-filtered `RoaringBitmap` vector search contract + `embedder_id` guard.
pub fn verify_vector_index_contract<V: VectorIndex>(index: &V) {
    let pot = PotId::from("pot-vec");
    index
        .check_or_bind_embedder(&pot, "test:embedder:3", 3)
        .unwrap();
    assert_eq!(
        index.bound_embedder(&pot).unwrap(),
        Some(("test:embedder:3".to_string(), 3))
    );
    // Incompatible embedder must be refused rather than silently mixing vector spaces.
    assert!(matches!(
        index.check_or_bind_embedder(&pot, "other:embedder:3", 3),
        Err(StoreError::EmbedderMismatch { .. })
    ));

    index.upsert(&pot, 1, &[1.0, 0.0, 0.0]).unwrap();
    index.upsert(&pot, 2, &[0.8, 0.6, 0.0]).unwrap();
    index.upsert(&pot, 3, &[0.0, 1.0, 0.0]).unwrap();

    let mut mask = RoaringBitmap::new();
    mask.insert(2);
    mask.insert(3);

    // Even though id=1 is an exact match for [1, 0, 0], the bitmap excludes it.
    let hits = index
        .search_filtered(&pot, &[1.0, 0.0, 0.0], &mask, 5)
        .unwrap();
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0].0, 2);
    assert!((hits[0].1 - 0.8).abs() < 1e-4);
    assert_eq!(hits[1].0, 3);
    assert!(hits[1].1.abs() < 1e-4);

    // Empty mask returns empty without error.
    let empty = RoaringBitmap::new();
    assert!(index
        .search_filtered(&pot, &[1.0, 0.0, 0.0], &empty, 5)
        .unwrap()
        .is_empty());

    // Removal takes effect immediately.
    index.remove(&pot, 2).unwrap();
    let after_rm = index
        .search_filtered(&pot, &[1.0, 0.0, 0.0], &mask, 5)
        .unwrap();
    assert_eq!(after_rm.len(), 1);
    assert_eq!(after_rm[0].0, 3);

    // Explicit clear allows rebinding to a new embedder.
    index.clear_pot(&pot).unwrap();
    assert_eq!(index.bound_embedder(&pot).unwrap(), None);
    index
        .check_or_bind_embedder(&pot, "other:embedder:3", 3)
        .unwrap();
}

/// Verify that `InboxStore` stores items whole, filters and orders them, and
/// changes each one by the rules INB-1 to INB-4.
pub fn verify_inbox_store_contract<I: crate::InboxStore>(store: &I) {
    use crate::{InboxChange, InboxFilter, InboxItem, InboxRefusal, InboxStatus, InboxStep};

    let pot = PotId::from("pot-inbox");
    let at = |secs| UtcMicros::from_secs(1_700_000_000 + secs);
    let item = |id: &str, created: i64| InboxItem {
        item_id: id.to_owned(),
        pot_id: pot.clone(),
        status: InboxStatus::Pending,
        summary: format!("summary of {id}"),
        details: Some("Verify the timeout policy".to_owned()),
        evidence: vec!["github:pr:848".to_owned()],
        source_refs: vec![format!("ref:{id}")],
        suspected_subgraphs: vec!["architecture".to_owned()],
        created_by: [("actor".to_owned(), serde_json::json!({"tags": ["x", 1.5]}))]
            .into_iter()
            .collect(),
        created_at: at(created),
        claimed_by: None,
        claimed_at: None,
        claim_expires_at: None,
        closed_by: None,
        closed_at: None,
        linked_plan_id: None,
        linked_mutation_id: None,
        rejection_reason: None,
    };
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

/// Verify `ResourceStore` + `ResourceIndex` hybrid BM25 + semantic retrieval,
/// identifier preservation (`ERR_QUOTA_EXCEEDED`), FTS5 hostile query safety, and removal.
pub fn verify_resource_store_and_index_contract<
    R: crate::ResourceStore + crate::ResourceIndex,
    E: crate::Embedder,
>(
    store: &R,
    embedder: &E,
) {
    use crate::{ResourceChunk, ResourceDocument};

    let pot = PotId::from("pot-res");
    let other_pot = PotId::from("pot-res-other");
    let t0 = UtcMicros::from_secs(1_700_000_000);

    let summary = store
        .import_resource(
            ResourceDocument {
                pot_id: pot.clone(),
                slug: "rfc-rate-limits".to_string(),
                title: "API Rate Limit RFC".to_string(),
                source_kind: "markdown".to_string(),
                source_ref: Some("docs/rfc-rate-limits.md".to_string()),
                imported_at: t0,
                chunks: vec![
                    ResourceChunk {
                        chunk_id: "c-1".to_string(),
                        heading: Some("Error Codes".to_string()),
                        body: "When callers exhaust the token bucket the gateway returns ERR_QUOTA_EXCEEDED with HTTP 429.".to_string(),
                        ordinal: 0,
                    },
                    ResourceChunk {
                        chunk_id: "c-2".to_string(),
                        heading: Some("Retry Budget".to_string()),
                        body: "Clients should use exponential backoff with jitter capped at 30 seconds.".to_string(),
                        ordinal: 1,
                    },
                ],
            },
            Some(embedder),
        )
        .unwrap();
    assert_eq!(summary.chunk_count, 2);

    // Get & list.
    let loaded = store
        .get_resource(&pot, "rfc-rate-limits")
        .unwrap()
        .unwrap();
    assert_eq!(loaded.chunks.len(), 2);
    assert_eq!(store.list_resources(&pot).unwrap().len(), 1);
    assert!(store.list_resources(&other_pot).unwrap().is_empty());

    // Exact underscored identifier search finds c-1 even with hostile FTS5 punctuation!
    let hits = store
        .search_resources(
            &pot,
            r#"ERR_QUOTA_EXCEEDED "unclosed:foo* NOT NEAR"#,
            Some(embedder),
            5,
        )
        .unwrap();
    assert!(!hits.is_empty());
    assert_eq!(hits[0].chunk_id, "c-1");

    // Pot isolation: other_pot sees zero hits.
    assert!(store
        .search_resources(&other_pot, "ERR_QUOTA_EXCEEDED", Some(embedder), 5)
        .unwrap()
        .is_empty());

    // Status + rebuild.
    let status = store.rebuild_resource_index(&pot, Some(embedder)).unwrap();
    assert_eq!(status.document_count, 1);
    assert_eq!(status.chunk_count, 2);
    assert!(status.indexed_windows >= 2);
    assert_eq!(status.pending_windows, 0);

    // Removal removes document and index entries.
    assert!(store.remove_resource(&pot, "rfc-rate-limits").unwrap());
    assert!(!store.remove_resource(&pot, "rfc-rate-limits").unwrap());
    assert!(store
        .search_resources(&pot, "ERR_QUOTA_EXCEEDED", Some(embedder), 5)
        .unwrap()
        .is_empty());
}
