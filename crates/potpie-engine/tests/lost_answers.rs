//! PLN-3 and PLN-8: a store that loses its answer never makes a change land
//! twice, and never makes the engine say that a landed change failed.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::Arc;

use potpie_core::claims::{ClaimRow, UtcMicros};
use potpie_core::inspection::{Overview, Walk};
use potpie_core::journal::{
    CommitHeader, JournalState, ResourceGuard, RestorePlan, RestorePreview,
};
use potpie_core::mutations::MutationBatch;
use potpie_core::ontology::EntityLabel;
use potpie_core::protocol::{decode_payload, BoundaryError, Operation, RetryPosture};
use potpie_core::snapshot::SnapshotV2;
use potpie_engine::{Engine, ScopedPot, Stores};
use potpie_store::delta::Delta;
use potpie_store::memory::{MemoryGraphStore, MemoryPlanStore};
use potpie_store::restore::{AppliedRestore, CommitFilter, CommitPage, RestoreRequest};
use potpie_store::*;
use serde_json::{json, Value};

const WORKS: u8 = 0;
/// The next write fails, and nothing is written.
const FAILS: u8 = 1;
/// The next write lands, but its answer is lost.
const LOSES_ANSWER: u8 = 2;
/// As before, and the receipt cannot be read either.
const GOES_AWAY: u8 = 3;
/// The next write works, and the claims cannot be read after it.
const GOES_BLIND: u8 = 4;

struct Flaky {
    store: MemoryGraphStore,
    next: AtomicU8,
}

fn gone<T>() -> Result<T, StoreError> {
    Err(StoreError::Internal("connection closed".to_owned()))
}

/// Passes calls on to the real store.
macro_rules! pass {
    ($($name:ident($($arg:ident: $kind:ty),*) -> $answer:ty;)*) => {$(
        fn $name(&self, $($arg: $kind),*) -> $answer {
            self.store.$name($($arg),*)
        }
    )*};
}

impl GraphMutationDoor for Flaky {
    fn compare_and_apply(
        &self,
        pot_id: &PotId,
        expected: Revision,
        prepared: &PreparedMutation,
        provenance: Option<&ProvenanceContext>,
    ) -> Result<AppliedMutation, StoreError> {
        let fault = self.next.load(Ordering::SeqCst);
        if fault != GOES_AWAY && fault != GOES_BLIND {
            self.next.store(WORKS, Ordering::SeqCst);
        }
        if fault == FAILS {
            return gone();
        }
        let written = self
            .store
            .compare_and_apply(pot_id, expected, prepared, provenance);
        if fault == WORKS || fault == GOES_BLIND {
            return written;
        }
        written?;
        gone()
    }

    fn lookup_execution(
        &self,
        pot_id: &PotId,
        id: &MutationId,
        fingerprint: &Fingerprint,
    ) -> Result<MutationExecutionLookup, StoreError> {
        if self.next.swap(WORKS, Ordering::SeqCst) == GOES_AWAY {
            return gone();
        }
        self.store.lookup_execution(pot_id, id, fingerprint)
    }

    pass! {
        current_version(pot: &PotId) -> Result<Revision, StoreError>;
        reset_pot(pot: &PotId, id: Option<&MutationId>, by: Option<&ProvenanceContext>)
            -> Result<AppliedMutation, StoreError>;
    }
}

impl ClaimQuery for Flaky {
    fn claims_by_id(&self, reader: &Reader, ids: &[String]) -> Result<Vec<ClaimRow>, StoreError> {
        if self.next.load(Ordering::SeqCst) == GOES_BLIND {
            self.next.store(WORKS, Ordering::SeqCst);
            return gone();
        }
        self.store.claims_by_id(reader, ids)
    }

    pass! {
        find_claims(reader: &Reader, filter: &ClaimQueryFilter)
            -> Result<Vec<ClaimRow>, StoreError>;
        entity_labels(reader: &Reader, keys: &[EntityKey])
            -> Result<BTreeMap<EntityKey, Vec<EntityLabel>>, StoreError>;
        entity_properties_many(reader: &Reader, keys: &[EntityKey])
            -> Result<BTreeMap<EntityKey, BTreeMap<String, Value>>, StoreError>;
    }
}

impl ClaimIndex for Flaky {
    pass! {
        claim_index_status(pot: &PotId) -> Result<ClaimIndexStatus, StoreError>;
        embed_claims(pot: &PotId, embedder: &dyn Embedder, budget: usize)
            -> Result<(usize, usize), StoreError>;
        rebuild_claim_index(pot: &PotId) -> Result<(), StoreError>;
        find_similar_claims(reader: &Reader, filter: &ClaimQueryFilter, near: &Near<'_>)
            -> Result<Vec<(ClaimRow, Option<f32>)>, StoreError>;
        find_candidates(reader: &Reader, filter: &ClaimQueryFilter, lookup: &Lookup<'_>)
            -> Result<Candidates, StoreError>;
    }
}

impl GraphInspection for Flaky {
    pass! {
        neighborhood(reader: &Reader, walk: &Walk) -> Result<GraphSlice, StoreError>;
        overview(reader: &Reader, view: &Overview) -> Result<GraphSlice, StoreError>;
    }
}

impl GraphAnalytics for Flaky {
    pass! {
        all_labels(pot: &PotId) -> Result<Vec<(EntityKey, Vec<EntityLabel>)>, StoreError>;
        check_indexes(pot: &PotId, repair: bool) -> Result<BTreeMap<String, usize>, StoreError>;
        counts(reader: &Reader, at: UtcMicros) -> Result<GraphCounts, StoreError>;
        claim_summary(reader: &Reader) -> Result<ClaimSummary, StoreError>;
    }
}

impl GraphSnapshot for Flaky {
    pass! {
        export_snapshot(pot: &PotId) -> Result<SnapshotV2, StoreError>;
        import_snapshot(
            pot: &PotId,
            snapshot: &SnapshotV2,
            expected: Revision,
            execution: Option<(&MutationId, &Fingerprint)>,
            by: Option<&ProvenanceContext>
        ) -> Result<AppliedMutation, StoreError>;
    }
}

impl GraphJournal for Flaky {
    pass! {
        journal_status(pot: &PotId) -> Result<JournalState, StoreError>;
        is_durable() -> bool;
        disable_rollback(pot: &PotId) -> Result<JournalState, StoreError>;
        set_resource_guard(pot: &PotId, guard: Option<ResourceGuard>) -> Result<(), StoreError>;
        list_commits(pot: &PotId, filter: &CommitFilter<'_>) -> Result<CommitPage, StoreError>;
        get_commit(pot: &PotId, id: &str) -> Result<Option<(CommitHeader, Delta)>, StoreError>;
        create_restore_preview(pot: &PotId, request: &RestoreRequest<'_>)
            -> Result<(RestorePreview, RestorePlan), StoreError>;
        apply_restore_preview(
            pot: &PotId, id: &str, actor: &str, host: &str, now: UtcMicros
        ) -> Result<AppliedRestore, StoreError>;
    }
}

/// Plans that land together with their change, as in a store that keeps both.
struct Together {
    graph: Arc<Flaky>,
    store: MemoryPlanStore,
    next: AtomicU8,
    /// How many plans were added without their change.
    apart: AtomicUsize,
}

impl PlanStore for Together {
    fn add(
        &self,
        plan: &PlanRecord,
        change: &MutationBatch,
    ) -> Result<Option<PlanRecord>, StoreError> {
        self.apart.fetch_add(1, Ordering::SeqCst);
        self.store.add(plan, change)
    }

    fn add_and_apply(
        &self,
        _: &dyn GraphStore,
        plan: &PlanRecord,
        mutation: &PreparedMutation,
    ) -> Result<Option<PlanRecord>, StoreError> {
        let fault = self.next.swap(WORKS, Ordering::SeqCst);
        if fault == FAILS {
            return gone();
        }
        if let Some(owner) = self.store.add(plan, &mutation.batch)? {
            return Ok(Some(owner));
        }
        let (pot, expected) = (&plan.pot_id, plan.expected_revision);
        let applied = self
            .graph
            .compare_and_apply(pot, expected, mutation, None)?;
        let landed = plan.landed_at(applied.revision);
        assert!(self.store.compare_and_set(plan, &landed)?);
        match fault {
            LOSES_ANSWER => gone(),
            _ => Ok(Some(landed)),
        }
    }

    pass! {
        get(pot: &PotId, id: &PlanId) -> Result<Option<PlanRecord>, StoreError>;
        list(pot: &PotId) -> Result<Vec<PlanRecord>, StoreError>;
        change(pot: &PotId, id: &PlanId) -> Result<Option<MutationBatch>, StoreError>;
        owner_of(pot: &PotId, key: &str) -> Result<Option<PlanRecord>, StoreError>;
        compare_and_set(from: &PlanRecord, to: &PlanRecord) -> Result<bool, StoreError>;
    }
}

/// PLN-12: a store that fails in the one transaction leaves the answer to the
/// separate steps, which write the change if it is not there.
#[test]
fn a_write_that_fails_at_once_lands_once_in_steps() {
    for fault in [WORKS, FAILS, LOSES_ANSWER] {
        for key in [Value::Null, json!("k")] {
            let graph = Arc::new(Flaky {
                store: MemoryGraphStore::new(),
                next: AtomicU8::new(WORKS),
            });
            let plans = Arc::new(Together {
                graph: graph.clone(),
                store: MemoryPlanStore::new(),
                next: AtomicU8::new(fault),
                apart: AtomicUsize::new(0),
            });
            let pot = pot_of(graph, plans.clone());
            let mut request = uses("service:a");
            request["mutation"]["idempotency_key"] = key;
            let answer = ask(&pot, "mutate", request).unwrap();
            assert_eq!(answer["status"], "applied", "{answer}");
            assert_eq!(claims(&pot), 1);
            let apart = plans.apart.load(Ordering::SeqCst);
            assert_eq!(apart, usize::from(fault != WORKS));
            let stored = plans.list(&"pot".into()).unwrap();
            assert_eq!(stored.len(), 1);
            assert_eq!(stored[0].status, PlanStatus::Committed);
        }
    }
}

fn pot_of(graph: Arc<Flaky>, plans: Arc<dyn PlanStore>) -> ScopedPot {
    let engine = Engine::new(Stores {
        graph,
        plans,
        embedder: None,
        inbox: None,
        resources: None,
        profile: "memory",
    });
    engine.pot("pot".into(), "test")
}

fn pot() -> (Arc<Flaky>, ScopedPot) {
    let graph = Arc::new(Flaky {
        store: MemoryGraphStore::new(),
        next: AtomicU8::new(WORKS),
    });
    let pot = pot_of(graph.clone(), Arc::new(MemoryPlanStore::new()));
    (graph, pot)
}

fn ask(pot: &ScopedPot, operation: &str, payload: Value) -> Result<Value, BoundaryError> {
    let operation = Operation::from_name(operation).unwrap();
    let payload = decode_payload(operation, &payload.to_string()).unwrap();
    let answer = pot.execute(payload)?;
    Ok(serde_json::to_value(answer).unwrap())
}

fn uses(object: &str) -> Value {
    json!({ "mutation": {
        "op": "link_entities", "subject": "service:web", "predicate": "DEPENDS_ON",
        "object": object, "description": format!("web calls {object}"),
    } })
}

fn claims(pot: &ScopedPot) -> Value {
    let status = ask(pot, "data_plane_status", json!({})).unwrap();
    status["counts"]["claims"].clone()
}

#[test]
fn a_lost_answer_is_unknown_and_the_same_plan_settles_it() {
    for fault in [FAILS, GOES_AWAY] {
        let (graph, pot) = pot();
        let plan = ask(&pot, "propose", uses("service:a")).unwrap();
        let stale = ask(&pot, "propose", uses("service:b")).unwrap();
        let commit = |plan: &Value| ask(&pot, "commit", json!({ "plan_id": plan["plan_id"] }));

        graph.next.store(fault, Ordering::SeqCst);
        let unknown = commit(&plan).unwrap_err();
        assert_eq!(unknown.code, "write_outcome_unknown");
        assert_eq!(unknown.retry_posture, RetryPosture::Unknown);
        assert_eq!(unknown.details["plan_id"], plan["plan_id"]);

        if fault == GOES_AWAY {
            // Someone else moves the pot on before the caller is back.
            ask(&pot, "mutate", uses("service:c")).unwrap();
        }
        let before = claims(&pot);
        let settled = commit(&plan).unwrap();
        assert_eq!(settled["status"], "committed", "{settled}");
        assert_eq!(settled["new_subgraph_versions"]["_global"], 1);
        assert_eq!(commit(&plan).unwrap()["execution"], settled["execution"]);
        let made = i64::from(fault == FAILS);
        assert_eq!(claims(&pot), before.as_i64().unwrap() + made);
        assert_eq!(commit(&stale).unwrap()["status"], "conflict");
    }
}

#[test]
fn a_receipt_turns_a_failure_into_the_answer() {
    let (graph, pot) = pot();
    graph.next.store(LOSES_ANSWER, Ordering::SeqCst);
    let answer = ask(&pot, "mutate", uses("service:a")).unwrap();
    assert_eq!(answer["status"], "applied");
    assert_eq!(claims(&pot), 1);
}

/// VFY-4.
#[test]
fn a_check_that_cannot_run_leaves_the_commit_landed() {
    let (graph, pot) = pot();
    let plan = ask(&pot, "propose", uses("service:a")).unwrap();
    let commit = json!({ "plan_id": plan["plan_id"], "verify": true });
    graph.next.store(GOES_BLIND, Ordering::SeqCst);
    let answer = ask(&pot, "commit", commit.clone()).unwrap();
    assert_eq!(
        (
            &answer["ok"],
            &answer["status"],
            &answer["verification_state"]
        ),
        (&json!(true), &json!("committed"), &json!("deferred"))
    );
    assert_eq!(answer["verification"]["outcome"], "inconclusive");
    let again = ask(&pot, "commit", commit).unwrap();
    assert_eq!(again["verification"]["outcome"], "matching");
    assert_eq!(claims(&pot), 1);
}

/// REC-1.
#[test]
fn a_record_from_before_its_details_counted_is_not_saved_again() {
    let (_, pot) = pot();
    let note = |prescription: &str| {
        json!({
            "record_type": "preference", "summary": "use uv",
            "details": { "policy_kind": "tooling", "prescription": prescription },
        })
    };
    // The key that Potpie 2.0 gave this summary, whatever its details said.
    let mut old = note("use uv");
    old["idempotency_key"] = json!("context_record:preference:9d76a8869c1eb54967b34e18");
    let old = ask(&pot, "record", old).unwrap();
    assert_eq!(old["status"], "recorded");
    let same = ask(&pot, "record", note("use uv")).unwrap();
    assert_eq!(
        (&same["status"], &same["record_id"]),
        (&json!("duplicate"), &old["record_id"])
    );
    let other = ask(&pot, "record", note("use uv 0.9")).unwrap();
    assert_eq!(other["status"], "recorded");
    assert_ne!(other["record_id"], old["record_id"]);
}
