//! PLN-3 and PLN-8: a store that loses its answer never makes a change land
//! twice, and never makes the engine say that a landed change failed.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use potpie_core::claims::{ClaimRow, UtcMicros};
use potpie_core::inspection::{Overview, Walk};
use potpie_core::journal::{
    CommitHeader, JournalState, ResourceGuard, RestorePlan, RestorePreview,
};
use potpie_core::ontology::EntityLabel;
use potpie_core::protocol::{decode_payload, BoundaryError, Operation, RetryPosture};
use potpie_core::snapshot::SnapshotV2;
use potpie_core::visibility::{Allowed, Origin};
use potpie_engine::{Actor, Engine, ScopedPot, Stores};
use potpie_store::delta::Delta;
use potpie_store::memory::{MemoryGraphStore, MemoryPlanStore};
use potpie_store::restore::{AppliedRestore, CommitFilter, CommitPage, RestoreRequest};
use potpie_store::*;
use potpie_store_local::LmdbStore;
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
    store: Arc<dyn GraphStore>,
    next: AtomicU8,
    before_revision: Pause,
    before_write: Pause,
}

/// Stop one engine call at a store boundary while another goes through.
/// Use execute, not call: the latter would serialize the two writes.
#[derive(Default)]
struct Pause(Mutex<Option<(Sender<()>, Receiver<()>)>>);

impl Pause {
    fn here(&self) {
        let pause = self.0.lock().unwrap().take();
        if let Some((entered, resume)) = pause {
            entered.send(()).unwrap();
            resume.recv_timeout(Duration::from_secs(10)).unwrap();
        }
    }

    fn race(
        &self,
        first: impl FnOnce() -> Value + Send,
        second: impl FnOnce() -> Value,
    ) -> (Value, Value) {
        let (entered, waiting) = channel();
        let (resume, paused) = channel();
        *self.0.lock().unwrap() = Some((entered, paused));
        std::thread::scope(|scope| {
            let first = scope.spawn(first);
            waiting.recv_timeout(Duration::from_secs(10)).unwrap();
            let answer = second();
            resume.send(()).unwrap();
            (first.join().unwrap(), answer)
        })
    }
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
    fn current_version(&self, pot: &PotId) -> Result<Revision, StoreError> {
        self.before_revision.here();
        self.store.current_version(pot)
    }

    fn compare_and_apply(
        &self,
        pot_id: &PotId,
        expected: Revision,
        prepared: &PreparedMutation,
        provenance: Option<&ProvenanceContext>,
    ) -> Result<AppliedMutation, StoreError> {
        self.before_write.here();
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

fn pot() -> (Arc<Flaky>, ScopedPot) {
    let (graph, engine) = on_store(
        Arc::new(MemoryGraphStore::new()),
        Arc::new(MemoryPlanStore::new()),
        "memory",
    );
    (graph, engine.pot("pot".into(), "test"))
}

fn lmdb(dir: &tempfile::TempDir) -> (Arc<Flaky>, ScopedPot) {
    let store = Arc::new(LmdbStore::open(dir.path(), LocalStoreOptions::default()).unwrap());
    let (graph, engine) = on_store(store.clone(), store, "lmdb");
    (graph, engine.pot("pot".into(), "test"))
}

fn on_store(
    store: Arc<dyn GraphStore>,
    plans: Arc<dyn PlanStore>,
    profile: &'static str,
) -> (Arc<Flaky>, Engine) {
    let graph = Arc::new(Flaky {
        store,
        next: AtomicU8::new(WORKS),
        before_revision: Pause::default(),
        before_write: Pause::default(),
    });
    let engine = Engine::new(Stores {
        graph: graph.clone(),
        plans,
        embedder: None,
        inbox: None,
        resources: None,
        profile,
    });
    (graph, engine)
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

/// PLN-3, PLN-4: both callers reach the write of the same plan.
#[test]
fn simultaneous_commits_return_the_same_execution_on_lmdb() {
    let dir = tempfile::tempdir().unwrap();
    let (graph, pot) = lmdb(&dir);
    let plan = ask(&pot, "propose", uses("service:a")).unwrap();
    let commit = || ask(&pot, "commit", json!({ "plan_id": plan["plan_id"] })).unwrap();
    let (late, first) = graph.before_write.race(commit, commit);
    assert_eq!(first["status"], "committed");
    assert_eq!(late["status"], "committed");
    assert_eq!(first["plan_id"], plan["plan_id"]);
    assert_eq!(late["plan_id"], plan["plan_id"]);
    assert!(first["mutation_id"].is_string());
    assert_eq!(first["execution"]["version_after"], 1);
    assert_eq!(late["execution"], first["execution"]);
    assert_eq!(late["mutation_id"], first["mutation_id"]);
    assert_eq!(graph.current_version(pot.pot_id()).unwrap(), Revision(1));
    assert_eq!(claims(&pot), 1);
    let commits = ask(&pot, "commits", json!({})).unwrap();
    assert_eq!(commits["document"]["headers"].as_array().unwrap().len(), 1);
}

/// PLN-8: the graph committed, but neither the reply nor the immediate
/// receipt lookup made it back. Resolve the plan before replaying the key.
#[test]
fn a_lost_answer_on_lmdb_survives_reopen_and_keyed_replay() {
    let dir = tempfile::tempdir().unwrap();
    let mut request = uses("service:a");
    request["mutation"]["idempotency_key"] = json!("once");
    let plan = {
        let (graph, pot) = lmdb(&dir);
        graph.next.store(GOES_AWAY, Ordering::SeqCst);
        let error = ask(&pot, "mutate", request.clone()).unwrap_err();
        assert_eq!(error.code, "write_outcome_unknown");
        assert_eq!(error.retry_posture, RetryPosture::Unknown);
        assert_eq!(graph.current_version(pot.pot_id()).unwrap(), Revision(1));
        json!({ "plan_id": error.details["plan_id"] })
    };
    let (graph, pot) = lmdb(&dir);
    let status = ask(&pot, "commit_status", plan.clone()).unwrap();
    assert_eq!(status["status"], "committed");
    assert_eq!(status["execution"]["version_after"], 1);
    assert!(status["mutation_id"].is_string());
    let settled = ask(&pot, "commit", plan.clone()).unwrap();
    assert_eq!(settled["status"], "committed");
    assert_eq!(settled["execution"], status["execution"]);
    let again = ask(&pot, "mutate", request).unwrap();
    assert_eq!(again["status"], "applied");
    assert_eq!(again["plan_id"], plan["plan_id"]);
    assert_eq!(again["mutation_id"], status["mutation_id"]);
    assert_eq!(graph.current_version(pot.pot_id()).unwrap(), Revision(1));
    assert_eq!(claims(&pot), 1);
}

/// Exactly the call that got Applied, not Replayed, says "recorded".
#[test]
fn two_callers_record_the_same_key_once() {
    let dir = tempfile::tempdir().unwrap();
    let (graph, pot) = lmdb(&dir);
    let note = json!({
        "idempotency_key": "note", "record_type": "preference", "summary": "use uv",
        "details": { "policy_kind": "tooling", "prescription": "use uv" },
    });
    let record = || ask(&pot, "record", note.clone()).unwrap();
    let (late, first) = graph.before_write.race(record, record);
    assert_eq!(first["status"], "recorded");
    assert_eq!(late["status"], "duplicate");
    assert_eq!(late["mutations_applied"], 0);
    assert!(first["metadata"]["plan_id"].is_string());
    assert_eq!(late["metadata"]["plan_id"], first["metadata"]["plan_id"]);
    assert_eq!(graph.current_version(pot.pot_id()).unwrap(), Revision(1));
}

/// PLN-7: between key lookup and planning, another caller can land the
/// same change. The revision has moved, but it moved for this request.
#[test]
fn a_key_reserved_after_lookup_still_answers_a_stale_request() {
    let dir = tempfile::tempdir().unwrap();
    for (graph, pot) in [lmdb(&dir), pot()] {
        let mut request = uses("service:a");
        request["mutation"]["idempotency_key"] = json!("once");
        request["mutation"]["expected_subgraph_versions"] = json!({"_global": 0});
        let mutate = || ask(&pot, "mutate", request.clone()).unwrap();
        let (late, first) = graph.before_revision.race(mutate, mutate);
        assert_eq!(first["status"], "applied");
        assert_eq!(late["status"], "applied", "{late}");
        assert_eq!(late["plan_id"], first["plan_id"]);
        assert_eq!(late["mutation_id"], first["mutation_id"]);
        assert_eq!(graph.current_version(pot.pot_id()).unwrap(), Revision(1));
    }
}

#[test]
fn the_second_key_lookup_still_checks_the_request() {
    let (graph, pot) = pot();
    let mut request = uses("service:a");
    request["mutation"]["idempotency_key"] = json!("once");
    request["mutation"]["expected_subgraph_versions"] = json!({"_global": 0});
    let mut different = uses("service:b");
    different["mutation"]["idempotency_key"] = json!("once");
    let (late, winner) = graph.before_revision.race(
        || ask(&pot, "mutate", request).unwrap(),
        || ask(&pot, "mutate", different).unwrap(),
    );
    assert_eq!(winner["status"], "applied");
    assert_eq!(late["status"], "rejected");
    assert_eq!(late["issues"][0]["code"], "idempotency_key_reused");
    assert!(late["plan_id"].is_null());
    assert_eq!(graph.current_version(pot.pot_id()).unwrap(), Revision(1));
}

/// The winning caller closed the only target. The late proposal must use
/// the frozen change rather than refuse because no target is open now.
#[test]
fn a_retraction_that_won_the_key_still_answers_after_it_lands() {
    let dir = tempfile::tempdir().unwrap();
    for (graph, pot) in [lmdb(&dir), pot()] {
        let mut link = uses("service:a");
        link["mutation"]["valid_from"] = json!("2020-01-01T00:00:00Z");
        let made = ask(&pot, "mutate", link).unwrap();
        assert_eq!(made["status"], "applied");
        let mut request = uses("service:a");
        request["mutation"]["op"] = json!("retract_claim");
        request["mutation"]["valid_until"] = json!("2021-01-01T00:00:00Z");
        request["mutation"]["idempotency_key"] = json!("retract");
        let propose = || ask(&pot, "propose", request.clone()).unwrap();
        let (late, first) = graph.before_revision.race(propose, || {
            let plan = propose();
            let commit = json!({ "plan_id": plan["plan_id"], "approved_by": "me" });
            ask(&pot, "commit", commit).unwrap()
        });
        assert_eq!(first["status"], "committed");
        assert_eq!(late["status"], "committed", "{late}");
        assert_eq!(late["plan_id"], first["plan_id"]);
        assert_eq!(late["diff"], first["diff"]);
        assert_eq!(late["rejected_operations"], json!([]));
        assert_eq!(late["issues"].as_array().unwrap().len(), 1);
        assert_eq!(late["issues"][0]["code"], "missing_reason");
        assert_eq!(graph.current_version(pot.pot_id()).unwrap(), Revision(2));
    }
}

/// VIS-6 and PLN-9 also cover the owner returned by a competing add.
#[test]
fn a_key_cannot_commit_or_disclose_a_hidden_plan() {
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(LmdbStore::open(dir.path(), LocalStoreOptions::default()).unwrap());
    let (graph, engine) = on_store(store.clone(), store, "lmdb");
    let hidden = engine.pot(
        "pot".into(),
        Actor {
            id: "hidden".to_owned(),
            origin: Some(Origin::new(Some(2), None).unwrap()),
        },
    );
    let restricted = engine
        .pot("pot".into(), "test")
        .only(Allowed::only(vec![1], &[]).unwrap());
    let mut request = uses("service:a");
    request["mutation"]["idempotency_key"] = json!("once");
    let (late, owner) = graph.before_revision.race(
        || ask(&restricted, "mutate", request.clone()).unwrap(),
        || ask(&hidden, "propose", request.clone()).unwrap(),
    );
    assert_eq!(owner["status"], "validated");
    let again = ask(&restricted, "propose", request).unwrap();
    for answer in [late, again] {
        assert_eq!(answer["ok"], false, "{answer}");
        assert_eq!(answer["issues"][0]["code"], "scope_restricted");
        assert_ne!(answer["plan_id"], owner["plan_id"]);
        assert_eq!(answer["claim_keys"], json!([]));
    }
    assert_eq!(graph.current_version(hidden.pot_id()).unwrap(), Revision(0));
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
