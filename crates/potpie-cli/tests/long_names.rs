//! MUT-9 and PLN-11 on the local stores, where a name is a key of LMDB and has
//! at most 511 bytes.

use potpie_cli::runtime::local::open_stores;
use potpie_core::claims::UtcMicros;
use potpie_core::mutations::{batch_fingerprint, EntityUpsert, MutationBatch, MutationRisk};
use potpie_core::ontology::EntityLabel;
use potpie_core::protocol::{decode_payload, BoundaryError, Operation};
use potpie_engine::embed::ConfigurableEmbedder;
use potpie_engine::{Engine, ScopedPot, Stores};
use potpie_store::{
    Fingerprint, LocalStoreOptions, MutationId, PlanId, PlanRecord, PlanStatus, ProvenanceContext,
    Revision,
};
use serde_json::{json, Value};

fn stores(home: &tempfile::TempDir) -> Stores {
    let embedder = ConfigurableEmbedder::local_hash();
    open_stores(home.path(), LocalStoreOptions::default(), Some(embedder)).unwrap()
}

fn pot(home: &tempfile::TempDir) -> ScopedPot {
    Engine::new(stores(home)).pot("pot".into(), "test")
}

fn ask(pot: &ScopedPot, operation: &str, payload: Value) -> Result<Value, BoundaryError> {
    let operation = Operation::from_name(operation).unwrap();
    let payload = decode_payload(operation, &payload.to_string()).unwrap();
    pot.execute(payload)
        .map(|answer| serde_json::to_value(answer).unwrap())
}

/// A name of exactly `bytes` bytes.
fn name(prefix: &str, bytes: usize) -> String {
    format!("{prefix}{}", "x".repeat(bytes - prefix.len()))
}

#[test]
fn a_long_name_is_refused_or_stored_but_never_unknown() {
    let home = tempfile::tempdir().unwrap();
    let pot = pot(&home);
    let write = |field: &str, value: String| {
        let mut operation = json!({
            "op": "assert_claim", "subject": "service:web", "predicate": "OWNED_BY",
            "object": "team:a", "truth": "user_decision", "description": "a owns it",
        });
        operation[field] = value.into();
        let mutation = json!({ "operations": [operation] });
        let request = json!({ "mutation": mutation, "approved_by": "me" });
        let plan = ask(&pot, "propose", request).unwrap();
        if plan["ok"] == true {
            let commit = json!({ "plan_id": plan["plan_id"] });
            assert_eq!(ask(&pot, "commit", commit).unwrap()["ok"], true);
        }
        plan
    };
    for (field, prefix) in [
        ("subject", "service:"),
        ("object", "team:"),
        ("environment", ""),
        ("subgraph", ""),
    ] {
        let longest = write(field, name(prefix, 511));
        assert_eq!(longest["ok"], true, "{field}: {longest}");
        let refused = write(field, name(prefix, 512));
        assert_eq!(refused["ok"], false, "{field}");
        assert_eq!(refused["issues"][0]["code"], "name_too_long", "{refused}");
    }
}

/// REC-5.
#[test]
fn a_record_with_a_long_summary_is_saved() {
    let home = tempfile::tempdir().unwrap();
    let pot = pot(&home);
    let reason = "it needs no server and ".repeat(30);
    let record = |end: &str| {
        let record = json!({
            "record_type": "decision",
            "summary": format!("Use LMDB for the graph store because {reason}{end}"),
            "details": { "rationale": "It was twice as fast", "affects_refs": [reason] },
        });
        ask(&pot, "record", record).unwrap()
    };
    assert_eq!(record("it is fast")["status"], "recorded");
    assert_eq!(record("it is fast")["status"], "duplicate");
    // Only the end differs, and it is still another decision.
    assert_eq!(record("it is small")["status"], "recorded");
    let status = ask(&pot, "data_plane_status", json!({})).unwrap();
    assert_eq!(status["counts"]["claims"], 4, "{status}");
}

/// A plan of an earlier release can hold a name that the store cannot take.
/// Its commit says so, and does not leave it started for ever.
#[test]
fn a_plan_that_the_store_refuses_ends() {
    let home = tempfile::tempdir().unwrap();
    let stores = stores(&home);
    let change = MutationBatch {
        entity_upserts: vec![EntityUpsert {
            entity_key: name("service:", 600),
            labels: vec![EntityLabel::Service],
            properties: Default::default(),
        }],
        ..Default::default()
    };
    let plan = PlanRecord {
        plan_id: PlanId("mutation-plan:old".into()),
        pot_id: "pot".into(),
        mutation_id: MutationId("m-old".into()),
        idempotency_key: Some("k".into()),
        reserves_idempotency: true,
        request_fingerprint: Fingerprint("request".into()),
        batch_fingerprint: Fingerprint(batch_fingerprint(&change)),
        status: PlanStatus::Committing,
        risk: MutationRisk::Low,
        approval: None,
        expected_revision: Revision(0),
        committed_revision: None,
        provenance: ProvenanceContext::default(),
        created_at: UtcMicros(1),
        expires_at: UtcMicros(2),
        updated_at: UtcMicros(1),
    };
    stores.plans.add(&plan, &change).unwrap();
    let plans = stores.plans.clone();
    let pot = Engine::new(stores).pot("pot".into(), "test");

    let commit = || ask(&pot, "commit", json!({ "plan_id": "mutation-plan:old" }));
    let refused = commit().unwrap_err();
    assert_eq!(refused.code, "validation_error", "{refused:?}");
    assert_eq!(refused.details["plan_id"], "mutation-plan:old");
    let owner = plans.owner_of(&"pot".into(), "k").unwrap().unwrap();
    assert!(owner.status.has_failed(), "the key is not free: {owner:?}");
    assert_eq!(commit().unwrap()["status"], "conflict");
}
