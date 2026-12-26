//! PLN-7: a request that is sent again is written again if a reset or a restore
//! took back what it wrote, and only then.

use std::sync::Arc;

use potpie_core::protocol::{decode_payload, Operation};
use potpie_engine::{Engine, ScopedPot, Stores};
use potpie_store::memory::{MemoryGraphStore, MemoryPlanStore};
use potpie_store::LocalStoreOptions;
use potpie_store_local::LmdbStore;
use serde_json::{json, Value};

/// Runs `test` on the stores in memory and on LMDB.
fn on_each_store(test: impl Fn(&ScopedPot)) {
    let stores = |graph, plans, profile| Stores {
        graph,
        plans,
        embedder: None,
        inbox: None,
        resources: None,
        profile,
    };
    let memory = stores(
        Arc::new(MemoryGraphStore::new()),
        Arc::new(MemoryPlanStore::new()),
        "memory",
    );
    test(&Engine::new(memory).pot("pot".into(), "test"));

    let dir = tempfile::tempdir().unwrap();
    let store = LmdbStore::open(dir.path(), LocalStoreOptions::default()).unwrap();
    let store = Arc::new(store);
    let lmdb = stores(store.clone(), store, "lmdb");
    test(&Engine::new(lmdb).pot("pot".into(), "test"));
}

fn ask(pot: &ScopedPot, operation: &str, payload: Value) -> Value {
    let operation = Operation::from_name(operation).unwrap();
    let payload = decode_payload(operation, &payload.to_string()).unwrap();
    serde_json::to_value(pot.execute(payload).unwrap()).unwrap()
}

fn rule(text: &str) -> Value {
    json!({
        "record_type": "preference", "summary": text, "source_refs": ["pr-7"],
        "details": { "policy_kind": "tooling", "prescription": text },
    })
}

fn claims(pot: &ScopedPot) -> i64 {
    let status = ask(pot, "data_plane_status", json!({}));
    status["counts"]["claims"].as_i64().unwrap()
}

fn head(pot: &ScopedPot) -> String {
    let status = ask(pot, "journal_status", json!({}));
    let head = status["document"]["state"]["head"].as_str();
    head.unwrap().to_owned()
}

fn restore(pot: &ScopedPot, preview: &str, commit_field: &str, commit: &str) {
    let mut request = json!({ "expected_head": head(pot) });
    request[commit_field] = json!(commit);
    let preview = ask(pot, preview, request);
    let preview_id = &preview["document"]["preview"]["preview_id"];
    ask(pot, "apply_preview", json!({ "preview_id": preview_id }));
}

fn roll_back_to(pot: &ScopedPot, commit: &str) {
    restore(pot, "rollback_preview", "target_commit_id", commit);
}

fn revert_last(pot: &ScopedPot) {
    restore(pot, "revert_preview", "commit_id", &head(pot));
}

#[test]
fn a_record_can_be_saved_again_after_a_reset() {
    on_each_store(|pot| {
        let first = ask(pot, "record", rule("use uv"));
        assert_eq!(first["status"], "recorded", "{first}");
        assert_eq!(ask(pot, "record", rule("use uv"))["status"], "duplicate");
        let written = claims(pot);
        assert!(written > 0);

        ask(pot, "reset_context", json!({}));
        assert_eq!(claims(pot), 0);

        let again = ask(pot, "record", rule("use uv"));
        assert_eq!(again["status"], "recorded", "{again}");
        assert_eq!(claims(pot), written);
        assert_eq!(ask(pot, "record", rule("use uv"))["status"], "duplicate");
    });
}

#[test]
fn a_record_can_be_saved_again_after_its_commit_was_undone() {
    on_each_store(|pot| {
        // Something to roll back to.
        assert_eq!(ask(pot, "record", rule("use ruff"))["status"], "recorded");
        let (before, target) = (claims(pot), head(pot));
        assert_eq!(ask(pot, "record", rule("use uv"))["status"], "recorded");
        roll_back_to(pot, &target);
        assert_eq!(claims(pot), before);

        let again = ask(pot, "record", rule("use uv"));
        assert_eq!(again["status"], "recorded", "{again}");
        assert!(claims(pot) > before, "the record is not in the pot");
        // The rollback left this one alone.
        assert_eq!(ask(pot, "record", rule("use ruff"))["status"], "duplicate");
    });
}

fn uses(op: &str, key: &str) -> Value {
    json!({ "idempotency_key": key, "operations": [{
        "op": op, "subject": "service:web", "predicate": "DEPENDS_ON", "object": "service:a",
        "description": "web calls a", "reason": "asked",
    }] })
}

/// Proposes a change and commits its plan with an approval.
fn write(pot: &ScopedPot, mutation: Value) -> Value {
    let plan = ask(pot, "propose", json!({ "mutation": mutation }));
    assert_eq!(plan["ok"], true, "{plan}");
    let commit = json!({ "plan_id": plan["plan_id"], "approved_by": "me" });
    let landed = ask(pot, "commit", commit);
    assert_eq!(landed["status"], "committed", "{landed}");
    landed
}

#[test]
fn a_key_is_free_again_after_a_reset() {
    on_each_store(|pot| {
        let request = json!({ "mutation": uses("link_entities", "k") });
        let mutate = || ask(pot, "mutate", request.clone());
        let propose = || ask(pot, "propose", request.clone());
        let first = mutate();
        assert_eq!(first["status"], "applied", "{first}");
        assert_eq!(propose()["plan_id"], first["plan_id"]);
        ask(pot, "reset_context", json!({}));

        // The plan itself says so too, and it is never written twice.
        let plan = json!({ "plan_id": first["plan_id"] });
        for operation in ["commit_status", "commit", "commit_status"] {
            let answer = ask(pot, operation, plan.clone());
            let found = (&answer["ok"], &answer["status"]);
            assert_eq!(found, (&json!(false), &json!("undone")), "{answer}");
        }
        assert_eq!(claims(pot), 0);

        let next = propose();
        assert_eq!(next["status"], "validated", "{next}");
        assert_ne!(next["plan_id"], first["plan_id"]);
        assert_eq!(mutate()["plan_id"], next["plan_id"]);
        assert_eq!(claims(pot), 1);
    });
}

/// A retraction makes no record that could be missing.
#[test]
fn a_retraction_can_be_sent_again_after_its_commit_was_undone() {
    on_each_store(|pot| {
        let ended = || ask(pot, "data_plane_status", json!({}))["counts"]["invalidated"].clone();
        let retract = || write(pot, uses("retract_claim", "r"));
        write(pot, uses("link_entities", "a"));
        let first = retract();
        assert_eq!(ended(), 1);
        revert_last(pot);
        assert_eq!(ended(), 0);
        // A revert of the revert brings the retraction back.
        revert_last(pot);
        assert_eq!(ended(), 1);
        assert_eq!(retract()["plan_id"], first["plan_id"]);

        revert_last(pot);
        assert_eq!(ended(), 0);
        assert_ne!(retract()["plan_id"], first["plan_id"]);
        assert_eq!(ended(), 1);
    });
}

/// A late retry must not write over what came after it.
#[test]
fn a_request_that_a_later_write_replaced_is_not_written_again() {
    on_each_store(|pot| {
        let describe = |text: &str, key: &str| {
            let subject = json!({ "key": "service:web", "properties": { "tier": text } });
            let operation = json!({ "op": "upsert_entity", "subject": subject });
            write(
                pot,
                json!({ "idempotency_key": key, "operations": [operation] }),
            )
        };
        describe("one", "1");
        let second = describe("two", "2");
        describe("one", "3");
        let link = write(pot, uses("link_entities", "a"));
        write(pot, uses("retract_claim", "r"));
        // A restore of something else changes nothing about them.
        ask(pot, "record", rule("use uv"));
        revert_last(pot);

        let last = head(pot);
        assert_eq!(describe("two", "2")["plan_id"], second["plan_id"]);
        let again = write(pot, uses("link_entities", "a"));
        assert_eq!(again["plan_id"], link["plan_id"]);
        assert_eq!(head(pot), last);
    });
}
