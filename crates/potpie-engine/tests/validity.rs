//! Which claims hold today, and which can still be ended (`CLM-9`).

use std::sync::Arc;

use potpie_core::protocol::{decode_payload, Operation};
use potpie_engine::{Engine, ScopedPot, Stores};
use potpie_store::memory::{MemoryGraphStore, MemoryPlanStore};
use potpie_store::HashEmbedder;
use serde_json::{json, Value};

const LATER: &str = "2099-01-01T00:00:00Z";

fn pot() -> ScopedPot {
    let engine = Engine::new(Stores {
        graph: Arc::new(MemoryGraphStore::new()),
        plans: Arc::new(MemoryPlanStore::new()),
        embedder: Some(Arc::new(HashEmbedder::default())),
        inbox: None,
        resources: None,
        profile: "memory",
    });
    engine.pot("pot".into(), "test")
}

fn ask(pot: &ScopedPot, operation: &str, payload: Value) -> Value {
    let operation = Operation::from_name(operation).unwrap();
    let payload = decode_payload(operation, &payload.to_string()).unwrap();
    serde_json::to_value(pot.execute(payload).unwrap()).unwrap()
}

/// Proposes one operation and commits it with an approval.
fn write(pot: &ScopedPot, operation: Value) {
    let mutation = json!({ "operations": [operation] });
    let plan = ask(pot, "propose", json!({ "mutation": mutation }));
    assert_eq!(plan["ok"], true, "{plan}");
    let commit = json!({ "plan_id": plan["plan_id"], "approved_by": "me" });
    let written = ask(pot, "commit", commit);
    assert_eq!(written["ok"], true, "{written}");
}

/// An operation on the claim that team b owns the service, with one more field.
fn owner(op: &str, field: &str, value: &str) -> Value {
    let mut operation = json!({ "op": op, "subject": "service:web", "predicate": "OWNED_BY",
        "object": "team:b", "truth": "user_decision", "description": "b owns web" });
    operation[field] = json!(value);
    operation
}

/// How many claims a search finds. An inspection of the service shows as many.
fn found(pot: &ScopedPot) -> usize {
    let query = json!({ "query": "owns web", "include": ["raw_graph"] });
    let items = ask(pot, "search", query)["items"].as_array().unwrap().len();
    let inspected = ask(pot, "inspect", json!({ "entity_key": "service:web" }));
    assert_eq!(inspected["edges"].as_array().unwrap().len(), items);
    items
}

#[test]
fn a_claim_with_a_future_end_holds_until_then() {
    let pot = pot();
    write(&pot, owner("assert_claim", "valid_until", LATER));
    assert_eq!(found(&pot), 1);
    let then = json!({ "task": "owns web", "include": ["raw_graph"], "as_of": LATER });
    assert_eq!(ask(&pot, "resolve", then)["items"], json!([]));
}

#[test]
fn a_claim_with_a_future_end_can_be_retracted() {
    let pot = pot();
    write(&pot, owner("assert_claim", "valid_until", LATER));
    write(&pot, owner("retract_claim", "reason", "no longer"));
    assert_eq!(found(&pot), 0);
}

#[test]
fn a_claim_with_a_future_start_does_not_hold_yet() {
    let pot = pot();
    write(&pot, owner("assert_claim", "valid_from", LATER));
    assert_eq!(found(&pot), 0);
    let then = json!({ "task": "owns web", "include": ["raw_graph"], "as_of": LATER });
    assert_eq!(
        ask(&pot, "resolve", then)["items"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
}
