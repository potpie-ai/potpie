//! PLN-1, PLN-3, PLN-5 and PLN-7 on the files of a home, across restarts.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use potpie_cli::runtime::config::LocalPotCatalog;
use potpie_cli::runtime::endpoint::{
    CompatibilityPolicy, HostIdentity, OperationEndpoint, ShutdownSignal,
};
use potpie_cli::runtime::local::open_stores;
use potpie_core::protocol::{decode_payload, Operation, PROTOCOL_VERSION};
use potpie_engine::Engine;
use potpie_store::{LocalStoreOptions, PotId};
use serde_json::{json, Value};

const TOKEN: &str = "a-token-of-at-least-thirty-two-bytes";

fn open(home: &Path) -> Engine {
    Engine::new(open_stores(home, LocalStoreOptions::default(), None).unwrap())
}

fn direct(engine: &Engine, pot: &PotId, operation: &str, payload: &Value) -> Value {
    let operation = Operation::from_name(operation).unwrap();
    let payload = decode_payload(operation, &payload.to_string()).unwrap();
    let answer = engine.pot(pot.clone(), "agent").execute(payload).unwrap();
    serde_json::to_value(answer).unwrap()
}

/// Asks as a client of the daemon does.
async fn request(engine: &Engine, home: &Path, operation: &str, payload: &Value) -> Value {
    let identity = HostIdentity {
        host_id: "host".to_owned(),
        pid: 1,
        version: None,
        build: None,
        backend_profile: "lmdb".to_owned(),
        ui_url: "none".to_owned(),
    };
    let endpoint = OperationEndpoint::new(
        engine.clone(),
        LocalPotCatalog::new(home),
        identity,
        TOKEN,
        CompatibilityPolicy::Stateless,
        Arc::new(ShutdownSignal::new()),
    );
    let body = json!({
        "protocol_version": PROTOCOL_VERSION,
        "request_id": "r-1",
        "operation": operation,
        "selector": { "kind": "active", "value": null },
        "payload": payload,
        "destructive_intent": null,
        "compatibility_ticket": null,
    });
    let headers = BTreeMap::from([("authorization".to_owned(), format!("Bearer {TOKEN}"))]);
    let answer = endpoint.handle(body.to_string().as_bytes(), &headers).await;
    let answer = answer.json_value().unwrap()["outcome"].take();
    assert_eq!(answer["ok"], true, "{answer}");
    answer["value"].clone()
}

fn uses(object: &str, key: &str) -> Value {
    json!({ "mutation": {
        "op": "link_entities", "subject": "service:web", "predicate": "DEPENDS_ON",
        "object": object, "description": format!("web calls {object}"),
        "idempotency_key": key,
    } })
}

#[tokio::test]
async fn a_plan_survives_restarts_and_a_lost_answer() {
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path();
    let (pot, _) = LocalPotCatalog::new(home).create("default", true).unwrap();
    let pot = PotId(pot.pot_id);

    let engine = open(home);
    let plan = direct(&engine, &pot, "propose", &uses("service:a", "a"));
    let stale = direct(&engine, &pot, "propose", &uses("service:b", "b"));
    drop(engine);

    let engine = open(home);
    let commit = json!({ "plan_id": plan["plan_id"] });
    let first = direct(&engine, &pot, "commit", &commit);
    assert_eq!(first["status"], "committed", "{first}");
    // Its caller never sees that answer, and someone else moves the pot on.
    direct(&engine, &pot, "mutate", &uses("service:c", "c"));
    drop(engine);

    let engine = open(home);
    let retry = request(&engine, home, "commit", &commit).await;
    for field in ["ok", "mutation_id", "execution", "claim_keys", "diff"] {
        assert_eq!(retry[field], first[field], "{field}");
    }
    let resent = request(&engine, home, "mutate", &uses("service:a", "a")).await;
    assert_eq!(resent["mutation_id"], first["mutation_id"]);
    let commits = request(&engine, home, "commits", &json!({})).await;
    let commits = commits["document"]["headers"].as_array().unwrap().len();
    assert_eq!(commits, 2);

    let late = json!({ "plan_id": stale["plan_id"] });
    let late = request(&engine, home, "commit", &late).await;
    assert_eq!(
        (&late["ok"], &late["status"]),
        (&json!(false), &json!("conflict"))
    );
    let other = request(&engine, home, "mutate", &uses("service:x", "a")).await;
    assert_eq!(other["issues"][0]["code"], "idempotency_key_reused");
    let status = request(&engine, home, "data_plane_status", &json!({})).await;
    assert_eq!(status["counts"]["claims"], 2);
}
