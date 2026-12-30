//! Nudges, the check of a commit, repairs and snapshots (`NDG`, `VFY`, `FIX` and
//! `SNP`).

use std::sync::Arc;

use potpie_core::ontology::EntityLabel;
use potpie_core::protocol::{decode_payload, Operation};
use potpie_core::snapshot::SnapshotV2;
use potpie_engine::{Engine, ScopedPot, Stores};
use potpie_store::memory::{MemoryGraphStore, MemoryPlanStore};
use potpie_store::HashEmbedder;
use potpie_store::{EntityKey, GraphEntity, GraphSnapshot, LocalStoreOptions, PotId, Revision};
use potpie_store_local::adopt::WholePot;
use potpie_store_local::LmdbStore;
use serde_json::{json, Value};

fn engine_with(graph: MemoryGraphStore) -> Engine {
    Engine::new(Stores {
        graph: Arc::new(graph),
        plans: Arc::new(MemoryPlanStore::new()),
        embedder: Some(Arc::new(HashEmbedder::default())),
        inbox: None,
        resources: None,
        profile: "memory",
    })
}

fn pot_with(graph: MemoryGraphStore) -> ScopedPot {
    engine_with(graph).pot("pot".into(), "test")
}

fn ask(pot: &ScopedPot, operation: &str, payload: Value) -> Value {
    let operation = Operation::from_name(operation).unwrap();
    let payload = decode_payload(operation, &payload.to_string()).unwrap();
    serde_json::to_value(pot.execute(payload).unwrap()).unwrap()
}

fn rule(pot: &ScopedPot, text: &str) {
    let record = json!({
        "record_type": "preference", "summary": text, "source_refs": ["pr-7"],
        "details": { "policy_kind": "tooling", "prescription": text },
    });
    assert_eq!(ask(pot, "record", record)["accepted"], true);
}

fn owner(team: &str) -> Value {
    json!({ "op": "assert_claim", "subject": "service:web", "predicate": "OWNED_BY",
        "object": format!("team:{team}"), "truth": "user_decision",
        "description": format!("{team} owns web") })
}

/// NDG-1 to NDG-4.
#[test]
fn a_nudge_tells_each_session_once() {
    let pot = pot_with(MemoryGraphStore::new());
    let nudge = |event: &str, session: &str| {
        let payload = json!({ "event": event, "session_id": session, "path": "src/a.py" });
        ask(&pot, "nudge", payload)
    };
    assert_eq!(nudge("pre-edit", "one")["silent"], true);
    rule(&pot, "use uv for packages");
    let told = nudge("pre-edit", "one");
    assert_eq!(told["silent"], false, "{told}");
    let text = told["inject_context"].as_str().unwrap();
    assert_eq!(text.matches("use uv for packages").count(), 1, "{text}");
    assert!(text.contains("src=pr-7"), "{text}");
    assert_eq!(nudge("pre_edit", "one")["silent"], true);
    assert_eq!(nudge("pre_edit", "two")["silent"], false);

    let said = nudge("stop", "one");
    assert_eq!(
        (&said["silent"], &said["views_read"]),
        (&json!(false), &json!([]))
    );
    assert!(said["instruction"].as_str().unwrap().contains("Record"));
    let unknown = nudge("lunch", "one");
    assert_eq!(
        (&unknown["ok"], &unknown["silent"]),
        (&json!(false), &json!(true))
    );
}

/// VFY-1, VFY-2 and VFY-4.
#[test]
fn a_check_tells_a_later_change_from_a_plan_that_never_landed() {
    let pot = pot_with(MemoryGraphStore::new());
    let propose = |mutation: Value| {
        let plan = ask(&pot, "propose", json!({ "mutation": mutation }));
        assert_eq!(plan["ok"], true, "{plan}");
        plan["plan_id"].as_str().unwrap().to_owned()
    };
    let check = |plan: &str| ask(&pot, "verify_commit", json!({ "plan_id": plan }));
    assert_eq!(check("mutation-plan:none")["status"], "not_committed");
    let plan = propose(owner("a"));
    let early = check(&plan);
    assert_eq!(
        (&early["ok"], &early["status"]),
        (&json!(false), &json!("not_committed"))
    );

    let commit = json!({ "plan_id": plan, "verify": true, "approved_by": "me" });
    let committed = ask(&pot, "commit", commit);
    assert_eq!(committed["verification_state"], "completed", "{committed}");
    assert_eq!(committed["verification"]["outcome"], "matching");
    assert_eq!(committed["verification"]["readback_count"], 1);

    // Another write about something else leaves it as it was.
    rule(&pot, "use uv");
    assert_eq!(check(&plan)["status"], "ok");
    // A retraction ends the claim.
    let mut retraction = owner("a");
    retraction["op"] = json!("retract_claim");
    let next = propose(retraction);
    let commit = json!({ "plan_id": next, "approved_by": "me" });
    assert_eq!(ask(&pot, "commit", commit)["ok"], true);
    let later = check(&plan);
    assert_eq!(
        (&later["ok"], &later["outcome"]),
        (&json!(true), &json!("superseded_retracted"))
    );
    assert_eq!(check(&next)["outcome"], "matching");
}

/// FIX-2 and FIX-4.
#[test]
fn a_repair_gives_entities_the_type_of_their_key() {
    let graph = MemoryGraphStore::new();
    let snapshot: SnapshotV2 = serde_json::from_value(json!({
        "format_version": "2", "pot_id": "pot", "claims": [],
        "entities": [
            { "key": "service:web", "labels": ["Team", "Service"], "properties": {} },
            { "key": "team:a", "labels": ["Team"], "properties": {} },
        ],
    }))
    .unwrap();
    let id = PotId::from("pot");
    graph
        .import_snapshot(&id, &snapshot, Revision(0), None, None)
        .unwrap();
    let pot = pot_with(graph);
    rule(&pot, "use uv");
    let repaired = ask(&pot, "repair", json!({}));
    assert_eq!(repaired["repaired"]["entity_labels"], 1, "{repaired}");
    assert_eq!(repaired["repaired"]["semantic_index"], 0);
    assert_eq!(repaired["ok"], true);
    let commits = ask(&pot, "commits", json!({}));
    assert_eq!(commits["document"]["headers"][0]["origin"], "repair");

    let again = ask(&pot, "repair", json!({ "targets": ["entity-labels"] }));
    assert_eq!(again["repaired"], json!({ "entity_labels": 0 }));
    let named = ask(&pot, "repair", json!({ "targets": ["semantic_index"] }));
    assert!(
        named["repaired"]["semantic_index"].as_i64() > Some(0),
        "{named}"
    );
    let payload = json!({ "targets": ["everything"] }).to_string();
    let payload = decode_payload(Operation::Repair, &payload).unwrap();
    assert_eq!(pot.execute(payload).unwrap_err().code, "validation_error");
}

/// SNP-2: a snapshot of one pot goes into another pot that has records of its
/// own, such as the pot of a teammate.
#[test]
fn a_snapshot_merges_into_a_pot_with_other_records() {
    let engine = engine_with(MemoryGraphStore::new());
    let mine = engine.pot("mine".into(), "test");
    let theirs = engine.pot("theirs".into(), "test");
    rule(&mine, "use uv");
    rule(&theirs, "use ruff");
    let claims = |pot: &ScopedPot| {
        let status = ask(pot, "data_plane_status", json!({}));
        status["counts"]["claims"].as_i64().unwrap()
    };
    let wanted = claims(&mine) + claims(&theirs);

    let exported = ask(&mine, "export_snapshot", json!({ "version": 2 }));
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("mine.json");
    let sibling = dir.path().join("mine.partial");
    std::fs::write(&sibling, "unrelated").unwrap();
    let file = ask(
        &mine,
        "export_snapshot",
        json!({ "version": 1, "destination": path }),
    );
    let saved: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    assert_eq!(saved, exported["payload"]);
    assert_eq!(file["claim_count"], exported["claim_count"]);
    assert_eq!(std::fs::read_to_string(sibling).unwrap(), "unrelated");

    let import = json!({ "version": 2, "payload": exported["payload"] });
    ask(&theirs, "import_snapshot", import);
    assert_eq!(claims(&theirs), wanted);
}

/// An upgraded home keeps the record IDs of its entities, which are not the
/// ones that this release derives from their keys. A later commit names its
/// claims' ends by the stored IDs, as the graph explorer draws them.
#[test]
fn a_commit_names_the_stored_records_of_its_ends() {
    let dir = tempfile::tempdir().unwrap();
    let store = LmdbStore::open(dir.path(), LocalStoreOptions::default()).unwrap();
    let entity = |key: &str, label: EntityLabel, id: &str| GraphEntity {
        key: EntityKey(key.to_owned()),
        record_id: id.to_owned(),
        labels: vec![label],
        properties: [("name".to_owned(), json!(key))].into(),
    };
    let upgraded = WholePot {
        revision: Revision(1),
        entities: vec![
            entity("service:web", EntityLabel::Service, "old-web"),
            entity("team:a", EntityLabel::Team, "old-team"),
        ],
        ..WholePot::default()
    };
    store.adopt(&PotId("pot".into()), &upgraded).unwrap();
    let pot = Engine::new(Stores {
        graph: Arc::new(store),
        plans: Arc::new(MemoryPlanStore::new()),
        embedder: Some(Arc::new(HashEmbedder::default())),
        inbox: None,
        resources: None,
        profile: "lmdb",
    })
    .pot("pot".into(), "test");

    let mutation = json!({ "operations": [owner("a")] });
    let request = json!({ "mutation": mutation, "approved_by": "me" });
    let plan = ask(&pot, "propose", request);
    let commit = ask(&pot, "commit", json!({ "plan_id": plan["plan_id"] }));
    assert_eq!(commit["ok"], true, "{commit}");

    let head = ask(&pot, "commits", json!({ "limit": 1 }));
    let commit_id = &head["document"]["headers"][0]["commit_id"];
    let shown = ask(&pot, "commit_show", json!({ "commit_id": commit_id }));
    let shown = &shown["document"];
    let context = shown["display_context"].as_array().unwrap();
    let claim = context.iter().find(|one| one["kind"] == "claim").unwrap();
    let ends = json!(["old-web", "old-team"]);
    assert_eq!(claim["endpoint_record_ids"], ends, "{shown}");
    let entities = context.iter().filter(|one| one["kind"] == "entity");
    let entities: Vec<_> = entities.map(|one| one["record_id"].clone()).collect();
    assert_eq!(json!(entities), ends, "{shown}");
}
