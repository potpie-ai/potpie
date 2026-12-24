//! VIS-2 to VIS-8, through every operation of the engine.
//!
//! Everything that only the hidden source knows contains the word `secret`, so
//! no answer to a restricted reader may contain it.

use std::sync::Arc;

use potpie_core::visibility::{Allowed, Origin};
use potpie_engine::{Actor, Engine, ScopedPot, Stores};
use potpie_protocol::{decode_payload, Operation, OperationSet};
use potpie_store_memory::{
    HashEmbedder, MemoryGraphStore, MemoryInboxStore, MemoryPlanStore, MemoryResourceStore,
};
use serde_json::{json, Value};

const SECRET_CHUNK: &str = "potpie://res/secret-plan/a/0000@rev1";

fn engine() -> Engine {
    Engine::new(Stores {
        graph: Arc::new(MemoryGraphStore::new()),
        plans: Arc::new(MemoryPlanStore::new()),
        embedder: Some(Arc::new(HashEmbedder::default())),
        inbox: Some(Arc::new(MemoryInboxStore::new())),
        resources: Some(Arc::new(MemoryResourceStore::new())),
        profile: "memory",
    })
}

/// The whole pot, for someone who writes from `source`.
fn from(engine: &Engine, source: i64) -> ScopedPot {
    let origin = Origin::new(Some(source), None).unwrap();
    let actor = Actor {
        id: format!("user-{source}"),
        origin: Some(origin),
    };
    engine.pot("pot".into(), actor)
}

/// Someone from `source` who sees only that source.
fn restricted(engine: &Engine, source: i64) -> ScopedPot {
    from(engine, source).only(Allowed::only(vec![source], &[]).unwrap())
}

/// The answer, or the code of the error.
fn ask(pot: &ScopedPot, operation: &str, payload: Value) -> Result<Value, String> {
    let operation = Operation::from_name(operation).unwrap();
    let payload = decode_payload(operation, &payload.to_string()).unwrap();
    let answer = pot.execute(payload);
    let answer = answer.map(|answer| serde_json::to_value(answer).unwrap());
    answer.map_err(|error| error.code)
}

fn get(pot: &ScopedPot, operation: &str, payload: Value) -> Value {
    let answer = ask(pot, operation, payload);
    answer.unwrap_or_else(|code| panic!("{operation}: {code}"))
}

fn link(subject: &str, object: &str, refs: &[&str]) -> Value {
    let evidence = refs.iter().map(|one| json!({ "source_ref": one }));
    json!({
        "op": "link_entities", "subject": subject, "predicate": "DEPENDS_ON",
        "object": object, "description": format!("{subject} calls {object}"),
        "truth": if refs.is_empty() { "agent_claim" } else { "source_observation" },
        "evidence": evidence.collect::<Vec<_>>(),
    })
}

fn write(pot: &ScopedPot, mutation: Value) -> Value {
    let answer = get(pot, "mutate", json!({ "mutation": mutation }));
    assert_eq!(answer["status"], "applied", "{answer}");
    answer
}

fn document(name: &str, text: &str) -> Value {
    let meta = json!({ "sections": [{
        "slug": "a", "title": name, "summary": text, "chunks": [{ "seq": 0, "label": "All" }],
    }] });
    json!({ "doc": name, "files": { "meta.json": meta.to_string(), "a/0000.txt": text } })
}

/// A pot that two sources filled, and the ID of a plan of the hidden one.
fn filled() -> (Engine, String) {
    let engine = engine();
    let (open, hidden) = (from(&engine, 1), from(&engine, 2));
    let secret = write(&hidden, link("service:web", "service:secret-db", &[]));
    write(&hidden, link("service:secret-job", "service:shared", &[]));
    let plan = document("secret-plan", "the secret merger");
    get(&hidden, "resource_import", plan);
    write(&open, link("service:web", "service:cache", &["pr-1"]));
    let cites = &["pr-2", SECRET_CHUNK];
    write(&open, link("service:worker", "service:queue", cites));
    let guide = document("guide", "how web uses the cache");
    get(&open, "resource_import", guide);
    let item = json!({ "summary": "look at the secret" });
    get(&hidden, "inbox_add", item);
    (engine, secret["plan_id"].as_str().unwrap().to_owned())
}

fn commits(pot: &ScopedPot) -> Vec<Value> {
    let shown = get(pot, "commits", json!({}));
    shown["document"]["headers"].as_array().unwrap().clone()
}

#[test]
fn no_answer_tells_a_restricted_reader_about_a_hidden_source() {
    let (engine, plan) = filled();
    let (all, reader) = (from(&engine, 1), restricted(&engine, 1));
    let web = json!({ "service": "web" });
    let asked = [
        ("data_plane_status", json!({})),
        ("catalog", json!({})),
        ("describe", json!({ "subgraph": "infra_topology" })),
        (
            "search",
            json!({ "query": "merger database", "max_items": 50 }),
        ),
        (
            "resolve",
            json!({ "task": "what does web use?", "max_items": 50 }),
        ),
        (
            "search_entities",
            json!({ "query": "merger job", "limit": 50 }),
        ),
        ("quality", json!({ "report": "summary" })),
        ("quality", json!({ "report": "duplicate-candidates" })),
        ("history", json!({ "limit": 100, "include_claims": true })),
        ("graph_slice", json!({})),
        (
            "neighborhood",
            json!({ "entity_key": "service:web", "depth": 3 }),
        ),
        (
            "inspect",
            json!({ "entity_key": "service:shared", "depth": 3 }),
        ),
        (
            "read",
            json!({ "view": "infra_topology.service_neighborhood", "scope": web, "detail": "full" }),
        ),
        ("journal_status", json!({})),
        ("commits", json!({ "limit": 1 })),
        ("resource_list", json!({ "doc": "guide" })),
        ("resource_status", json!({})),
        (
            "resource_get",
            json!({ "resource_ids": ["potpie://res/guide/a/0000@rev1"] }),
        ),
        ("inbox_add", json!({ "summary": "mine" })),
        ("quality", json!({ "report": "integrity" })),
        (
            "nudge",
            json!({ "event": "pre-deploy", "session_id": "s", "scope": web }),
        ),
        ("verify_commit", json!({ "plan_id": plan })),
    ];
    for (operation, payload) in &asked {
        let answer = get(&reader, operation, payload.clone()).to_string();
        for word in ["secret", "prov_", "user-2"] {
            let tells = answer.to_lowercase().contains(word);
            assert!(!tells, "{operation} {payload}: {answer}");
        }
    }
    // Only the guide. One of the others changes a service that the hidden source
    // knows too, and one cites a hidden document.
    assert_eq!((commits(&all).len(), commits(&reader).len()), (6, 1));
    for header in commits(&all) {
        let show = json!({ "commit_id": header["commit_id"] });
        let shown = get(&reader, "commit_show", show).to_string();
        assert!(!shown.contains("secret"), "{shown}");
    }

    let status = get(&reader, "data_plane_status", json!({}));
    assert_eq!(status["counts"]["claims"], 3);
    let history = get(&reader, "history", json!({ "include_claims": true }));
    let entries = history["entries"].as_array().unwrap();
    assert!(entries.iter().all(|one| one["plan_id"] != json!(plan)));
    let queue = entries
        .iter()
        .find(|one| one["summary"] == "service:worker calls service:queue");
    let evidence = json!([{ "authority": null, "source_ref": "pr-2" }]);
    assert_eq!(queue.unwrap()["evidence"], evidence);
    assert_eq!(
        queue.unwrap()["payload"]["properties"]["evidence"],
        evidence
    );
    let store = get(&reader, "resource_status", json!({}));
    assert_eq!(store["documents"], 1);

    // What is hidden reads as what is not there.
    let list = |name: &str| ask(&reader, "resource_list", json!({ "doc": name }));
    assert_eq!(list("secret-plan"), Err("resource_not_found".to_owned()));
    let chunk = json!({ "resource_ids": [SECRET_CHUNK] });
    let chunk = get(&reader, "resource_get", chunk);
    assert_eq!(chunk["chunks"], json!([]));
    let error = &chunk["outcomes"][0]["errors"][0];
    assert_eq!(error["code"], "resource_not_found");
    assert_eq!(error["detail"], Value::Null);
    for operation in ["commit", "commit_status"] {
        let answer = get(&reader, operation, json!({ "plan_id": plan }));
        assert_eq!(answer["status"], "not_found");
    }

    let mut covered: Vec<_> = asked.iter().map(|(operation, _)| *operation).collect();
    covered.extend(["commit_show", "commit", "commit_status"]);
    // The other test asks these.
    covered.extend([
        "mutate",
        "propose",
        "record",
        "resource_import",
        "resource_rm",
    ]);
    let close = json!({ "item_id": "x", "closed_by": "me", "rejection_reason": "x" });
    for (operation, payload) in [
        ("export_snapshot", json!({ "version": 2 })),
        ("import_snapshot", json!({ "version": 2 })),
        ("reset_context", json!({})),
        (
            "revert_preview",
            json!({ "commit_id": "x", "expected_head": "x" }),
        ),
        (
            "rollback_preview",
            json!({ "target_commit_id": "x", "expected_head": "x" }),
        ),
        ("apply_preview", json!({ "preview_id": "x" })),
        ("disable_rollback", json!({})),
        ("rebuild_commits", json!({})),
        ("repair", json!({})),
        ("resource_index_status", json!({})),
        ("resource_index_build", json!({})),
        ("resource_index_rebuild", json!({})),
        ("inbox_list", json!({})),
        ("inbox_show", json!({ "item_id": "x" })),
        ("inbox_claim", json!({ "item_id": "x", "claimed_by": "me" })),
        (
            "inbox_mark_applied",
            json!({ "item_id": "x", "closed_by": "me" }),
        ),
        ("inbox_mark_rejected", close.clone()),
        ("inbox_close", close),
    ] {
        let refused = ask(&reader, operation, payload);
        assert_eq!(refused, Err("scope_restricted".to_owned()), "{operation}");
        covered.push(operation);
    }
    // A laptop does not process events.
    let artifact = json!({ "source_system": "x", "artifact_type": "y", "artifact_id": "z" });
    let event = json!({ "source_system": "x", "event_type": "y", "action": "z", "source_id": "1" });
    for (operation, payload) in [
        ("submit_event", event),
        ("submit_artifact", artifact),
        ("processing_status", json!({ "event_id": "x" })),
    ] {
        let refused = ask(&all, operation, payload);
        assert_eq!(refused, Err("unavailable".to_owned()), "{operation}");
        covered.push(operation);
    }
    // A new operation needs a decision here.
    for operation in OperationSet::ENGINE.iter() {
        assert!(covered.contains(&operation.as_str()), "{operation:?}");
    }
}

/// VIS-3 and VIS-8.
#[test]
fn a_restricted_writer_cannot_overrule_what_they_cannot_read() {
    let (engine, _) = filled();
    let (all, reader) = (from(&engine, 1), restricted(&engine, 1));
    let mut retraction = link("service:web", "service:secret-db", &[]);
    retraction["op"] = json!("retract_claim");
    let request = json!({ "mutation": retraction, "approved_by": "me" });
    let refused = get(&reader, "propose", request.clone());
    assert_eq!(refused["ok"], false);
    let code = &refused["rejected_operations"][0]["code"];
    assert_eq!(code, "scope_restricted", "{refused}");
    // PLN-9: the grants of whoever commits decide.
    let proposed = get(&all, "propose", request);
    assert_eq!(proposed["ok"], true);
    let commit = json!({ "plan_id": proposed["plan_id"] });
    assert_eq!(get(&reader, "commit", commit)["status"], "not_found");

    // The name of a hidden document stays taken, and a delete does not find it.
    let import = document("secret-plan", "mine now");
    let refused = ask(&reader, "resource_import", import);
    assert_eq!(refused, Err("scope_restricted".to_owned()));
    let gone = get(&reader, "resource_rm", json!({ "doc": "secret-plan" }));
    assert_eq!(gone["removed"], false);
    let store = get(&all, "resource_status", json!({}));
    assert_eq!(store["documents"], 2);

    let notes = document("notes", "restricted notes");
    let imported = get(&reader, "resource_import", notes);
    assert_eq!(imported["graph"]["ok"], true, "{imported}");
    write(&reader, link("service:web", "service:mail", &[]));
    let record = json!({
        "record_type": "preference", "summary": "use uv",
        "details": { "policy_kind": "tooling", "prescription": "use uv" },
    });
    assert_eq!(get(&reader, "record", record)["status"], "recorded");

    // PLN-9: a request that a hidden source has made already names no plan of
    // theirs, also when only its key finds that plan.
    let mut keyed = link("service:web", "service:cdn", &[]);
    keyed["description"] = json!("a secret detail");
    keyed["idempotency_key"] = json!("k");
    let keyed = json!({ "mutation": keyed });
    let hidden = from(&engine, 2);
    let theirs = get(&hidden, "propose", keyed.clone());
    let (before, commits_before) = (commits(&all).len(), commits(&reader).len());
    for (operation, code) in [
        ("propose", "scope_restricted"),
        ("mutate", "scope_restricted"),
    ] {
        let refused = get(&reader, operation, keyed.clone());
        assert_eq!(refused["ok"], false, "{operation}: {refused}");
        let refused = refused.to_string();
        assert!(refused.contains(code), "{operation}: {refused}");
        for told in ["secret", theirs["plan_id"].as_str().unwrap()] {
            assert!(!refused.contains(told), "{operation}: {refused}");
        }
    }
    assert_eq!(
        (commits(&all).len(), commits(&reader).len()),
        (before, commits_before)
    );
    let again = get(&hidden, "mutate", keyed);
    assert_eq!(again["plan_id"], theirs["plan_id"], "{again}");
    assert_eq!(commits(&all).len(), before + 1);

    let other = restricted(&engine, 2);
    let found = get(&other, "graph_slice", json!({})).to_string();
    assert!(found.contains("secret-db"));
    for theirs in ["use uv", "restricted notes", "service:mail"] {
        assert!(!found.contains(theirs), "{found}");
    }
    let nothing = other.only(Allowed::only(vec![1], &[]).unwrap());
    let status = get(&nothing, "data_plane_status", json!({}));
    assert_eq!(status["counts"]["claims"], 0);
}
