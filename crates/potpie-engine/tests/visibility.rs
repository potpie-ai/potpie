//! VIS-2 to VIS-8, through every operation of the engine.
//!
//! Everything that only the hidden source knows contains the word `secret`, so
//! no answer to a restricted reader may contain it.

use std::sync::Arc;

use potpie_core::mutations::{EdgeUpsert, EntityUpsert, MutationBatch};
use potpie_core::protocol::{decode_payload, Operation, OperationSet};
use potpie_core::visibility::{Allowed, Origin};
use potpie_engine::{Actor, Engine, ScopedPot, Stores};
use potpie_store::memory::{
    MemoryGraphStore, MemoryInboxStore, MemoryPlanStore, MemoryResourceStore,
};
use potpie_store::{
    DurabilityMode, GraphStore, HashEmbedder, LocalStoreOptions, PotId, PreparedMutation,
    ProvenanceContext, Revision,
};
use potpie_store_local::LmdbStore;
use serde_json::{json, Value};

const SECRET_CHUNK: &str = "potpie://res/secret-plan/a/0000@rev1";

fn engine() -> Engine {
    engine_on(Arc::new(MemoryGraphStore::new()))
}

fn engine_on(graph: Arc<dyn GraphStore>) -> Engine {
    Engine::new(Stores {
        graph,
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
    let by_id = json!({ "plan_id": plan, "include_claims": true });
    assert_eq!(get(&reader, "history", by_id.clone())["entries"], json!([]));
    let visible = get(&all, "history", by_id);
    assert_eq!(visible["entries"].as_array().unwrap().len(), 2);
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

/// RET-5 and VIS-2: a service reaches the second hop, but never through
/// another source's hidden link. The pool counts matches before the limit.
#[test]
fn a_service_page_counts_only_reachable_visible_claims() {
    let dir = tempfile::tempdir().unwrap();
    let store = LmdbStore::open(dir.path(), LocalStoreOptions::default()).unwrap();
    let engine = engine_on(Arc::new(store));
    let all = from(&engine, 1);
    let reader = restricted(&engine, 1);
    write(&all, link("service:web", "service:cache", &[]));
    write(
        &from(&engine, 2),
        link("service:cache", "service:secret", &[]),
    );
    write(&all, link("service:secret", "service:worker", &[]));

    let request = json!({"query":"secret", "scope":{"service":"web"}, "max_items":1});
    let result = get(&all, "search", request.clone());
    let counts = &result["metadata"]["readers"]["infra_topology"];
    assert_eq!(counts["candidate_pool"], 2);
    assert_eq!(counts["ranking_omitted"], 1);
    assert_eq!(
        result["items"][0]["payload"]["object_key"],
        "service:secret"
    );
    let visible = get(&reader, "search", request);
    assert_eq!(
        visible["metadata"]["readers"]["infra_topology"]["candidate_pool"],
        1
    );
    assert_eq!(
        visible["items"][0]["payload"]["object_key"],
        "service:cache"
    );

    let missing = get(
        &all,
        "resolve",
        json!({"task":"web", "scope":{"service":"absent"}}),
    );
    assert_eq!(missing["metadata"]["match_status"], "no_matches");
    let standing = get(&all, "resolve", json!({"max_items":1}));
    let counts = &standing["metadata"]["readers"]["infra_topology"];
    assert_eq!(counts["candidate_pool"], 3);
    assert_eq!(counts["ranking_omitted"], 2);
}

/// RET-5 and RET-8: a service that no claim mentions leaves the documents and
/// the lag in the answer.
#[test]
fn a_missing_service_empties_only_the_claims() {
    let dir = tempfile::tempdir().unwrap();
    let store = LmdbStore::open(dir.path(), LocalStoreOptions::default()).unwrap();
    let engine = engine_on(Arc::new(store));
    let pot = from(&engine, 1);
    get(
        &pot,
        "resource_import",
        document("guide", "how web uses the cache"),
    );
    write(&pot, link("service:web", "service:cache", &[]));
    let waiting = MutationBatch {
        edge_upserts: vec![EdgeUpsert {
            edge_type: "DEPENDS_ON".into(),
            from_entity_key: "service:web".into(),
            to_entity_key: "service:mail".into(),
            properties: Default::default(),
        }],
        ..Default::default()
    };
    let graph = &engine.stores().graph;
    let revision = graph.current_version(pot.pot_id()).unwrap();
    let waiting = PreparedMutation::from_batch(None, waiting);
    graph
        .compare_and_apply(pot.pot_id(), revision, &waiting, None)
        .unwrap();

    let request = json!({"task": "cache", "scope": {"service": "absent"}});
    let answer = get(&pot, "resolve", request);
    assert_eq!(answer["metadata"]["vectors_pending"], 1);
    let items = answer["items"].as_array().unwrap();
    assert!(!items.is_empty());
    assert!(items.iter().all(|item| item["include"] == "resources"));
    for (family, reader) in answer["metadata"]["readers"].as_object().unwrap() {
        let is_empty = reader["candidate_pool"] == 0;
        assert_eq!(is_empty, family != "resources", "{family}");
    }
}

#[test]
fn quality_counts_every_visible_claim_but_samples_current_ones_separately() {
    let dir = tempfile::tempdir().unwrap();
    let store = LmdbStore::open(dir.path(), LocalStoreOptions::default()).unwrap();
    let engine = engine_on(Arc::new(store));
    let pot = from(&engine, 1);
    write(&pot, link("service:web", "service:cache", &["pr-1"]));
    write(
        &from(&engine, 2),
        link("service:web", "service:secret", &[]),
    );
    get(
        &pot,
        "resource_import",
        document("guide", "a different subgraph"),
    );
    // These fill the entire 100-row sample, but none has started yet.
    let later: Vec<_> = (0..101)
        .map(|i| {
            let mut op = link("service:web", &format!("service:future-{i}"), &["pr-2"]);
            op["valid_from"] = json!("2099-01-01T00:00:00Z");
            op
        })
        .collect();
    write(&pot, json!({"operations": later}));

    let reader = restricted(&engine, 1);
    let request = json!({"report":"summary", "subgraph":"infra_topology", "limit":1});
    let summary = get(&reader, "quality", request);
    let metrics = &summary["metrics"];
    let status = get(&reader, "data_plane_status", json!({}));
    assert_eq!(metrics["counts"]["claims"], 103);
    assert_eq!(metrics["counts"], status["counts"]);
    let reports = &metrics["quality_reports"];
    assert_eq!(reports["orphan-entities"]["metrics"]["scanned_claims"], 100);
    assert_eq!(reports["low-confidence"]["metrics"]["scanned_claims"], 1);
}

/// The sample of a report ends between claims that started at once. Their names
/// say which ones are in it, and not when they were written.
#[test]
fn quality_samples_claims_of_one_moment_by_their_names() {
    let dir = tempfile::tempdir().unwrap();
    let store = LmdbStore::open(dir.path(), LocalStoreOptions::default()).unwrap();
    let engine = engine_on(Arc::new(store));
    let pot = from(&engine, 1);
    let unsure = |object: String| {
        let mut op = link("service:web", &object, &["pr-1"]);
        op["valid_from"] = json!("2026-01-01T00:00:00Z");
        op["confidence"] = json!(0.1);
        op
    };
    write(&pot, unsure("service:a".to_owned()));
    let later: Vec<_> = (0..100).map(|i| unsure(format!("service:b-{i}"))).collect();
    write(&pot, json!({ "operations": later }));

    let request = json!({"report": "low-confidence", "limit": 1});
    let report = get(&pot, "quality", request);
    assert_eq!(report["metrics"]["scanned_claims"], 100, "{report}");
    let found = report["findings"][0].to_string();
    assert!(found.contains("service:a\""), "{found}");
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

/// Follows every cursor, and returns the sequences in the order of the pages.
fn follow(pot: &ScopedPot, mut request: Value) -> Vec<u64> {
    let mut sequences = Vec::new();
    loop {
        let page = get(pot, "commits", request.clone())["document"].take();
        let headers = page["headers"].as_array().unwrap();
        assert!(headers.len() as u64 <= request["limit"].as_u64().unwrap());
        sequences.extend(headers.iter().map(|one| one["sequence"].as_u64().unwrap()));
        if page["next_cursor"].is_null() {
            return sequences;
        }
        assert_ne!(page["next_cursor"], request["cursor"]);
        request["cursor"] = page["next_cursor"].clone();
    }
}

/// VIS-6 and JRN-8: a long run of hidden commits does not cut the list short.
#[test]
fn every_page_together_holds_each_visible_commit_once() {
    let dir = tempfile::tempdir().unwrap();
    let options = LocalStoreOptions {
        durability: DurabilityMode::Bulk,
        ..LocalStoreOptions::default()
    };
    let lmdb = LmdbStore::open(dir.path(), options).unwrap();
    let stores: [Arc<dyn GraphStore>; 2] = [Arc::new(MemoryGraphStore::new()), Arc::new(lmdb)];
    for store in stores {
        let engine = engine_on(store.clone());
        let (open, hidden) = (from(&engine, 1), from(&engine, 2));
        let reader = restricted(&engine, 1);
        let mut written = 0;
        let mut add = |pot: &ScopedPot| {
            written += 1;
            let (subject, object) = (format!("service:a{written}"), format!("service:b{written}"));
            write(pot, link(&subject, &object, &[]));
        };
        let check = |filter: Value| {
            let mut all = filter.clone();
            all["limit"] = json!(200);
            let mut seen = follow(&open, all);
            seen.retain(|sequence| {
                let show = json!({ "commit_id": format!("commit-gen-1-{sequence}") });
                get(&reader, "commit_show", show)["document"]["ok"] == true
            });
            for limit in [1, 3] {
                let mut request = filter.clone();
                request["limit"] = json!(limit);
                let found = follow(&reader, request);
                assert_eq!(found, seen, "{filter} by {limit}");
            }
            seen
        };

        // One call reads eight pages of the store, so up to ten pages of hidden
        // commits put a visible one on both sides of that bound.
        add(&open);
        add(&open);
        for _ in 0..30 {
            add(&hidden);
            assert_eq!(check(json!({})), [2, 1]);
        }
        add(&open);
        assert_eq!(check(json!({})), [33, 2, 1]);
        assert_eq!(check(json!({ "actor": "user-1" })), [33, 2, 1]);
        assert!(check(json!({ "actor": "user-2" })).is_empty());

        // The store gives up on a page after 10,000 commits that the filter
        // leaves out. That page is empty, and it is one of the eight.
        for _ in 0..7 {
            add(&hidden);
        }
        let pot_id = PotId("pot".into());
        let mut batch = MutationBatch::default();
        batch.entity_upserts.push(EntityUpsert {
            entity_key: "service:other".into(),
            labels: Vec::new(),
            properties: Default::default(),
        });
        let batch = PreparedMutation::from_batch(None, batch);
        let other = ProvenanceContext {
            actor_user_id: Some("other".into()),
            origin: Some("other".into()),
            ..Default::default()
        };
        for revision in 40..10_040 {
            let written =
                store.compare_and_apply(&pot_id, Revision(revision), &batch, Some(&other));
            assert_eq!(written.unwrap().revision, Revision(revision + 1));
        }
        assert_eq!(check(json!({ "origin": "mutation" })), [33, 2, 1]);

        // JRN-10: so many commits later, the first one can still be undone.
        let (first, head) = ("commit-gen-1-1", "commit-gen-1-10040");
        let show = get(&open, "commit_show", json!({ "commit_id": first }));
        assert_eq!(show["document"]["changes"].as_array().unwrap().len(), 3);
        let revert = json!({ "commit_id": first, "expected_head": head });
        let preview = get(&open, "revert_preview", revert);
        assert_eq!(preview["document"]["ok"], true, "{preview}");
        assert_eq!(store.journal_status(&pot_id).unwrap().coverage_start, 1);
    }
}
