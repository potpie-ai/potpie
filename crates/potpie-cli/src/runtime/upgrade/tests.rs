//! The homes in `tests/homes` were written by the releases that they are named
//! after. The plans of 2.1.0 are a list here, and go into its database.

use std::collections::BTreeSet;

use potpie_core::protocol::{decode_payload, Operation};
use potpie_engine::Engine;
use tempfile::TempDir;

use super::*;
use crate::runtime::local::open_stores;

mod leftovers;
mod native;
#[cfg(unix)]
mod paths;

const POT_1: &str = "pot_e558ed18112f";
const POT_3: &str = "pot_a42832706d8a";

fn no_env(_: &str) -> Option<String> {
    None
}

fn home(release: &str) -> TempDir {
    let dir = tempfile::tempdir().unwrap();
    let from = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/homes");
    sources::copy(&from.join(release), dir.path()).unwrap();
    let list = dir.path().join("plans.json");
    if let Some(plans) = read_json::<Vec<Value>>(&list).unwrap() {
        fs::remove_file(&list).unwrap();
        let database = dir.path().join("graph_plans.sqlite");
        let database = rusqlite::Connection::open(database).unwrap();
        let table = "CREATE TABLE plans (pot TEXT, plan_id TEXT, record TEXT)";
        database.execute(table, []).unwrap();
        for plan in plans {
            let row = [
                plan["pot_id"].as_str().unwrap().to_owned(),
                plan["plan_id"].as_str().unwrap().to_owned(),
                plan.to_string(),
            ];
            let add = "INSERT INTO plans VALUES (?, ?, ?)";
            database.execute(add, row).unwrap();
        }
    }
    dir
}

/// A home whose upgrade keeps its backup, because only the backup has this row.
fn home_with_backup(release: &str) -> TempDir {
    let dir = home(release);
    let file = dir.path().join("rollback_previews.sqlite");
    let database = rusqlite::Connection::open(file).unwrap();
    let rows = "CREATE TABLE previews (id INTEGER); INSERT INTO previews VALUES (1)";
    database.execute_batch(rows).unwrap();
    dir
}

fn old_rows(home: &Path) -> Vec<Value> {
    let graph: Value = read_json(&home.join("graph.json")).unwrap().unwrap();
    graph["rows"].as_array().unwrap().clone()
}

/// The hash of each file, but not of locks and backups.
fn files(home: &Path) -> BTreeMap<String, String> {
    let mut found = BTreeMap::new();
    sources::hash(home, "", &mut found).unwrap();
    found.retain(|name, _| !name.starts_with("/backups"));
    found
}

/// A message with its paths as they are on Unix. Windows writes them with `\`.
fn slashed(message: &str) -> String {
    message.replace('\\', "/")
}

fn ask(home: &Path, pot: &str, operation: &str, payload: Value) -> Value {
    let stores = open_stores(home, LocalStoreOptions::default(), None).unwrap();
    let operation = Operation::from_name(operation).unwrap();
    let payload = decode_payload(operation, &payload.to_string()).unwrap();
    let answer = Engine::new(stores)
        .pot(PotId(pot.to_owned()), "agent")
        .execute(payload);
    serde_json::to_value(answer.unwrap()).unwrap()
}

/// The request that made the committed plan of both homes.
fn old_request() -> Value {
    let repo = serde_json::json!({ "key": "repo:github.com/acme/widget", "type": "Repository" });
    let text = "Upgrade marker plan";
    let mut named = repo.clone();
    named["name"] = "widget".into();
    named["summary"] = text.into();
    named["description"] = text.into();
    serde_json::json!({ "mutation": {
        "idempotency_key": "upgrade:committed:1",
        "created_by": { "surface": "cli", "harness": "ci" },
        "operations": [
            { "op": "upsert_entity", "subject": named },
            {
                "op": "assert_claim",
                "subject": repo,
                "predicate": "PROVIDES",
                "object": {
                    "key": "feature:checkout", "type": "Feature", "name": "checkout",
                    "summary": text, "description": text,
                },
                "truth": "source_observation",
                "confidence": 0.9,
                "description": text,
                "evidence": [{
                    "source_ref": "repo:acme/widget#README",
                    "authority": "repository_metadata",
                }],
            },
        ],
    } })
}

/// UPG-6 and UPG-7.
#[test]
fn an_upgrade_keeps_what_a_release_wrote() {
    let cases = [
        (
            "2.0.0",
            POT_1,
            1,
            [5, 3, 3, 1, 0],
            "mutation-plan:d7e342b8afd2",
        ),
        (
            "2.1.0",
            POT_3,
            3,
            [12, 9, 8, 1, 1],
            "mutation-plan:197fb6fee5a7",
        ),
    ];
    for (release, pot, from, counts, committed) in cases {
        let dir = home(release);
        let old = old_rows(dir.path());
        let refused = stores_folder(dir.path()).unwrap_err();
        assert_eq!(refused.code, "home_needs_upgrade");
        assert!(!dir.path().join(STORES).exists());

        let report = upgrade(dir.path(), None, &no_env).unwrap().unwrap();
        let found = [
            report.entities,
            report.claims,
            report.plans,
            report.inbox_items,
            report.documents,
        ];
        assert_eq!((report.from_format, found), (from, counts), "{release}");
        assert_eq!(report.to_propose_again, 1, "{release}");
        assert_eq!(report.late_writes, [""; 0], "{release}");
        assert_eq!(upgrade(dir.path(), None, &no_env), Ok(None));

        {
            let options = LocalStoreOptions::default();
            let store = LmdbStore::open(dir.path().join("stores/graphs"), options).unwrap();
            let whole = store.whole(&PotId(pot.to_owned())).unwrap();
            let kept: BTreeSet<_> = whole.claims.iter().map(|one| &*one.record_id).collect();
            for row in &old {
                if let Some(id) = row["record_id"].as_str() {
                    assert!(kept.contains(id), "{release}: {id}");
                }
            }
            assert_eq!(kept.len(), old.len());
            let ended = |row: &&Value| {
                !row["invalid_at"].is_null() || row["retired"].as_bool().unwrap_or(false)
            };
            let still = whole
                .claims
                .iter()
                .filter(|one| one.interval.invalid_at.is_some());
            assert_eq!(still.count(), old.iter().filter(ended).count(), "{release}");
        }

        // A caller that lost its answer finds the old commit.
        let again = ask(dir.path(), pot, "propose", old_request());
        assert_eq!(again["plan_id"], committed, "{release}: {again}");
        assert_eq!(again["status"], "committed", "{release}");
    }
}

fn history_record_ids(history: &Value) -> Vec<&Value> {
    history["entries"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|entry| entry["kind"] == "claim")
        .map(|entry| &entry["id"])
        .collect()
}

/// UPG-13. 2.1.0 wrote this home with a long decision, and with a plan that has
/// a long service, environment and idempotency key.
#[test]
fn an_upgrade_shortens_names_that_the_stores_cannot_hold() {
    let dir = home("2.1.0-long");
    let pot = "pot_24bd693b3b02";
    let old = old_rows(dir.path());
    let text = |row: &Value, name: &str| row[name].as_str().unwrap().to_owned();
    let (decision, service) = (text(&old[0], "subject_key"), text(&old[1], "object_key"));
    let environment = text(&old[1], "environment");
    assert!([&decision, &service, &environment]
        .iter()
        .all(|name| name.len() > 511));

    let report = upgrade(dir.path(), None, &no_env).unwrap().unwrap();
    assert!(
        report.notes[0].starts_with("3 names "),
        "{:?}",
        report.notes
    );
    let folder = dir.path().join("stores/graphs");
    let read = || {
        let store = LmdbStore::open(&folder, LocalStoreOptions::default()).unwrap();
        store.whole(&PotId(pot.to_owned())).unwrap()
    };
    let whole = read();
    for long in [&decision, &service] {
        let kept = |one: &&potpie_store::GraphEntity| {
            one.properties.get("legacy_key") == Some(&long.as_str().into())
        };
        assert_eq!(whole.entities.iter().filter(kept).count(), 1, "{long}");
    }
    let claims = &whole.claims;
    let ids: BTreeSet<_> = claims.iter().map(|one| one.record_id.clone()).collect();
    assert_eq!(ids, old.iter().map(|row| text(row, "record_id")).collect());
    let link = claims
        .iter()
        .find(|one| one.predicate == "DEPENDS_ON")
        .unwrap();
    assert_eq!(link.properties["legacy_environment"], environment.as_str());

    // The decision kept its record ID, but history needs its new claim key.
    let decided = claims
        .iter()
        .find(|one| one.predicate == "DECIDED")
        .unwrap();
    let current = serde_json::json!({"claim_key": decided.claim_key});
    let legacy = serde_json::json!({"claim_key": old[0]["claim_key"]});
    let history = ask(dir.path(), pot, "history", current);
    assert_eq!(history_record_ids(&history), [&old[0]["record_id"]]);
    let history = ask(dir.path(), pot, "history", legacy);
    assert_eq!(history_record_ids(&history), [&old[0]["record_id"]]);
    assert_eq!(decided.properties["legacy_claim_key"], old[0]["claim_key"]);

    // The same decision again is the one that is there.
    let summary = "Use LMDB for the graph store because it needs no server and ".repeat(12);
    let mut record = serde_json::json!({
        "record_type": "decision", "summary": summary.trim(), "details": { "rationale": "fast" },
    });
    let again = ask(dir.path(), pot, "record", record.clone());
    assert_eq!(again["status"], "duplicate", "{again}");
    // From another source it is about the same entity.
    record["source_refs"] = serde_json::json!(["pr-7"]);
    let other = ask(dir.path(), pot, "record", record);
    assert_eq!(other["status"], "recorded", "{other}");
    assert_eq!(read().entities.len(), whole.entities.len());

    // Whoever knows only the full name of the environment still finds the claim.
    let find = |environment: &str| {
        let request = serde_json::json!({
            "subgraph": "infra_topology", "view": "service_neighborhood",
            "scope": { "service": "web" }, "environment": environment,
        });
        ask(dir.path(), pot, "read", request)["items"]
            .as_array()
            .unwrap()
            .len()
    };
    assert!(find(&environment) > 0 && find(&environment.to_uppercase()) > 0);
    assert_eq!(find(&format!("{environment}x")), 0);
    let request = serde_json::json!({
        "subgraph": "infra_topology", "view": "service_neighborhood",
        "scope": { "service": service }, "environment": environment,
    });
    let found = ask(dir.path(), pot, "read", request);
    assert!(!found["items"].as_array().unwrap().is_empty(), "{found}");

    let search = |env: &str, key: &str| {
        let request = serde_json::json!({"environment": env, "scope": {"service": key}});
        ask(dir.path(), pot, "search_entities", request)["entities"].clone()
    };
    let expected = search(link.environment.as_deref().unwrap(), &link.object_key);
    assert_eq!(expected.as_array().unwrap().len(), 2);
    assert_eq!(search(&environment.to_uppercase(), &service), expected);
    let request = serde_json::json!({"scope": {"anchor_entity_key": decision}, "include": ["decisions"], "query": "LMDB"});
    let found = ask(dir.path(), pot, "search", request);
    assert!(!found["items"].as_array().unwrap().is_empty(), "{found}");
}

#[test]
fn reads_find_upgraded_names_on_both_sides_of_the_byte_limit() {
    let pot = "pot_24bd693b3b02";
    for suffix in ["a", "é"] {
        let dir = home("2.1.0-long");
        let path = dir.path().join("graph.json");
        let old = old_rows(dir.path());
        let key = format!("service:{}{suffix}", "b".repeat(502));
        let subgraph = format!("{}{suffix}", "s".repeat(510));
        let graph = fs::read_to_string(&path)
            .unwrap()
            .replace(old[1]["object_key"].as_str().unwrap(), &key)
            .replace("infra_topology", &subgraph);
        fs::write(path, graph).unwrap();
        upgrade(dir.path(), None, &no_env).unwrap().unwrap();

        let run = |op: &str, data| ask(dir.path(), pot, op, data);
        let read = |name: &str| run("inspect", serde_json::json!({"entity_key": name}));
        let slice = read(&key);
        assert_eq!(slice["edges"].as_array().unwrap().len(), 1, "{key}");
        let stored = slice["edges"][0]["to_key"].as_str().unwrap();
        assert_eq!(stored == key, key.len() == 511);
        assert_eq!(read(stored), slice);
        let found = run(
            "search_entities",
            serde_json::json!({"query": key, "subgraph": subgraph}),
        );
        assert_eq!(found["match_status"], "exact_match");
        assert_eq!(found["entities"][0]["key"], stored);
        assert_eq!(found["entities"].as_array().unwrap().len(), 2);
        for filter in [
            serde_json::json!({"entity_key": key}),
            serde_json::json!({"subgraph": subgraph}),
            serde_json::json!({"entity_key": key, "subgraph": subgraph}),
        ] {
            let history = run("history", filter.clone());
            assert_eq!(history["filters"]["entity"], filter["entity_key"]);
            assert_eq!(history["filters"]["subgraph"], filter["subgraph"]);
            assert_eq!(
                history_record_ids(&history),
                [&old[1]["record_id"]],
                "{filter}"
            );
        }
        let quality = |report| {
            let request = serde_json::json!({"report": report, "subgraph": subgraph});
            let result = run("quality", request);
            assert_eq!(result["filters"]["subgraph"], subgraph);
            result["metrics"].clone()
        };
        assert_eq!(quality("low-confidence")["scanned_claims"], 1);
        let summary = quality("summary");
        let low = &summary["quality_reports"]["low-confidence"];
        assert_eq!(low["metrics"]["scanned_claims"], 1);
    }
}

/// UPG-4 and UPG-5: an upgrade that stops anywhere after its switch goes on
/// when somebody opens the stores.
#[test]
fn an_upgrade_that_stopped_goes_on() {
    let counts = |home: &Path| ask(home, POT_3, "data_plane_status", serde_json::json!({}));
    let whole = home("2.1.0");
    upgrade(whole.path(), None, &no_env).unwrap();
    let expected = counts(whole.path())["counts"].clone();
    for moved in 0..=OLD.len() {
        let dir = home("2.1.0");
        let home = &fs::canonicalize(dir.path()).unwrap();
        // One that stopped before its switch leaves the old home current.
        drop(Attempt::convert(home, home, 3, None, &no_env).unwrap());
        assert!(matches!(find(home).unwrap(), Found::Old(3)));

        let attempt = Attempt::convert(home, home, 3, None, &no_env).unwrap();
        let switched = attempt.switched.clone();
        let backup = home.join("backups").join(&switched.backup);
        fs::create_dir_all(&backup).unwrap();
        fs::rename(home.join(PARTIAL), home.join(STORES)).unwrap();
        let marker = Marker {
            upgrade: Some(switched),
            ..Marker::new()
        };
        marker.write(home).unwrap();
        for (name, ..) in &OLD[..moved] {
            if home.join(name).exists() {
                fs::rename(home.join(name), backup.join(name)).unwrap();
            }
        }
        assert_eq!(counts(home)["counts"], expected, "after {moved}");
        let Found::Current(marker) = find(home).unwrap() else {
            panic!("the switch is gone");
        };
        assert_eq!(marker.upgrade, None);
        assert!(!home.join("backups").exists());
        assert!(home.join("graph.json").is_dir());
    }
}

/// UPG-5: an old release that takes no lock writes while the upgrade runs.
/// UPG-14: the pot keeps every plan, receipt and inbox item of the old home as
/// it was, and what a claim had that its new form cannot hold.
#[test]
fn an_upgrade_keeps_what_the_new_records_cannot_hold() {
    let dir = home("2.1.0");
    let graph = dir.path().join("graph.json");
    let mut old: Value = read_json(&graph).unwrap().unwrap();
    let row = &mut old["rows"][0];
    let id = row["record_id"].as_str().unwrap().to_owned();
    row["valid_at"] = "2026-12-24T16:41:43.237177+05:30".into();
    row["uuid"] = "the-old-uuid".into();
    row["source_refs"] = serde_json::json!(["pr:1", { "kind": "ticket", "id": 7 }]);
    row["properties"]["note"] = "kept".into();
    row["note"] = "shadowed".into();
    fs::write(&graph, old.to_string()).unwrap();
    let plans: Vec<Value> = {
        let database = rusqlite::Connection::open(dir.path().join("graph_plans.sqlite")).unwrap();
        let mut rows = database.prepare("SELECT record FROM plans").unwrap();
        let rows = rows.query_map([], |row| row.get::<_, String>(0)).unwrap();
        rows.map(|one| serde_json::from_str(&one.unwrap()).unwrap())
            .collect()
    };
    let inbox: Value = read_json(&dir.path().join("graph_inbox.json"))
        .unwrap()
        .unwrap();

    upgrade(dir.path(), None, &no_env).unwrap().unwrap();
    let options = LocalStoreOptions::default();
    let store = LmdbStore::open(dir.path().join("stores/graphs"), options).unwrap();
    let whole = store.whole(&PotId(POT_3.to_owned())).unwrap();
    let legacy = &whole.legacy;

    let claim = &legacy[&format!("claim/{id}")];
    assert_eq!(claim["uuid"], "the-old-uuid", "{claim}");
    assert_eq!(
        claim["times"]["valid_at"],
        "2026-12-24T16:41:43.237177+05:30"
    );
    assert_eq!(claim["times"].as_object().unwrap().len(), 1, "{claim}");
    assert_eq!(claim["source_refs"], old["rows"][0]["source_refs"]);
    assert_eq!(claim["fields"], serde_json::json!({ "note": "shadowed" }));
    let stored = whole.claims.iter().find(|one| one.record_id == id).unwrap();
    assert_eq!(
        stored.interval.valid_at.unwrap().to_iso8601(),
        "2026-12-24T11:11:43.237177+00:00"
    );
    // A claim that loses nothing has no entry.
    let claims = legacy.keys().filter(|key| key.starts_with("claim/"));
    assert_eq!(claims.count(), 1, "{legacy:?}");

    let mut statuses = BTreeSet::new();
    for plan in &plans {
        let key = format!("plan/{}", plan["plan_id"].as_str().unwrap());
        assert_eq!(legacy.get(&key), Some(plan), "{key}");
        statuses.insert(plan["status"].as_str().unwrap());
    }
    assert_eq!(
        statuses,
        BTreeSet::from(["committed", "invalid", "validated"])
    );
    let receipts = old["mutation_receipts"].as_array().unwrap();
    for receipt in receipts {
        let key = format!("receipt/{}", receipt["mutation_id"].as_str().unwrap());
        assert_eq!(legacy.get(&key), Some(receipt), "{key}");
    }
    let mut items = Vec::new();
    sources_items(&inbox, &mut items);
    for item in &items {
        let key = format!("inbox/{}", item["item_id"].as_str().unwrap());
        assert_eq!(legacy.get(&key), Some(item), "{key}");
    }
    let kept = plans.len() + receipts.len() + items.len() + 1;
    assert_eq!(legacy.len(), kept, "{legacy:?}");
}

/// The inbox items of an old inbox file, which nests them in maps.
fn sources_items(value: &Value, found: &mut Vec<Value>) {
    match value {
        Value::Object(fields) if fields.contains_key("item_id") => found.push(value.clone()),
        Value::Object(fields) => fields.values().for_each(|one| sources_items(one, found)),
        Value::Array(list) => list.iter().for_each(|one| sources_items(one, found)),
        _ => {}
    }
}

/// UPG-14: documents of a pot that `pots.json` no longer names, and records
/// of an old graph that no pot showed, are in the new stores, not only in the
/// backup.
#[test]
fn an_upgrade_keeps_what_belongs_to_no_pot() {
    let dir = home("2.1.0");
    let resources = dir.path().join("resources");
    let lost = "lost-pot-0123456789abcdef";
    let own = resources.join(pot_dir_name(POT_3));
    sources::copy(&own, &resources.join(lost)).unwrap();
    let counters = resources.join(".revision-counters");
    fs::create_dir_all(counters.join(lost)).unwrap();
    fs::write(counters.join(lost).join("retired.txt"), "4").unwrap();
    let stray = serde_json::json!({
        "graph": "potpie",
        "kind": "claim",
        "properties": { "group_id": null, "name": "OWNS", "fact": "kept" },
    });
    let graph = dir.path().join("graph.json");
    let mut old: Value = read_json(&graph).unwrap().unwrap();
    old["strays"] = serde_json::json!([stray]);
    fs::write(&graph, old.to_string()).unwrap();

    let report = upgrade(dir.path(), None, &no_env).unwrap().unwrap();
    let summary = report.summary();
    assert!(
        summary.contains(&format!("is in the pot {lost} now")),
        "{summary}"
    );
    assert!(
        summary.contains(&format!("is in the pot {NO_POT} now")),
        "{summary}"
    );
    assert!(!summary.contains("only in the backup"), "{summary}");
    let doc = serde_json::json!({ "doc": "runbook" });
    let listed = ask(dir.path(), lost, "resource_list", doc).to_string();
    assert!(listed.contains("runbook"), "{listed}");

    let options = LocalStoreOptions::default();
    let texts = SqliteResourceStore::open(dir.path().join("stores/documents"), options).unwrap();
    let pot = PotId(lost.to_owned());
    assert_eq!(
        texts.export(&pot).unwrap(),
        texts.export(&PotId(POT_3.to_owned())).unwrap()
    );
    let store = LmdbStore::open(dir.path().join("stores/graphs"), options).unwrap();
    let whole = store.whole(&PotId(NO_POT.to_owned())).unwrap();
    assert_eq!(whole.legacy.values().collect::<Vec<_>>(), [&stray]);
    assert!(whole.claims.is_empty() && whole.entities.is_empty());
}

/// UPG-5: a write that comes after the upgrade read the old files is in the
/// new stores too.
#[test]
fn a_write_during_the_upgrade_reaches_the_new_stores() {
    let dir = home("2.1.0");
    let home = &fs::canonicalize(dir.path()).unwrap();
    let graph = home.join("graph.json");

    let attempt = Attempt::convert(home, home, 3, None, &no_env).unwrap();
    let old = fs::read(&graph).unwrap();
    fs::write(&graph, b"{}").unwrap();
    assert_eq!(attempt.check().unwrap_err().code, "home_in_use");
    assert!(matches!(find(home).unwrap(), Found::Old(3)));
    fs::write(&graph, &old).unwrap();

    let attempt = Attempt::convert(home, home, 3, None, &no_env).unwrap();
    attempt.check().unwrap();
    let claims = attempt.report.claims;
    // An old release records a claim and adds an inbox item.
    let mut written: Value = serde_json::from_slice(&old).unwrap();
    let mut row = written["rows"][0].clone();
    row["record_id"] = "late-claim".into();
    row["claim_key"] = format!("{}:late", row["claim_key"].as_str().unwrap()).into();
    written["rows"].as_array_mut().unwrap().push(row);
    fs::write(&graph, written.to_string()).unwrap();
    let inbox = home.join("graph_inbox.json");
    let mut items: Value = read_json(&inbox).unwrap().unwrap();
    let mut item = items["items"][POT_3]["graph-inbox:c3c015b8548a"].clone();
    item["item_id"] = "graph-inbox:late".into();
    items["items"][POT_3]["graph-inbox:late"] = item;
    fs::write(&inbox, items.to_string()).unwrap();

    let report = attempt.switch(None, &no_env).unwrap();
    assert_eq!(report.late_writes, ["graph.json", "graph_inbox.json"]);
    assert_eq!(report.claims, claims + 1);
    // The second conversion was compared too, so nothing is only in the backup.
    assert_eq!(report.backup, None);
    assert!(!home.join("backups").exists());
    let options = LocalStoreOptions::default();
    let store = LmdbStore::open(home.join(STORES).join("graphs"), options).unwrap();
    let whole = store.whole(&PotId(POT_3.to_owned())).unwrap();
    assert!(whole.claims.iter().any(|one| one.record_id == "late-claim"));
    assert!(whole
        .inbox
        .iter()
        .any(|one| one.item_id == "graph-inbox:late"));
    assert!(!home.join(PARTIAL).exists() && !home.join(STALE).exists());
    drop(store);
    stores_folder(home).unwrap();
}

/// UPG-5: the write can be the first one to its file. A graph that only a
/// Python release reads waits for one, and no store opens until then.
#[test]
fn a_file_that_is_new_during_the_upgrade_is_never_lost() {
    let outside = tempfile::tempdir().unwrap();
    let outside = fs::canonicalize(outside.path()).unwrap().join("falkor.db");
    let named = outside.to_str().unwrap().to_owned();
    let at_outside = |name: &str| (name == "FALKORDB_LITE_PATH").then(|| named.clone());
    let falkor = br#"{"backend":"falkordb_lite"}"#;
    let cases: [(&str, bool, Env<'_>); 3] = [
        ("graph_inbox.json", false, &no_env),
        ("context_graph/falkordb.db", true, &no_env),
        (&named, true, &at_outside),
    ];
    for (name, is_graph, env) in cases {
        let dir = home_with_backup("2.1.0");
        let home = &fs::canonicalize(dir.path()).unwrap();
        let file = home.join(name);
        remove(&home.join("graph_inbox.json")).unwrap();
        if is_graph {
            remove(&home.join("graph.json")).unwrap();
            fs::write(home.join(CONFIG_FILENAME), falkor).unwrap();
        }
        for is_late in [false, true] {
            let attempt = Attempt::convert(home, home, 3, None, env).unwrap();
            attempt.check().unwrap();
            if is_late {
                fs::create_dir_all(file.parent().unwrap()).unwrap();
                fs::write(&file, b"{}").unwrap();
            }
            let switched = attempt.switch(None, env);
            if is_late && is_graph {
                assert_eq!(switched.unwrap_err().code, "old_release_needed", "{name}");
                let refused = stores_folder(home).unwrap_err();
                assert_eq!(refused.code, "old_release_needed", "{name}");
                continue;
            }
            let late = switched.unwrap().late_writes;
            assert_eq!(late.len(), usize::from(is_late), "{name}: {late:?}");
            assert!(late.iter().all(|one| one.ends_with(name)), "{late:?}");
            restore(home).unwrap();
        }
    }
}

/// UPG-8.
#[test]
fn a_restore_gives_the_old_home_until_there_is_a_new_write() {
    for (release, pot) in [("2.0.0", POT_1), ("2.1.0", POT_3)] {
        let dir = home_with_backup(release);
        let before = files(dir.path());
        assert_eq!(restore(dir.path()).unwrap_err().code, "no_backup");
        upgrade(dir.path(), None, &no_env).unwrap();
        // A plan alone, as a dry run leaves it, is no write.
        let planned = serde_json::json!({ "mutation": {
            "op": "link_entities", "subject": "service:a", "predicate": "DEPENDS_ON",
            "object": "service:b", "description": "a calls b",
        } });
        assert_eq!(ask(dir.path(), pot, "propose", planned)["ok"], true);
        restore(dir.path()).unwrap();
        assert_eq!(files(dir.path()), before, "{release}");

        upgrade(dir.path(), None, &no_env).unwrap();
        let payload = serde_json::json!({ "summary": "Something new" });
        ask(dir.path(), pot, "inbox_add", payload);
        let refused = restore(dir.path()).unwrap_err();
        assert_eq!(refused.code, "home_has_new_writes", "{release}");
        assert!(stores_folder(dir.path()).is_ok());
    }
}

/// UPG-2 and UPG-1.
#[test]
fn a_home_in_use_or_from_the_future_is_left_alone() {
    let dir = home("2.1.0");
    let before = files(dir.path());
    let daemon = hold_as_daemon(dir.path()).unwrap();
    let refused = upgrade(dir.path(), None, &no_env).unwrap_err();
    assert_eq!(refused.code, "home_in_use");
    drop(daemon);
    assert_eq!(files(dir.path()), before);

    let marker = br#"{"format": 6, "written_by": "potpie 9"}"#;
    fs::write(dir.path().join(FORMAT_FILE), marker).unwrap();
    for refused in [
        stores_folder(dir.path()).unwrap_err(),
        upgrade(dir.path(), None, &no_env).unwrap_err(),
    ] {
        assert_eq!(refused.code, "home_too_new");
    }
}

#[test]
fn an_upgrade_needs_room_for_its_copies() {
    let needed = 1_000 + SPARE_BYTES;
    assert!(check_space(1_000, needed).is_ok());
    let refused = check_space(1_000, needed - 1).unwrap_err();
    assert_eq!(refused.code, "disk_full");
}

/// `config` must not show a store, an index or a device that is not in use.
#[test]
fn an_upgrade_leaves_no_setting_that_this_release_ignores() {
    let dir = home("2.1.0");
    fs::write(
        dir.path().join(CONFIG_FILENAME),
        br#"{"backend":"embedded","embedder":"local","embedding_device":"cuda",
            "resource_index":"qdrant_hybrid"}"#,
    )
    .unwrap();
    upgrade(dir.path(), None, &no_env).unwrap();
    let left: Value = read_json(&dir.path().join(CONFIG_FILENAME))
        .unwrap()
        .unwrap();
    assert_eq!(
        left,
        serde_json::json!({"backend": "lmdb", "embedder": "local"})
    );
}

/// UPG-3: without the release that wrote a graph, nothing changes.
#[test]
fn a_graph_that_nobody_can_read_stops_the_upgrade() {
    let dir = home("2.1.0");
    fs::write(
        dir.path().join(CONFIG_FILENAME),
        br#"{"backend":"ladybug"}"#,
    )
    .unwrap();
    fs::create_dir(dir.path().join("context_graph")).unwrap();
    fs::write(dir.path().join("context_graph/ladybug.db"), b"graph").unwrap();
    let before = files(dir.path());
    let reader = Path::new("/no/such/python");
    let refused = upgrade(dir.path(), Some(reader), &no_env).unwrap_err();
    assert_eq!(refused.code, "old_release_needed");
    assert_eq!(files(dir.path()), before);
    assert!(matches!(find(dir.path()).unwrap(), Found::Old(3)));
}

/// A document or an older revision without its manifest stops the upgrade, and
/// is not left out.
#[test]
fn a_damaged_document_stops_the_upgrade() {
    for damaged in ["runbook", "runbook/.versions/1"] {
        let dir = home("2.1.0");
        let resources = dir.path().join("resources").join(pot_dir_name(POT_3));
        let folder = resources.join(damaged);
        fs::create_dir_all(&folder).unwrap();
        let _ = fs::remove_file(folder.join("meta.json"));
        fs::write(folder.join("extra.bin"), b"something").unwrap();
        let before = files(dir.path());
        let refused = upgrade(dir.path(), None, &no_env).unwrap_err();
        assert_eq!(refused.code, "old_document_unreadable");
        let missing = format!("{damaged}/meta.json is missing");
        assert!(slashed(&refused.message).ends_with(&missing), "{refused}");
        assert_eq!(files(dir.path()), before);
        assert!(matches!(find(dir.path()).unwrap(), Found::Old(3)));
    }
}

/// An import that stopped leaves `.<slug>.staging.<id>` or `.<slug>.trash.<id>`.
/// The old release read the newest trash as the document when the live folder
/// was gone, and never read a staging copy.
#[test]
fn an_upgrade_reads_documents_as_an_import_that_stopped_left_them() {
    let documents = |home: &Path| {
        let got = ask(
            home,
            POT_3,
            "resource_list",
            serde_json::json!({ "doc": "runbook" }),
        );
        let names = got.to_string();
        (names.contains("runbook"), names)
    };
    for (left, live) in [
        (".runbook.staging.abc", true),
        (".runbook.trash.abc", false),
    ] {
        let dir = home_with_backup("2.1.0");
        let pot = dir.path().join("resources").join(pot_dir_name(POT_3));
        sources::copy(&pot.join("runbook"), &pot.join(left)).unwrap();
        if !live {
            // An older trash copy that the newest one wins over.
            sources::copy(&pot.join("runbook"), &pot.join(".runbook.trash.old")).unwrap();
            fs::remove_file(pot.join(".runbook.trash.old/meta.json")).unwrap();
            let past = std::time::SystemTime::now() - std::time::Duration::from_secs(3600);
            fs::File::open(pot.join(".runbook.trash.old"))
                .unwrap()
                .set_modified(past)
                .unwrap();
            fs::remove_dir_all(pot.join("runbook")).unwrap();
        }
        let before = files(dir.path());
        let report = upgrade(dir.path(), None, &no_env).unwrap().unwrap();
        assert_eq!(report.documents, 1, "{left}");
        let (found, names) = documents(dir.path());
        assert!(found, "{left}: {names}");
        assert!(!names.contains(".runbook"), "{left}: {names}");
        restore(dir.path()).unwrap();
        let mut after = files(dir.path());
        after.retain(|name, _| !name.ends_with(".lock"));
        assert_eq!(after, before, "{left}");
    }
}

/// UPG-10: the settings of an upgraded home can lose `format.json`.
#[test]
fn a_home_without_its_marker_keeps_its_new_stores() {
    for (release, pot) in [("2.0.0", POT_1), ("2.1.0", POT_3)] {
        let dir = home(release);
        let marker = dir.path().join(FORMAT_FILE);
        let old_marker = fs::read(&marker).ok();
        upgrade(dir.path(), None, &no_env).unwrap();
        let new_marker = fs::read(&marker).unwrap();
        let payload = serde_json::json!({ "summary": "Something new" });
        ask(dir.path(), pot, "inbox_add", payload);
        let count = || {
            let whole = ask(dir.path(), pot, "data_plane_status", serde_json::json!({}));
            whole["counts"].clone()
        };
        let before = count();

        // Lost, and replaced with one that is older than the stores.
        for stale in [None, old_marker] {
            match stale {
                Some(old) => fs::write(&marker, old).unwrap(),
                None => fs::remove_file(&marker).unwrap(),
            }
            for refused in [
                upgrade(dir.path(), None, &no_env).unwrap_err(),
                restore(dir.path()).unwrap_err(),
                stores_folder(dir.path()).unwrap_err(),
            ] {
                assert_eq!(refused.code, "home_format_lost", "{release}");
            }
            fs::write(&marker, &new_marker).unwrap();
            assert_eq!(count(), before, "{release}");
        }
    }
}

/// UPG-10: a home that never had old stores can lose `format.json` too.
#[test]
fn a_new_home_without_its_marker_keeps_its_stores() {
    let dir = tempfile::tempdir().unwrap();
    let payload = serde_json::json!({ "summary": "Something new" });
    ask(dir.path(), POT_1, "inbox_add", payload);
    fs::remove_file(dir.path().join(FORMAT_FILE)).unwrap();
    let before = files(dir.path());
    for refused in [
        upgrade(dir.path(), None, &no_env).unwrap_err(),
        restore(dir.path()).unwrap_err(),
        stores_folder(dir.path()).unwrap_err(),
    ] {
        assert_eq!(refused.code, "home_format_lost");
    }
    assert_eq!(files(dir.path()), before);
}

/// UPG-4: an upgrade that stops between its stores and its marker starts again.
#[test]
fn stores_that_were_never_used_are_made_again() {
    let dir = home("2.1.0");
    let home = &fs::canonicalize(dir.path()).unwrap();
    drop(Attempt::convert(home, home, 3, None, &no_env).unwrap());
    fs::rename(home.join(PARTIAL), home.join(STORES)).unwrap();
    let report = upgrade(home, None, &no_env).unwrap().unwrap();
    assert_eq!(report.claims, 9);
}

/// UPG-8: a damaged backup never replaces the new stores.
#[test]
fn a_restore_needs_every_file_of_the_backup() {
    type Damage = fn(&Path);
    let damages: [(&str, Damage); 4] = [
        ("missing", |file| fs::remove_file(file).unwrap()),
        ("cut", |file| fs::write(file, b"{").unwrap()),
        ("a folder", |file| {
            fs::remove_file(file).unwrap();
            fs::create_dir(file).unwrap();
        }),
        ("other", |file| {
            let mut bytes = fs::read(file).unwrap();
            bytes.push(b'\n');
            fs::write(file, bytes).unwrap();
        }),
    ];
    for name in ["graph.json", "graph_inbox.json", "pots.json", FORMAT_FILE] {
        for (what, damage) in damages {
            let dir = home_with_backup("2.1.0");
            let backup = upgrade(dir.path(), None, &no_env)
                .unwrap()
                .unwrap()
                .backup
                .unwrap();
            damage(&backup.join(name));
            let before = files(dir.path());
            let refused = restore(dir.path()).unwrap_err();
            assert_eq!(refused.code, "backup_damaged", "{name} is {what}");
            assert_eq!(files(dir.path()), before, "{name} is {what}");
            assert!(stores_folder(dir.path()).is_ok());
        }
    }
}

/// UPG-10: a file that the old home did not have is damage too.
#[test]
fn a_restore_refuses_files_that_the_old_home_did_not_have() {
    // Without settings, only the environment says where the graph is.
    let env = |name: &str| (name == "CONTEXT_ENGINE_BACKEND").then(|| "embedded".to_owned());
    for (name, added) in [
        (FORMAT_FILE, &br#"{"format":4}"#[..]),
        (CONFIG_FILENAME, b"{}"),
        ("graph_inbox.json", b"[]"),
        ("graph_plans.sqlite-wal", b"a write"),
        ("resources/pot-new/meta.json", b"{}"),
    ] {
        let dir = home_with_backup("2.0.0");
        remove(&dir.path().join(name)).unwrap();
        let old = files(dir.path());
        let backup = upgrade(dir.path(), None, &env)
            .unwrap()
            .unwrap()
            .backup
            .unwrap();
        fs::create_dir_all(backup.join(name).parent().unwrap()).unwrap();
        fs::write(backup.join(name), added).unwrap();
        let before = files(dir.path());
        let refused = restore(dir.path()).unwrap_err();
        assert_eq!(refused.code, "backup_damaged", "{name}");
        assert_eq!(files(dir.path()), before, "{name}");
        fs::remove_file(backup.join(name)).unwrap();
        restore(dir.path()).unwrap();
        assert_eq!(files(dir.path()), old, "{name}");
    }
}

/// UPG-10: the pot had documents already, so only the new one is damage.
#[test]
fn a_restore_refuses_a_document_added_beside_the_old_ones() {
    let dir = home_with_backup("2.1.0");
    let report = upgrade(dir.path(), None, &no_env).unwrap().unwrap();
    let backup = report.backup.unwrap();
    let pot = backup.join("resources").join(pot_dir_name(POT_3));
    assert!(pot.join("runbook/meta.json").is_file());
    sources::copy(&pot.join("runbook"), &pot.join("extra")).unwrap();
    let before = files(dir.path());
    let refused = restore(dir.path()).unwrap_err();
    assert_eq!(refused.code, "backup_damaged");
    assert!(refused.message.contains("/extra/"), "{}", refused.message);
    assert_eq!(files(dir.path()), before);
}

/// UPG-10: a look at the backup, or an old release that ran since, is no damage.
#[test]
fn a_restore_allows_files_without_old_data() {
    let dir = home_with_backup("2.1.0");
    let report = upgrade(dir.path(), None, &no_env).unwrap().unwrap();
    let backup = report.backup.unwrap();
    fs::write(backup.join("graph_plans.sqlite-shm"), b"index").unwrap();
    fs::write(backup.join("graph_plans.sqlite-wal"), b"").unwrap();
    fs::write(dir.path().join("nudge_sessions.json"), b"{}").unwrap();
    restore(dir.path()).unwrap();
}

/// UPG-8: a restore that stopped goes on, and still checks what it moved.
#[test]
fn a_restore_that_stopped_goes_on() {
    let expected = files(home_with_backup("2.1.0").path()).into_keys();
    let expected: BTreeSet<_> = expected.collect();
    for moved in 0..=OLD.len() {
        let dir = home_with_backup("2.1.0");
        let backup = upgrade(dir.path(), None, &no_env)
            .unwrap()
            .unwrap()
            .backup
            .unwrap();
        let Found::Current(mut marker) = find(dir.path()).unwrap() else {
            panic!("it was upgraded");
        };
        marker.upgrade.as_mut().unwrap().restoring = true;
        marker.write(dir.path()).unwrap();
        for (name, ..) in &OLD[..moved] {
            let (here, there) = (dir.path().join(name), backup.join(name));
            if there.exists() {
                remove(&here).unwrap();
                fs::rename(there, here).unwrap();
            }
        }
        assert_eq!(
            stores_folder(dir.path()).unwrap_err().code,
            "restore_unfinished"
        );
        let graph = dir.path().join("graph.json");
        if graph.is_file() {
            let whole = fs::read(&graph).unwrap();
            fs::write(&graph, b"{").unwrap();
            assert_eq!(restore(dir.path()).unwrap_err().code, "backup_damaged");
            fs::write(&graph, whole).unwrap();
        }
        restore(dir.path()).unwrap();
        let found: BTreeSet<_> = files(dir.path()).into_keys().collect();
        assert_eq!(found, expected, "after {moved}");
    }
}

/// UPG-8: the stores say which pots there are, also without the catalog.
#[test]
fn a_restore_sees_a_pot_that_the_catalog_lost() {
    let dir = home_with_backup("2.1.0");
    upgrade(dir.path(), None, &no_env).unwrap();
    let catalog = LocalPotCatalog::new(dir.path());
    let before = fs::read(catalog.path()).unwrap();
    let (fresh, _) = catalog.create("fresh", true).unwrap();
    let payload = serde_json::json!({ "summary": "Something new" });
    ask(dir.path(), &fresh.pot_id, "inbox_add", payload);
    assert_eq!(restore(dir.path()).unwrap_err().code, "home_has_new_writes");

    let known = fs::read(catalog.path()).unwrap();
    for lost in [None, Some(Vec::new()), Some(before)] {
        match lost {
            Some(bytes) => fs::write(catalog.path(), bytes).unwrap(),
            None => fs::remove_file(catalog.path()).unwrap(),
        }
        let refused = restore(dir.path()).unwrap_err();
        assert_eq!(refused.code, "catalog_incomplete");
    }
    fs::write(catalog.path(), known).unwrap();
    let items = ask(
        dir.path(),
        &fresh.pot_id,
        "inbox_list",
        serde_json::json!({}),
    );
    assert!(items.to_string().contains("Something new"), "{items}");
}

/// UPG-11: the pots of the new home do not stay beside the old graph.
#[test]
fn a_restore_puts_the_pots_and_settings_of_the_old_home_back() {
    let dir = home_with_backup("2.1.0");
    let before = files(dir.path());
    upgrade(dir.path(), None, &no_env).unwrap();
    let catalog = LocalPotCatalog::new(dir.path());
    catalog.create("added", true).unwrap();
    let changed = fs::read(catalog.path()).unwrap();

    let restored = restore(dir.path()).unwrap();
    assert_eq!(files(dir.path()), before);
    let kept = restored.set_aside.iter();
    let kept: Vec<_> = kept.map(|path| fs::read(path).unwrap()).collect();
    assert!(kept.contains(&changed), "{:?}", restored.set_aside);
}

/// UPG-3: the server of the home that this one is a copy of has the last writes,
/// and saves them there.
#[cfg(unix)]
#[test]
fn a_copy_of_a_home_whose_graph_server_runs_is_refused() {
    use std::os::unix::process::CommandExt;

    let (first, copy) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let mut server = std::process::Command::new("sleep")
        .arg0("redis-server")
        .arg("60")
        .spawn()
        .unwrap();
    let pid_file = first.path().join("redis.pid");
    fs::write(&pid_file, server.id().to_string()).unwrap();
    let settings = serde_json::json!({
        "pidfile": pid_file, "unixsocket": first.path().join("none"), "dbdir": first.path(),
    });
    let refused = |home: &Path| {
        let file = home.join("falkordb.db");
        fs::write(sources::beside(&file, ".settings"), settings.to_string()).unwrap();
        alive::stop_graph_server(&file).unwrap_err().code
    };
    let codes = [refused(copy.path()), refused(first.path())];
    let is_alive = server.try_wait().unwrap().is_none();
    server.kill().unwrap();
    server.wait().unwrap();
    assert!(is_alive);
    // Nobody answers for the first one, so somebody else can use it.
    assert_eq!(codes, ["old_graph_unsaved", "home_in_use"]);
}

/// UPG-12: `config set` of this release moves the settings into `global`.
#[test]
fn an_upgrade_finds_the_graph_in_both_layouts_of_the_settings() {
    let dir = home("2.0.0");
    let path = dir.path().join(CONFIG_FILENAME);
    let before = fs::read(&path).unwrap();
    let refused = ConfigStore::new(dir.path()).set("embedder", "local", None);
    let refused = UpgradeError::from(refused.unwrap_err());
    assert_eq!(refused.code, "home_needs_upgrade");
    assert_eq!(fs::read(&path).unwrap(), before);

    let flat: Value = serde_json::from_slice(&before).unwrap();
    fs::write(&path, serde_json::json!({ "global": flat }).to_string()).unwrap();
    let report = upgrade(dir.path(), None, &no_env).unwrap().unwrap();
    assert_eq!((report.entities, report.claims), (5, 3));
    let settings = ConfigStore::new(dir.path());
    let backend = settings.resolve("backend", None, None).unwrap().value;
    assert_eq!(backend.as_deref(), Some("lmdb"));
    settings.set("profile", "local", None).unwrap();
}

/// UPG-12: the graph that the settings name is not there, and another one is.
#[test]
fn an_upgrade_asks_which_graph_is_meant() {
    let dir = home("2.0.0");
    let settings = br#"{"backend":"ladybug"}"#;
    fs::write(dir.path().join(CONFIG_FILENAME), settings).unwrap();
    let before = files(dir.path());
    let refused = upgrade(dir.path(), None, &no_env).unwrap_err();
    assert_eq!(refused.code, "old_graph_unclear");
    assert_eq!(files(dir.path()), before);
    let env = |name: &str| (name == "CONTEXT_ENGINE_BACKEND").then(|| "embedded".to_owned());
    let report = upgrade(dir.path(), None, &env).unwrap().unwrap();
    assert_eq!(report.claims, 3);

    // These have no claims to choose, so they are no reason to ask.
    for text in [r#"{"graph_revisions":{"one":7}}"#, "damaged"] {
        let dir = home("2.0.0");
        fs::write(dir.path().join(CONFIG_FILENAME), settings).unwrap();
        fs::write(dir.path().join("graph.json"), text).unwrap();
        let report = upgrade(dir.path(), None, &no_env).unwrap().unwrap();
        let only = &report.only_in_backup;
        assert!(
            only.iter().any(|one| one.starts_with("graph.json")),
            "{only:?}"
        );
    }
}

/// The reader runs in another folder than the command that names it.
#[cfg(unix)]
#[test]
fn a_relative_reader_is_found_from_every_folder() {
    use std::os::unix::fs::{symlink, PermissionsExt};
    let folder = tempfile::tempdir_in(".").unwrap();
    let here = std::env::current_dir().unwrap();
    let folder = folder.path().strip_prefix(&here).unwrap_or(folder.path());
    let real = folder.join("real");
    fs::write(&real, "#!/bin/sh\n").unwrap();
    fs::set_permissions(&real, fs::Permissions::from_mode(0o755)).unwrap();
    symlink("real", folder.join("python")).unwrap();
    let found = sources::find_reader(Some(&folder.join("python")), "anything").unwrap();
    assert!(
        found.is_absolute() && found.ends_with("python"),
        "{found:?}"
    );
}
