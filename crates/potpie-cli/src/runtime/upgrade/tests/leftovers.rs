//! UPG-17: the backup of a Python release stays while anything is only there.

use super::*;

fn write(home: &Path, name: &str) {
    let path = home.join(name);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, b"something").unwrap();
}

fn database(home: &Path, name: &str, rows: usize) {
    let database = rusqlite::Connection::open(home.join(name)).unwrap();
    database
        .execute("CREATE TABLE one (id INTEGER)", [])
        .unwrap();
    for row in 0..rows {
        database
            .execute("INSERT INTO one VALUES (?)", [row])
            .unwrap();
    }
}

fn assert_no_backup(home: &Path) {
    assert!(!home.join("backups").exists());
    let marker: Value = read_json(&home.join(FORMAT_FILE)).unwrap().unwrap();
    let names: Vec<_> = marker.as_object().unwrap().keys().collect();
    assert_eq!(names, ["format", "written_by"]);
    assert_eq!(kept_backup(home), None);
    let refused = restore(home).unwrap_err();
    assert_eq!(refused.code, "no_backup");
}

#[test]
fn a_backup_goes_when_the_new_stores_have_everything() {
    let dir = home("2.1.0");
    let home = dir.path();
    // These hold no record: an empty database, locks, and what is made again.
    database(home, "graph_commits.sqlite", 0);
    write(home, "context_graph/falkordb.db.settings");
    write(home, "index/words.db");
    let report = upgrade(home, None, &no_env).unwrap().unwrap();
    assert_eq!((report.claims, report.documents), (9, 1));
    assert_eq!((&report.backup, report.only_in_backup.len()), (&None, 0));
    assert!(report.summary().contains("old stores are deleted"));
    assert_no_backup(home);
    let status = ask(home, POT_3, "data_plane_status", serde_json::json!({}));
    assert_eq!(status["counts"]["claims"], 9, "{status}");
    // An old release still finds something that it cannot open.
    assert!(home.join("graph.json").is_dir());
}

#[test]
fn a_backup_stays_while_something_is_only_there() {
    let resources = format!("resources/{}", pot_dir_name(POT_3));
    let stray = format!("{resources}/runbook/scale/0009.txt");
    let loose = format!("{resources}/notes.txt");
    let old_graph = "context_graph/falkordb.db.before";
    type Change<'a> = &'a dyn Fn(&Path);
    let cases: [(&str, Change<'_>); 8] = [
        ("0009.txt", &|home| write(home, &stray)),
        (&loose, &|home| write(home, &loose)),
        ("resources/loose.txt", &|home| {
            write(home, "resources/loose.txt")
        }),
        (old_graph, &|home| write(home, old_graph)),
        ("context_graph/ladybug.db", &|home| {
            write(home, "context_graph/ladybug.db")
        }),
        ("rollback_previews.sqlite", &|home| {
            database(home, "rollback_previews.sqlite", 1)
        }),
        ("graph_commits.sqlite", &|home| {
            database(home, "graph_commits.sqlite", 1)
        }),
        // The folder of an older revision says that it is the current one.
        ("runbook/.versions/1", &|home| {
            let current = home.join(&resources).join("runbook");
            let older = current.join(".versions/1");
            for name in ["meta.json", "runbook", "restart", "scale"] {
                fs::create_dir_all(&older).unwrap();
                sources::copy(&current.join(name), &older.join(name)).unwrap();
            }
            fs::write(older.join("scale/0000.txt"), "another text").unwrap();
        }),
    ];
    for (expected, change) in cases {
        let dir = home("2.1.0");
        let home = dir.path();
        change(home);
        let before = files(home);
        let report = upgrade(home, None, &no_env).unwrap().unwrap();
        let only = &report.only_in_backup;
        assert_eq!(only.len(), 1, "{expected}: {only:?}");
        assert!(only[0].contains(expected), "{expected}: {only:?}");
        assert!(report.backup.as_ref().unwrap().is_dir(), "{expected}");
        // Setup says so now and each time after that.
        assert!(report.summary().contains(&only[0]));
        assert!(kept_backup(home).unwrap().contains(&only[0]));
        restore(home).unwrap();
        let mut after = files(home);
        after.retain(|name, _| !name.ends_with(".lock"));
        assert_eq!(after, before, "{expected}");
    }
}

/// What belongs to no pot of `pots.json`, and what a new record cannot hold, is
/// in the new stores after the backup is gone (`UPG-14`).
#[test]
fn the_new_stores_give_back_what_the_deleted_backup_had() {
    let dir = home("2.1.0");
    let home = dir.path();
    let lost = "lost-pot-0123456789abcdef";
    let resources = home.join("resources");
    let own = resources.join(pot_dir_name(POT_3));
    sources::copy(&own, &resources.join(lost)).unwrap();
    // The document differs, so that one pot cannot stand for the other.
    fs::write(resources.join(lost).join("runbook/scale/0000.txt"), "lost").unwrap();
    // What two imports left that a kill stopped.
    sources::copy(&own.join("runbook"), &own.join(".runbook.staging.a")).unwrap();
    sources::copy(&own.join("runbook"), &own.join(".runbook.trash.b")).unwrap();
    let stray = serde_json::json!({ "graph": "potpie", "kind": "claim", "properties": { "a": 1 } });
    let path = home.join("graph.json");
    let mut graph: Value = read_json(&path).unwrap().unwrap();
    graph["strays"] = serde_json::json!([stray]);
    fs::write(&path, graph.to_string()).unwrap();
    let receipts = graph["mutation_receipts"].as_array().unwrap();
    let plans = {
        let database = rusqlite::Connection::open(home.join("graph_plans.sqlite")).unwrap();
        let mut rows = database.prepare("SELECT record FROM plans").unwrap();
        let rows = rows.query_map([], |row| row.get::<_, String>(0)).unwrap();
        let plans = rows.map(|one| serde_json::from_str::<Value>(&one.unwrap()).unwrap());
        plans.collect::<Vec<_>>()
    };
    assert!(!receipts.is_empty() && !plans.is_empty());

    let report = upgrade(home, None, &no_env).unwrap().unwrap();
    assert_eq!(report.only_in_backup, Vec::<String>::new());
    assert_no_backup(home);
    let options = LocalStoreOptions::default();
    let graphs = LmdbStore::open(home.join("stores/graphs"), options).unwrap();
    let texts = SqliteResourceStore::open(home.join("stores/documents"), options).unwrap();
    let legacy = |pot: &str| graphs.whole(&PotId(pot.to_owned())).unwrap().legacy;
    let own = legacy(POT_3);
    for (kind, id, all) in [
        ("plan", "plan_id", &plans),
        ("receipt", "mutation_id", receipts),
    ] {
        for one in all {
            let key = format!("{kind}/{}", one[id].as_str().unwrap());
            assert_eq!(own.get(&key), Some(one), "{key}");
        }
    }
    assert_eq!(legacy(NO_POT).into_values().collect::<Vec<_>>(), [stray]);
    let found = texts.export(&PotId(lost.to_owned())).unwrap();
    let scale = found["runbook"][0].texts.get(&("scale".to_owned(), 0));
    assert_eq!(scale.map(String::as_str), Some("lost"));
}

/// A file that the conversion does not read can get a late write too. The
/// upgrade looks at the backup again, and says what only it has now.
#[test]
fn a_late_write_that_the_new_stores_cannot_have_keeps_the_backup() {
    type Write<'a> = &'a dyn Fn(&Path);
    let cases: [(&str, Write<'_>); 2] = [
        ("rollback_previews.sqlite", &|home| {
            let previews = rusqlite::Connection::open(home.join("rollback_previews.sqlite"));
            let add = "INSERT INTO one VALUES (1)";
            previews.unwrap().execute(add, []).unwrap();
        }),
        ("context_graph/ladybug.db", &|home| {
            write(home, "context_graph/ladybug.db")
        }),
    ];
    for (name, late) in cases {
        let dir = home("2.1.0");
        let home = &fs::canonicalize(dir.path()).unwrap();
        database(home, "rollback_previews.sqlite", 0);
        let attempt = Attempt::convert(home, home, 3, None, &no_env).unwrap();
        attempt.compare().unwrap();
        attempt.check().unwrap();
        assert_eq!(attempt.switched.only, Some(Vec::new()));
        late(home);
        let before = fs::read(home.join(name)).unwrap();
        let report = attempt.switch(None, &no_env).unwrap();
        assert_eq!(report.late_writes, [name]);
        assert_eq!(report.only_in_backup.len(), 1, "{name}");
        assert!(report.only_in_backup[0].contains(name), "{name}");
        assert_eq!(fs::read(report.backup.unwrap().join(name)).unwrap(), before);
        assert!(kept_backup(home).unwrap().contains(name));
    }
}

/// UPG-6: the comparison comes before the switch.
#[test]
fn new_stores_that_lost_something_do_not_replace_an_old_home() {
    for kind in ["graphs", "documents"] {
        let dir = home("2.1.0");
        let home = &fs::canonicalize(dir.path()).unwrap();
        let attempt = Attempt::convert(home, home, 3, None, &no_env).unwrap();
        attempt.compare().unwrap();
        fs::remove_dir_all(home.join(PARTIAL).join(kind).join(pot_dir_name(POT_3))).unwrap();
        let refused = attempt.compare().unwrap_err();
        assert_eq!(refused.code, "upgrade_incomplete", "{kind}: {refused}");
        assert!(matches!(find(home).unwrap(), Found::Old(3)));
    }
}

/// The deletion can stop before it starts, in the middle, and before
/// `format.json` says that it is over. Whichever command comes next ends it.
#[test]
fn a_deletion_that_stopped_goes_on() {
    for steps in 0..3 {
        for next in ["setup", "restore", "open"] {
            let at = format!("{next} after {steps}");
            let dir = home("2.1.0");
            let home = &fs::canonicalize(dir.path()).unwrap();
            let mut switched = Attempt::convert(home, home, 3, None, &no_env)
                .unwrap()
                .switched;
            // Something to delete keeps `switch` from deleting the backup.
            switched.only = None;
            let backup = home.join("backups").join(&switched.backup);
            fs::create_dir_all(&backup).unwrap();
            fs::rename(home.join(PARTIAL), home.join(STORES)).unwrap();
            let marker = Marker {
                upgrade: Some(switched),
                ..Marker::new()
            };
            marker.write(home).unwrap();
            finish(home, marker, None, &no_env).unwrap();
            assert!(backup.join("graph.json").is_file());
            let mut marker: Marker = read_json(&home.join(FORMAT_FILE)).unwrap().unwrap();
            marker.upgrade.as_mut().unwrap().deleting = true;
            marker.write(home).unwrap();
            if steps == 1 {
                fs::remove_file(backup.join("graph.json")).unwrap();
            }
            if steps == 2 {
                fs::remove_dir_all(&backup).unwrap();
            }
            match next {
                "setup" => assert_eq!(upgrade(home, None, &no_env), Ok(None), "{at}"),
                "restore" => assert_eq!(restore(home).unwrap_err().code, "no_backup", "{at}"),
                _ => assert!(stores_folder(home).is_ok(), "{at}"),
            }
            assert_no_backup(home);
            let status = ask(home, POT_3, "data_plane_status", serde_json::json!({}));
            assert_eq!(status["counts"]["claims"], 9, "{at}");
        }
    }
}
