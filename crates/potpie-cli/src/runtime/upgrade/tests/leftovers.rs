//! UPG-17: the backup of a Python release stays while anything is only there.

use potpie_core::claims::ClaimRow;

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
    write(home, "index/resources.sqlite3");
    write(home, "index/qdrant/meta.json");
    let locks = format!("resources/.locks/{}", pot_dir_name(POT_3));
    write(home, &format!("{locks}/pot.lock"));
    write(home, &format!("{locks}/runbook.lock"));
    let own = format!("resources/{}", pot_dir_name(POT_3));
    write(home, &format!("{own}/runbook/.versions/.DS_Store"));
    fs::write(home.join("ladybug.db.wal"), b"").unwrap();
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

/// The graph of a backend that the settings do not name. Release 2.0.2 made an
/// empty one beside any other backend, and only that one can go.
#[cfg(unix)]
#[test]
fn a_backup_stays_while_another_graph_has_something() {
    let outside = tempfile::tempdir().unwrap();
    let reader = paths::reader(outside.path());
    let empty = serde_json::json!({
        "schema_version": 1, "rows": [], "labels": [], "entity_properties": [],
        "graph_revisions": {}, "mutation_receipts": [],
        "graph_journal": { "type": "map", "value": {} },
    });
    let with = |name: &str, value: Value| {
        let mut graph = empty.clone();
        graph[name] = value;
        graph.to_string()
    };
    let pots = serde_json::json!({ "type": "map", "value": { POT_3: {} } });
    let journal = serde_json::json!({ "type": "map", "value": { "entries": pots } });
    let texts = [
        (true, empty.to_string()),
        (true, "{}".to_owned()),
        (
            false,
            with("partial", serde_json::json!(["2 nodes OwnNote"])),
        ),
        (
            false,
            with("graph_revisions", serde_json::json!({ POT_3: 7 })),
        ),
        (false, with("mutation_receipts", serde_json::json!([{}]))),
        (false, with("graph_journal", journal)),
        (false, "{\"rows\": [".to_owned()),
    ];
    for other in ["context_graph/ladybug.db", "graph.json"] {
        for (is_empty, text) in &texts {
            let dir = home("2.1.0");
            let home = dir.path();
            let settings = |backend: &str| {
                let settings = serde_json::json!({ "backend": backend }).to_string();
                fs::write(home.join(CONFIG_FILENAME), settings).unwrap();
            };
            fs::create_dir_all(home.join("context_graph")).unwrap();
            if other == "graph.json" {
                let used = home.join("context_graph/ladybug.db");
                fs::rename(home.join("graph.json"), used).unwrap();
                settings("ladybug");
            } else {
                settings("embedded");
            }
            fs::write(home.join(other), text).unwrap();
            let report = upgrade(home, Some(&reader), &no_env).unwrap().unwrap();
            assert_eq!(report.claims, 9, "{other}: {text}");
            let only = &report.only_in_backup;
            if *is_empty {
                assert_eq!(*only, Vec::<String>::new(), "{other}: {text}");
                assert_no_backup(home);
                continue;
            }
            let expected = format!("{other}, the graph of another backend");
            assert_eq!(*only, [expected], "{other}: {text}");
            let kept = fs::read_to_string(report.backup.as_ref().unwrap().join(other));
            assert_eq!(kept.unwrap(), *text);
        }
    }
}

/// The revision counters of documents. Some belong to no document or pot that
/// is there, and the new stores have those too.
#[test]
fn a_backup_stays_while_a_revision_counter_was_not_read() {
    let own = pot_dir_name(POT_3);
    let cases: [(&str, bool, &[u8]); 12] = [
        // A counter of a document that was deleted, and of a pot that is gone.
        ("{own}/gone.txt", false, b"7"),
        ("lost-pot-0123456789abcdef/gone.txt", false, b" 7\n"),
        // An import that stopped before the counter got its name.
        (
            "{own}/gone.tmp.0123456789abcdef0123456789abcdef",
            false,
            b"7",
        ),
        ("{own}/gone.txt.lock", false, b""),
        ("{own}/gone.txt", true, b"seven"),
        ("{own}/gone.txt", true, b"4294967296"),
        ("{own}/gone.txt", true, b"\xff\xfe7"),
        ("{own}/notes.json", true, b"{}"),
        ("{own}/notes.tmp.json", true, b"{}"),
        ("{own}/more.txt/deep", true, b"7"),
        (".hidden/gone.txt", true, b"7"),
        ("stray.txt", true, b"7"),
    ];
    for (name, kept, text) in cases {
        let name = format!(
            "resources/.revision-counters/{}",
            name.replace("{own}", &own)
        );
        let dir = home("2.1.0");
        let home = dir.path();
        fs::create_dir_all(home.join(&name).parent().unwrap()).unwrap();
        fs::write(home.join(&name), text).unwrap();
        let report = upgrade(home, None, &no_env).unwrap().unwrap();
        let only = &report.only_in_backup;
        if kept {
            assert_eq!(only.len(), 1, "{name}: {only:?}");
            let named = only[0]
                .strip_suffix(", which the upgrade did not read")
                .unwrap();
            assert!(name.starts_with(&slashed(named)), "{name}: {only:?}");
            assert_eq!(fs::read(report.backup.unwrap().join(&name)).unwrap(), text);
            continue;
        }
        assert_eq!(*only, Vec::<String>::new(), "{name}");
        assert_no_backup(home);
        if name.ends_with("gone.txt") {
            let pot = match name.contains(&own) {
                true => POT_3,
                false => "lost-pot-0123456789abcdef",
            };
            let root = home.join("stores/documents");
            let texts = SqliteResourceStore::open(root, LocalStoreOptions::default()).unwrap();
            let highest = texts.highest(&PotId(pot.to_owned())).unwrap();
            assert!(highest.contains(&("gone".to_owned(), 7)), "{name}");
        }
    }
}

#[test]
fn a_backup_stays_while_something_is_only_there() {
    let resources = format!("resources/{}", pot_dir_name(POT_3));
    let stray = format!("{resources}/runbook/scale/0009.txt");
    let loose = format!("{resources}/notes.txt");
    let old_graph = "context_graph/falkordb.db.before";
    // Only the folder of a document has revisions in `.versions`.
    let in_section = format!("{resources}/runbook/scale/.versions/notes.txt");
    // A revision is a folder there.
    let no_revision = format!("{resources}/runbook/.versions/notes.txt");
    // An import leaves folders with such names, and no file.
    let not_left = format!("{resources}/.runbook.trash.txt");
    let counters = format!("resources/.revision-counters/{}", pot_dir_name(POT_3));
    let in_counters = format!("{counters}/old.lock");
    let own_locks = format!("resources/.locks/{}", pot_dir_name(POT_3));
    let among_locks = format!("{own_locks}/notes.txt");
    let below_locks = format!("{own_locks}/.versions/notes.txt");
    type Change<'a> = &'a dyn Fn(&Path);
    let cases: [(&str, Change<'_>); 24] = [
        // A log without its database, which can be all that is left of it.
        ("ladybug.db.wal", &|home| write(home, "ladybug.db.wal")),
        ("graph_plans.sqlite-wal", &|home| {
            let plans = home.join("graph_plans.sqlite");
            fs::rename(&plans, home.join("graph_plans.sqlite-wal")).unwrap();
        }),
        (&among_locks, &|home| write(home, &among_locks)),
        (&below_locks, &|home| write(home, &below_locks)),
        ("resources/.locks/notes.txt", &|home| {
            write(home, "resources/.locks/notes.txt")
        }),
        // A folder is no lock and no settings, whatever its name is.
        ("context_graph/old.settings", &|home| {
            write(home, "context_graph/old.settings/notes.txt")
        }),
        ("index/old.lock", &|home| {
            write(home, "index/old.lock/notes.txt")
        }),
        (&in_counters, &|home| {
            write(home, &format!("{in_counters}/notes.txt"))
        }),
        ("resources/.old.pid", &|home| {
            write(home, "resources/.old.pid/notes.txt")
        }),
        ("resources/.revision-counters/.old.sock", &|home| {
            write(home, "resources/.revision-counters/.old.sock/notes.txt")
        }),
        ("resources/.locks/old.lock/notes.txt", &|home| {
            write(home, "resources/.locks/old.lock/notes.txt")
        }),
        ("context_graph/custom.db", &|home| {
            write(home, "context_graph/custom.db")
        }),
        ("index/custom.db", &|home| write(home, "index/custom.db")),
        ("0009.txt", &|home| write(home, &stray)),
        (&in_section, &|home| write(home, &in_section)),
        (&no_revision, &|home| write(home, &no_revision)),
        (&not_left, &|home| write(home, &not_left)),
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
        // The comparison after the restore has to see it.
        assert!(
            before.keys().any(|name| name.contains(expected)),
            "{expected}"
        );
        let report = upgrade(home, None, &no_env).unwrap().unwrap();
        let only = &report.only_in_backup;
        assert_eq!(only.len(), 1, "{expected}: {only:?}");
        assert!(slashed(&only[0]).contains(expected), "{expected}: {only:?}");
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
    let cases: [(&str, Write<'_>); 3] = [
        ("rollback_previews.sqlite", &|home| {
            let previews = rusqlite::Connection::open(home.join("rollback_previews.sqlite"));
            let add = "INSERT INTO one VALUES (1)";
            previews.unwrap().execute(add, []).unwrap();
        }),
        ("context_graph/ladybug.db", &|home| {
            write(home, "context_graph/ladybug.db")
        }),
        ("resources/.locks/notes.txt", &|home| {
            write(home, "resources/.locks/notes.txt")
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
        // An old daemon makes locks on a read too. They are no late write.
        write(home, "resources/.locks/another-pot/pot.lock");
        let before = fs::read(home.join(name)).unwrap();
        let report = attempt.switch(None, &no_env).unwrap();
        assert_eq!(report.late_writes, [name]);
        assert_eq!(report.only_in_backup.len(), 1, "{name}");
        let only = slashed(&report.only_in_backup[0]);
        assert!(only.contains(name), "{name}: {only}");
        // The old stores were converted again, but not this file.
        let said = report.summary();
        let again = format!("the upgrade converted the old stores again: {name}");
        assert!(said.contains(&again), "{said}");
        assert_eq!(fs::read(report.backup.unwrap().join(name)).unwrap(), before);
        assert!(slashed(&kept_backup(home).unwrap()).contains(name));
    }
}

/// UPG-6: the comparison comes before the switch. It sees a lost legacy record,
/// and the pots that `pots.json` does not list.
#[test]
fn new_stores_that_lost_something_do_not_replace_an_old_home() {
    let lost = "lost-pot-0123456789abcdef";
    for (kind, pot, only_legacy) in [
        ("graphs", POT_3, false),
        ("graphs", POT_3, true),
        ("graphs", NO_POT, false),
        ("documents", POT_3, false),
        ("documents", lost, false),
    ] {
        let dir = home("2.1.0");
        let home = &fs::canonicalize(dir.path()).unwrap();
        let resources = home.join("resources");
        sources::copy(&resources.join(pot_dir_name(POT_3)), &resources.join(lost)).unwrap();
        let path = home.join("graph.json");
        let mut graph: Value = read_json(&path).unwrap().unwrap();
        graph["strays"] = serde_json::json!([{ "kind": "claim" }]);
        fs::write(&path, graph.to_string()).unwrap();
        let attempt = Attempt::convert(home, home, 3, None, &no_env).unwrap();
        attempt.compare().unwrap();
        let folder = home.join(PARTIAL).join(kind);
        fs::remove_dir_all(folder.join(pot_dir_name(pot))).unwrap();
        if only_legacy {
            let mut whole = attempt.pots[pot].0.clone();
            whole.legacy.pop_last().unwrap();
            let graphs = LmdbStore::open(folder, LocalStoreOptions::default()).unwrap();
            graphs.adopt(&PotId(pot.to_owned()), &whole).unwrap();
        }
        let refused = attempt.compare().unwrap_err();
        assert_eq!(refused.code, "upgrade_incomplete", "{kind}: {refused}");
        assert!(refused.message.contains(pot), "{refused}");
        assert!(matches!(find(home).unwrap(), Found::Old(3)));
    }
}

/// UPG-6: nothing that a caller reads shows these, but later writes and
/// searches use them.
#[test]
fn damage_that_no_read_shows_stops_the_upgrade() {
    type Damage = fn(&Path, &WholePot);
    let damages: [(&str, Damage); 4] = [
        // `claim_by_record_id` gives the number of the claim.
        ("graphs", |pot, whole| {
            entry(pot, &whole.claims[0].record_id, 4)
        }),
        // `plan_reservations` gives the plan that owns the key.
        ("graphs", |pot, whole| {
            let mut plans = whole.plans.iter().map(|(plan, _)| plan);
            let plan = plans.find(|plan| plan.reserves_idempotency).unwrap();
            let key = plan.idempotency_key.as_ref().unwrap();
            entry(pot, key, plan.plan_id.as_str().len());
        }),
        ("documents", |pot, _| {
            sql(pot, "UPDATE documents SET changed = changed + 1")
        }),
        ("documents", |pot, _| {
            sql(pot, "UPDATE words_docsize SET sz = x'000000'")
        }),
    ];
    /// Changes the last byte of the value under `key` that has `size` bytes. In
    /// a page of LMDB, the size of the key, the key and the value come together.
    fn entry(pot: &Path, key: &str, size: usize) {
        let file = pot.join("data.mdb");
        let mut bytes = fs::read(&file).unwrap();
        let mut stored = (key.len() as u16).to_le_bytes().to_vec();
        stored.extend(key.as_bytes());
        let places = bytes.windows(stored.len()).enumerate();
        let places = places.filter(|(_, found)| *found == stored);
        let places: Vec<_> = places.map(|(at, _)| at).collect();
        assert!(!places.is_empty(), "{key}");
        for at in places {
            bytes[at + stored.len() + size - 1] ^= 1;
        }
        fs::write(&file, bytes).unwrap();
    }
    fn sql(pot: &Path, sql: &str) {
        let database = rusqlite::Connection::open(pot.join("documents.sqlite")).unwrap();
        assert!(database.execute(sql, []).unwrap() > 0);
    }
    for (at, (kind, damage)) in damages.into_iter().enumerate() {
        let dir = home("2.1.0");
        let home = &fs::canonicalize(dir.path()).unwrap();
        let attempt = Attempt::convert(home, home, 3, None, &no_env).unwrap();
        let (pot, old) = &attempt.pots[POT_3];
        damage(
            &home.join(PARTIAL).join(kind).join(pot_dir_name(POT_3)),
            pot,
        );
        {
            let stores = home.join(PARTIAL);
            let options = LocalStoreOptions::default();
            let graphs = LmdbStore::open(stores.join("graphs"), options).unwrap();
            let texts = SqliteResourceStore::open(stores.join("documents"), options).unwrap();
            let pot_id = PotId(POT_3.to_owned());
            assert_eq!(graphs.whole(&pot_id).unwrap(), *pot, "{at}");
            assert_eq!(texts.export(&pot_id).unwrap(), old.documents, "{at}");
        }
        let refused = attempt.compare().unwrap_err();
        assert_eq!(refused.code, "upgrade_incomplete", "{at}: {refused}");
        assert!(refused.message.contains(kind), "{at}: {refused}");
    }
}

/// UPG-6: the comparison relies on this. A write that is not the same twice
/// would stop every upgrade.
#[test]
fn two_writes_of_the_same_pots_give_the_same_files() {
    let dir = home("2.1.0");
    let home = &fs::canonicalize(dir.path()).unwrap();
    let attempt = Attempt::convert(home, home, 3, None, &no_env).unwrap();
    let again = write_stores(&home.join("again"), &attempt.pots, |_, _, _| Ok(())).unwrap();
    assert_eq!(again, attempt.switched.start);
    let kinds = ["graphs", "documents"].map(|kind| (home.join(PARTIAL).join(kind), kind));
    for (new, kind) in kinds {
        let again = home.join("again").join(kind);
        assert_eq!(difference(&new, &again).unwrap(), None, "{kind}");
        // A file more, and one less, are differences too.
        fs::write(new.join("more"), b"").unwrap();
        assert_eq!(difference(&new, &again).unwrap(), Some(new.join("more")));
        assert_eq!(difference(&again, &new).unwrap(), Some(again.join("more")));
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

/// The old home has records that the new stores can hold only in part, or that
/// the conversion had to choose between.
#[test]
fn a_backup_stays_while_a_record_is_not_whole_in_the_new_stores() {
    fn change(home: &Path, name: &str, change: impl FnOnce(&mut Value)) {
        let path = home.join(name);
        let mut file: Value = read_json(&path).unwrap().unwrap();
        change(&mut file);
        fs::write(&path, file.to_string()).unwrap();
    }
    fn json_plan(home: &Path, differs: bool) {
        let database = rusqlite::Connection::open(home.join("graph_plans.sqlite")).unwrap();
        let sql = "SELECT record FROM plans ORDER BY plan_id LIMIT 1";
        let text: String = database.query_row(sql, [], |row| row.get(0)).unwrap();
        let mut plan: Value = serde_json::from_str(&text).unwrap();
        if differs {
            plan["detail"] = "only here".into();
        }
        let (pot, id) = (plan["pot_id"].clone(), plan["plan_id"].clone());
        let (pot, id) = (pot.as_str().unwrap(), id.as_str().unwrap());
        let plans = serde_json::json!({ "plans": { pot: { id: plan } } });
        fs::write(home.join("graph_plans.json"), plans.to_string()).unwrap();
    }
    fn shared_id(home: &Path, uuids: [&str; 2]) {
        change(home, "graph.json", |graph| {
            let entities = graph["entity_properties"].as_array_mut().unwrap();
            assert_eq!(entities[0][0], entities[1][0]);
            for (one, uuid) in entities.iter_mut().zip(uuids) {
                one[2]["record_id"] = "shared".into();
                one[2]["uuid"] = uuid.into();
            }
        });
    }
    fn twice(home: &Path, list: &str, differs: bool) {
        change(home, "graph.json", |graph| {
            let list = graph[list].as_array_mut().unwrap();
            let mut one = list[0].clone();
            match &mut one[2] {
                Value::Array(labels) if differs => labels.push("Another".into()),
                Value::Object(own) if differs => drop(own.insert("note".into(), 1.into())),
                _ => {}
            }
            list.push(one);
        });
    }
    fn property(home: &Path, name: &str, text: &str) {
        let path = home.join("graph.json");
        change(home, "graph.json", |graph| {
            graph["rows"][0]["properties"][name] = "HERE".into();
        });
        let graph = fs::read_to_string(&path).unwrap();
        fs::write(&path, graph.replace("\"HERE\"", text)).unwrap();
    }
    type Change<'a> = &'a dyn Fn(&Path);
    let cases: [(Option<&str>, Change<'_>); 15] = [
        (Some("shared"), &|home| shared_id(home, ["first", "second"])),
        (None, &|home| shared_id(home, ["same", "same"])),
        (Some("two versions of the plan"), &|home| {
            json_plan(home, true)
        }),
        (None, &|home| json_plan(home, false)),
        (Some("two versions of the entity"), &|home| {
            twice(home, "labels", true)
        }),
        (None, &|home| twice(home, "labels", false)),
        (Some("two versions of the entity"), &|home| {
            twice(home, "entity_properties", true)
        }),
        (None, &|home| twice(home, "entity_properties", false)),
        // The upgrade takes the name only for a truth that it does not know.
        (None, &|home| property(home, "legacy_truth", "\"own\"")),
        (Some("legacy_truth"), &|home| {
            property(home, "legacy_truth", "\"own\"");
            change(home, "graph.json", |graph| {
                graph["rows"][0]["truth"] = "unheard".into();
            });
        }),
        // The first integer that does not fit, on both sides of zero.
        (Some("graph.json"), &|home| {
            property(home, "n", "18446744073709551616")
        }),
        (Some("graph.json"), &|home| {
            property(home, "n", "-9223372036854775809")
        }),
        (None, &|home| {
            property(home, "n", "[18446744073709551615, -9223372036854775808]")
        }),
        // Text and floats keep all that they say.
        (None, &|home| {
            property(
                home,
                "n",
                "[\"18446744073709551616\", 0.12345678901234567, 1e300]",
            )
        }),
        (Some("graph.json, which was not there"), &|home| {
            fs::remove_file(home.join("graph.json")).unwrap()
        }),
    ];
    for (at, (expected, change)) in cases.into_iter().enumerate() {
        let dir = home("2.1.0");
        let home = dir.path();
        change(home);
        let report = upgrade(home, None, &no_env).unwrap().unwrap();
        let only = &report.only_in_backup;
        assert_eq!(
            only.len(),
            usize::from(expected.is_some()),
            "{at}: {only:?}"
        );
        if let Some(expected) = expected {
            assert!(only[0].contains(expected), "{at}: {only:?}");
            assert!(kept_backup(home).unwrap().contains(&only[0]), "{at}");
        }
    }
}

/// UPG-14: names that this release does not know, and an ID that two claims
/// share, are in the new stores, so nothing keeps the backup.
#[test]
fn unknown_names_and_shared_claim_ids_are_kept() {
    let dir = home("2.1.0");
    let path = dir.path().join("graph.json");
    let mut graph: Value = read_json(&path).unwrap().unwrap();
    let shared = graph["rows"][0]["record_id"].clone();
    graph["rows"][1]["record_id"] = shared.clone();
    // Each has something of its own that its new row cannot hold.
    graph["rows"][0]["uuid"] = "first".into();
    graph["rows"][1]["uuid"] = "second".into();
    graph["rows"][1]["truth"] = "hearsay".into();
    graph["labels"][0][2] = serde_json::json!(["Gadget", "Fix"]);
    let fact = graph["rows"][1]["fact"].as_str().unwrap().to_owned();
    fs::write(&path, graph.to_string()).unwrap();
    let report = upgrade(dir.path(), None, &no_env).unwrap().unwrap();
    assert_eq!(report.only_in_backup, Vec::<String>::new());

    let graphs = dir.path().join("stores/graphs");
    let graphs = LmdbStore::open(graphs, LocalStoreOptions::default()).unwrap();
    let whole = graphs.whole(&PotId(POT_3.to_owned())).unwrap();
    let is_second = |one: &&ClaimRow| one.properties.contains_key("legacy_record_id");
    let second = whole.claims.iter().find(is_second).unwrap();
    assert_eq!(second.properties["legacy_record_id"], shared);
    assert_eq!(second.properties["legacy_truth"], "hearsay");
    assert_eq!(second.fact.as_deref(), Some(&*fact));
    let uuid = |id: &str| whole.legacy[&format!("claim/{id}")]["uuid"].clone();
    assert_eq!(uuid(shared.as_str().unwrap()), "first");
    assert_eq!(uuid(&second.record_id), "second");
    let key = graph["labels"][0][1].as_str().unwrap();
    let entity = whole.entities.iter().find(|one| one.key.as_str() == key);
    let labels = &entity.unwrap().properties["legacy_labels"];
    assert_eq!(*labels, serde_json::json!(["Gadget"]));
}

/// A record that the conversion cannot read stops it. None is skipped.
#[test]
fn a_record_without_its_id_is_not_skipped() {
    // Old releases read an inbox item by either name of its ID.
    let dir = home("2.1.0");
    let path = dir.path().join("graph_inbox.json");
    let text = fs::read_to_string(&path).unwrap();
    let mut inbox: Value = serde_json::from_str(&text).unwrap();
    let id = "graph-inbox:c3c015b8548a";
    let item = inbox["items"][POT_3][id].as_object_mut().unwrap();
    item.remove("item_id");
    item.insert("inbox_id".into(), id.into());
    fs::write(&path, inbox.to_string()).unwrap();
    let report = upgrade(dir.path(), None, &no_env).unwrap().unwrap();
    assert_eq!(report.inbox_items, 1);

    for name in ["graph_inbox.json", "graph_plans.json"] {
        let dir = home("2.1.0");
        let (list, id) = match name {
            "graph_inbox.json" => ("items", "graph-inbox:c3c015b8548a"),
            _ => ("plans", "one"),
        };
        let record = serde_json::json!({ "pot_id": POT_3, "status": "pending", "summary": "x" });
        let file = serde_json::json!({ list: { POT_3: { id: record } } });
        fs::write(dir.path().join(name), file.to_string()).unwrap();
        let refused = upgrade(dir.path(), None, &no_env).unwrap_err();
        assert_eq!(refused.code, "old_home_unreadable", "{name}");
        assert!(matches!(find(dir.path()).unwrap(), Found::Old(3)));
    }

    let dir = home("2.1.0");
    let path = dir.path().join("graph.json");
    let mut graph: Value = read_json(&path).unwrap().unwrap();
    graph["rows"][0]["retired"] = 1.into();
    fs::write(&path, graph.to_string()).unwrap();
    let refused = upgrade(dir.path(), None, &no_env).unwrap_err();
    assert!(refused.message.contains("retired is 1"), "{refused}");
}
