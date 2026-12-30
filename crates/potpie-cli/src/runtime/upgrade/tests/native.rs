//! `tests/homes/2.2.0` is a home in format 4. The last writes to its documents
//! are only in the WAL, because the daemon leaves them there.

use potpie_core::document::Revision;
use potpie_store::{Documents, Embedder, ResourceIndex};
use potpie_store_local::adopt::WholePot;

use super::super::native::{convert, upgrade_with};
use super::*;

const POT: &str = "pot_70fe76da878e";

fn graph(stores: &Path) -> WholePot {
    let graphs = LmdbStore::open(stores.join("graphs"), LocalStoreOptions::default()).unwrap();
    graphs.whole(&PotId(POT.to_owned())).unwrap()
}

fn documents(stores: &Path) -> SqliteResourceStore {
    SqliteResourceStore::open(stores.join("documents"), LocalStoreOptions::default()).unwrap()
}

/// Everything that a caller wrote, by way of the stores themselves.
fn stored(stores: &Path) -> (WholePot, Documents) {
    let texts = documents(stores).export(&PotId(POT.to_owned())).unwrap();
    (graph(stores), texts)
}

/// The same of stores in format 4. The store does not read the documents of
/// that format, so this reads its tables. A text holds from the revision
/// `since` until the next one of its place.
fn stored_in_format_4(stores: &Path) -> (WholePot, Documents) {
    let file = stores.join("documents").join(pot_dir_name(POT));
    let database = rusqlite::Connection::open(file.join("documents.sqlite")).unwrap();
    let sql = "SELECT r.slug, r.manifest, t.section, t.seq, t.body
               FROM revisions r JOIN texts t ON t.slug = r.slug AND t.since = (
                   SELECT MAX(since) FROM texts o WHERE o.slug = t.slug
                   AND o.section = t.section AND o.seq = t.seq AND o.since <= r.revision)
               ORDER BY r.slug, r.revision";
    let mut query = database.prepare(sql).unwrap();
    let mut rows = query.query([]).unwrap();
    let mut found = Documents::new();
    while let Some(row) = rows.next().unwrap() {
        let manifest: String = row.get(1).unwrap();
        let manifest = serde_json::from_str(&manifest).unwrap();
        let revisions = found.entry(row.get(0).unwrap()).or_default();
        if revisions.last().is_none_or(|one| one.manifest != manifest) {
            let texts = BTreeMap::new();
            revisions.push(Revision { manifest, texts });
        }
        let place = (row.get(2).unwrap(), row.get(3).unwrap());
        let last = revisions.last_mut().unwrap();
        last.texts.insert(place, row.get(4).unwrap());
    }
    (graph(stores), found)
}

/// Asks with a vector that is there already.
struct Ready(Vec<f32>);

impl Embedder for Ready {
    fn embedder_id(&self) -> &str {
        "hash:v1:384"
    }

    fn dimensions(&self) -> usize {
        self.0.len()
    }

    fn embed(&self, _: &str) -> Result<Vec<f32>, StoreError> {
        Ok(self.0.clone())
    }
}

fn add_item(home: &Path) {
    let payload = serde_json::json!({ "summary": "Something new" });
    ask(home, POT, "inbox_add", payload);
}

/// UPG-15.
#[test]
fn an_upgrade_from_format_4_keeps_everything() {
    let dir = home("2.2.0");
    let before = files(dir.path());
    let old = stored_in_format_4(&home("2.2.0").path().join(STORES));
    assert_eq!(old.1["runbook"].len(), 2);
    let refused = stores_folder(dir.path()).unwrap_err();
    assert_eq!(refused.code, "home_needs_upgrade");
    assert!(!refused.message.contains("Python"), "{refused}");
    assert_eq!(files(dir.path()), before);
    // Format 4 has the same settings, and no backup keeps this one.
    let settings = br#"{ "embedding_cache": "/models" }"#;
    fs::write(dir.path().join(CONFIG_FILENAME), settings).unwrap();

    let report = upgrade(dir.path(), None, &no_env).unwrap().unwrap();
    assert_eq!((report.from_format, report.pots), (4, 2));
    let found = [
        report.entities,
        report.claims,
        report.plans,
        report.inbox_items,
        report.documents,
    ];
    assert_eq!(found, [5, 4, 5, 1, 1]);
    assert_eq!(upgrade(dir.path(), None, &no_env), Ok(None));
    assert_eq!(stored(&dir.path().join(STORES)), old);
    let kept = fs::read(dir.path().join(CONFIG_FILENAME)).unwrap();
    assert_eq!(kept, settings);
    // The old stores are gone, and nothing says that they can come back.
    assert_eq!(report.backup, None);
    assert!(report.summary().contains("old stores are deleted"));
    assert_only_new_stores(dir.path());
    let refused = restore(dir.path()).unwrap_err();
    assert_eq!(refused.code, "no_backup");
    assert!(refused.message.contains("Python"), "{refused}");

    // The one passage is as close to its old vector as that is to itself.
    let vectors = "stores/documents/_resource_vectors";
    let source = home("2.2.0");
    let file = source.path().join(vectors).join(pot_dir_name(POT));
    let floats = fs::read(file.join("vectors.f32")).unwrap();
    let floats = floats.as_chunks::<4>().0.iter();
    let old: Vec<_> = floats.map(|one| f32::from_le_bytes(*one)).collect();
    let expected: f32 = old.iter().map(|one| one * one).sum();
    let texts = documents(&dir.path().join(STORES));
    let pot = PotId(POT.to_owned());
    let status = texts.resource_index_status(&pot).unwrap();
    assert_eq!((status.windows, status.pending), (1, 0));
    let hits = texts.search_resources(&pot, "absent", None, Some(&Ready(old)), 5);
    let found = hits.unwrap()[0].similarity.unwrap();
    assert!((found - f64::from(expected)).abs() < 1e-4, "{found}");
    drop(texts);

    // The vectors are there, so nothing waits for an embedder.
    let search = serde_json::json!({ "query": "what does web call to pay" });
    let answer = ask(dir.path(), POT, "search", search);
    assert!(answer.to_string().contains("service:billing"), "{answer}");
    let status = ask(dir.path(), POT, "data_plane_status", serde_json::json!({}));
    assert_eq!(status["counts"]["claims"], 4, "{status}");
}

/// UPG-15: a file of somebody else is copied by its bytes, wherever it is and
/// whether its name comes before those of the pots or after them.
#[test]
fn the_step_keeps_files_that_belong_to_no_store() {
    let folders = [
        "stores",
        "stores/graphs",
        "stores/documents",
        "stores/documents/_resource_vectors",
    ];
    for has_pots in [true, false] {
        for name in [".DS_Store", "Notes.txt", "zzz.txt"] {
            let dir = home("2.2.0");
            if !has_pots {
                fs::remove_dir_all(dir.path().join(STORES)).unwrap();
            }
            for folder in folders {
                let folder = dir.path().join(folder);
                fs::create_dir_all(&folder).unwrap();
                fs::write(folder.join(name), folder.to_str().unwrap()).unwrap();
            }
            let report = upgrade(dir.path(), None, &no_env).unwrap().unwrap();
            assert_eq!(report.claims, if has_pots { 4 } else { 0 });
            for folder in folders {
                let folder = dir.path().join(folder);
                let kept = fs::read_to_string(folder.join(name)).unwrap();
                assert_eq!(kept, folder.to_str().unwrap());
            }
        }
    }
}

/// UPG-15: the old stores are deleted only after the new ones gave everything
/// back. The damage comes when they are complete and synced.
#[test]
fn new_stores_that_lost_something_do_not_replace_the_old_ones() {
    fn change(file: &Path, change: impl Fn(&mut Vec<u8>)) {
        let mut bytes = fs::read(file).unwrap();
        change(&mut bytes);
        fs::write(file, bytes).unwrap();
    }
    fn sql(file: &Path, sql: &str) {
        let database = rusqlite::Connection::open(file).unwrap();
        assert_eq!(database.execute(sql, []).unwrap(), 1);
    }
    let folder = pot_dir_name(POT);
    let graph = format!("graphs/{folder}/data.mdb");
    let texts = format!("documents/{folder}/documents.sqlite");
    let slots = format!("documents/_resource_vectors/{folder}/vectors.slots");
    let low = format!("documents/_resource_vectors/{folder}/vectors.r8");
    type Damage = fn(&Path);
    let damages: [(&str, Damage); 5] = [
        (&graph, |file| {
            // An index that is made again has such a word too, so change each.
            change(file, |bytes| {
                let word = b"billing";
                for at in 0..bytes.len() - word.len() {
                    if bytes[at..].starts_with(word) {
                        bytes[at] = b'k';
                    }
                }
            });
        }),
        (&texts, |file| {
            sql(file, "DELETE FROM texts WHERE since = 1 AND seq = 0");
        }),
        (&texts, |file| fs::remove_file(file).unwrap()),
        (&slots, |file| change(file, |bytes| bytes[0] ^= 1)),
        (&low, |file| fs::remove_file(file).unwrap()),
    ];
    for (at, (name, damage)) in damages.into_iter().enumerate() {
        let dir = home("2.2.0");
        let home = &fs::canonicalize(dir.path()).unwrap();
        let before = files(home);
        let refused = upgrade_with(home, None, &no_env, |home| {
            let report = convert(home)?;
            damage(&home.join(PARTIAL).join(name));
            Ok(report)
        });
        assert!(refused.is_err(), "{at}: {name}");
        let refused = refused.unwrap_err();
        assert_eq!(refused.code, "upgrade_incomplete", "{at}: {refused}");
        assert!(refused.message.contains(POT), "{refused}");
        assert_eq!(files(home), before, "{at}");
        assert!(upgrade(home, None, &no_env).unwrap().is_some(), "{at}");
        assert_only_new_stores(home);
    }
}

fn assert_only_new_stores(home: &Path) {
    for gone in [PARTIAL, REPLACED, "backups", "stores/unused"] {
        assert!(!home.join(gone).exists(), "{gone} is there");
    }
    let marker: Value = read_json(&home.join(FORMAT_FILE)).unwrap().unwrap();
    let names: Vec<_> = marker.as_object().unwrap().keys().collect();
    assert_eq!(names, ["format", "written_by"]);
}

/// UPG-16: the step can stop after each of its changes to the home, and also
/// in the middle of the deletion. Whichever command comes next ends it.
#[test]
fn an_upgrade_from_format_4_that_stopped_goes_on() {
    let old = stored_in_format_4(&home("2.2.0").path().join(STORES));
    for steps in 0..=6 {
        for next in ["setup", "restore", "open"] {
            let at = format!("{next} after {steps}");
            let dir = home("2.2.0");
            let home = &fs::canonicalize(dir.path()).unwrap();
            let [stores, partial, replaced] =
                [STORES, PARTIAL, REPLACED].map(|name| home.join(name));
            convert(home).unwrap();
            if steps >= 1 {
                let marker = Marker {
                    replacing: true,
                    ..Marker::new()
                };
                marker.write(home).unwrap();
            }
            if steps >= 2 {
                fs::rename(&stores, &replaced).unwrap();
            }
            if steps == 2 {
                refuses_without_its_marker(home);
            }
            if steps >= 3 {
                fs::rename(&partial, &stores).unwrap();
            }
            if steps >= 4 {
                fs::remove_file(stores.join(UNUSED)).unwrap();
            }
            if steps == 5 {
                fs::remove_dir_all(replaced.join("graphs")).unwrap();
            }
            if steps == 6 {
                fs::remove_dir_all(&replaced).unwrap();
            }
            // Before the switch, the home is still in format 4 and whole.
            let is_old = steps == 0;
            match next {
                "setup" => {
                    let done = upgrade(home, None, &no_env).unwrap();
                    assert_eq!(done.is_some(), is_old, "{at}");
                }
                "restore" => assert_eq!(restore(home).unwrap_err().code, "no_backup", "{at}"),
                _ => assert_eq!(stores_folder(home).is_err(), is_old, "{at}"),
            }
            if is_old && next != "setup" {
                assert_eq!(stored_in_format_4(&stores), old, "{at}");
                continue;
            }
            assert_only_new_stores(home);
            assert_eq!(stored(&stores), old, "{at}");
        }
    }
}

/// While no folder has the name `stores`, a home without its marker does not
/// look like a new one.
fn refuses_without_its_marker(home: &Path) {
    let path = home.join(FORMAT_FILE);
    let marker = fs::read(&path).unwrap();
    for stale in [None, Some(br#"{"format": 4}"#)] {
        remove(&path).unwrap();
        if let Some(stale) = stale {
            fs::write(&path, stale).unwrap();
        }
        for refused in [
            stores_folder(home).unwrap_err(),
            upgrade(home, None, &no_env).unwrap_err(),
        ] {
            assert_eq!(refused.code, "home_format_lost");
        }
    }
    fs::write(&path, marker).unwrap();
}

/// UPG-16: without the new stores, the old ones are all that there is.
#[test]
fn the_old_stores_stay_while_the_new_ones_are_missing() {
    let dir = home("2.2.0");
    fs::rename(dir.path().join(STORES), dir.path().join(REPLACED)).unwrap();
    let marker = Marker {
        replacing: true,
        ..Marker::new()
    };
    marker.write(dir.path()).unwrap();
    let before = files(&dir.path().join(REPLACED));
    assert!(upgrade(dir.path(), None, &no_env).is_err());
    assert_eq!(files(&dir.path().join(REPLACED)), before);
}

/// UPG-16: the step also accepts stores that are in format 5, so nobody loses a
/// write with a marker that is lost or too old.
#[test]
fn a_home_that_lost_its_marker_can_take_the_step_again() {
    let dir = home("2.2.0");
    let marker = dir.path().join(FORMAT_FILE);
    let stale = fs::read(&marker).unwrap();
    upgrade(dir.path(), None, &no_env).unwrap();
    add_item(dir.path());
    let old = stored(&dir.path().join(STORES));
    fs::remove_file(&marker).unwrap();
    let refused = stores_folder(dir.path()).unwrap_err();
    assert_eq!(refused.code, "home_format_lost");
    let next = refused.next_action.unwrap();
    assert!(next.contains(r#"{"format": 4}"#), "{next}");
    for stale in [stale.as_slice(), br#"{"format": 4}"#] {
        fs::write(&marker, stale).unwrap();
        // The step can also have stopped in the middle of the deletion.
        fs::create_dir_all(dir.path().join(REPLACED).join("graphs")).unwrap();
        let report = upgrade(dir.path(), None, &no_env).unwrap().unwrap();
        assert_eq!(report.inbox_items, 2);
        assert!(!dir.path().join(REPLACED).exists());
        assert_eq!(stored(&dir.path().join(STORES)), old);
    }
}

/// UPG-2 for format 4.
#[test]
fn stores_of_format_4_that_a_daemon_has_open_are_left_alone() {
    let dir = home("2.2.0");
    let before = files(dir.path());
    let daemon = hold_as_daemon(dir.path()).unwrap();
    let refused = upgrade(dir.path(), None, &no_env).unwrap_err();
    assert_eq!(refused.code, "home_in_use");
    assert_eq!(files(dir.path()), before);
    drop(daemon);
    assert!(upgrade(dir.path(), None, &no_env).unwrap().is_some());
}

/// The first native release can have stopped after its own switch, with the
/// files of the Python release still in their old place. That release keeps its
/// backup, and the way back to it stays open until there is a write (UPG-8).
#[test]
fn the_way_back_to_a_python_release_stays_open() {
    for writes in [false, true] {
        let dir = home("2.1.0");
        let home = &fs::canonicalize(dir.path()).unwrap();
        let before = files(home);
        let attempt = Attempt::convert(home, home, 3, None, &no_env).unwrap();
        let mut switched = attempt.switched.clone();
        switched.backup = "20260101T000000000000Z-f3-to-f4".to_owned();
        // That release kept every backup, and did not write down why.
        (switched.only, switched.unread) = (None, None);
        let backup = home.join("backups").join(&switched.backup);
        fs::create_dir_all(&backup).unwrap();
        for name in SETTINGS {
            sources::copy(&home.join(name), &backup.join(name)).unwrap();
        }
        fs::rename(home.join(PARTIAL), home.join(STORES)).unwrap();
        let marker = Marker {
            format: 4,
            upgrade: Some(switched),
            ..Marker::new()
        };
        marker.write(home).unwrap();
        let report = upgrade(home, None, &no_env).unwrap().unwrap();
        assert_eq!((report.from_format, report.claims), (4, 9));
        assert_eq!(report.backup, None);
        assert!(backup.join("graph.json").is_file());
        assert!(home.join("graph.json").is_dir());
        if writes {
            let payload = serde_json::json!({ "summary": "Something new" });
            ask(home, POT_3, "inbox_add", payload);
            let refused = restore(home).unwrap_err();
            assert_eq!(refused.code, "home_has_new_writes");
            continue;
        }
        assert_eq!(restore(home).unwrap().format, 3);
        let mut after = files(home);
        after.retain(|name, _| !name.ends_with(".lock"));
        assert_eq!(after, before);
    }
}

/// UPG-5 for a home whose upgrade to format 4 stopped after its switch: a write
/// of the Python release that came late is in the stores of format 5, also if
/// that upgrade stopped between the two renames that put the write in place.
#[test]
fn a_late_write_to_a_stopped_upgrade_to_format_4_is_kept() {
    for between_renames in [false, true] {
        let dir = home("2.1.0");
        let home = &fs::canonicalize(dir.path()).unwrap();
        let attempt = Attempt::convert(home, home, 3, None, &no_env).unwrap();
        let mut switched = attempt.switched.clone();
        switched.backup = "20260101T000000000000Z-f3-to-f4".to_owned();
        // That release kept every backup, and did not write down why.
        (switched.only, switched.unread) = (None, None);
        let backup = home.join("backups").join(&switched.backup);
        fs::create_dir_all(&backup).unwrap();
        for name in SETTINGS {
            sources::copy(&home.join(name), &backup.join(name)).unwrap();
        }
        let [stores, partial, stale] = [STORES, PARTIAL, STALE].map(|name| home.join(name));
        fs::rename(&partial, &stores).unwrap();
        let marker = Marker {
            format: 4,
            upgrade: Some(switched),
            ..Marker::new()
        };
        marker.write(home).unwrap();
        // An old release records a claim.
        let graph = home.join("graph.json");
        let mut written: Value = read_json(&graph).unwrap().unwrap();
        let mut row = written["rows"][0].clone();
        row["record_id"] = "late-claim".into();
        row["claim_key"] = format!("{}:late", row["claim_key"].as_str().unwrap()).into();
        written["rows"].as_array_mut().unwrap().push(row);
        fs::write(&graph, written.to_string()).unwrap();
        if between_renames {
            // That upgrade moved the old files and made the stores again. They
            // did not have their name yet when it stopped.
            finish(home, marker.clone(), None, &no_env).unwrap();
            fs::rename(&stores, &partial).unwrap();
            fs::write(partial.join(UNUSED), b"").unwrap();
            fs::create_dir(&stale).unwrap();
            marker.write(home).unwrap();
            let refused = stores_folder(home).unwrap_err();
            assert_eq!(refused.code, "home_needs_upgrade");
        }

        let report = upgrade(home, None, &no_env).unwrap().unwrap();
        assert_eq!(report.from_format, 4, "{between_renames}");
        assert_eq!(report.late_writes, ["graph.json"], "{between_renames}");
        assert!(!partial.exists() && !stale.exists(), "{between_renames}");
        assert!(matches!(find(home).unwrap(), Found::Current(marker) if marker.is_settled()));
        let options = LocalStoreOptions::default();
        let store = LmdbStore::open(stores.join("graphs"), options).unwrap();
        let whole = store.whole(&PotId(POT_3.to_owned())).unwrap();
        let has = whole.claims.iter().any(|one| one.record_id == "late-claim");
        assert!(has, "{between_renames}");
    }
}

/// UPG-15: the step keeps the pots that an upgrade from a Python release made
/// and that `pots.json` does not list (`UPG-14`).
#[test]
fn the_step_keeps_pots_that_the_catalog_does_not_list() {
    let dir = home("2.1.0");
    let home = &fs::canonicalize(dir.path()).unwrap();
    let resources = home.join("resources");
    let lost = "lost-pot-0123456789abcdef";
    sources::copy(&resources.join(pot_dir_name(POT_3)), &resources.join(lost)).unwrap();
    let stray = serde_json::json!({ "graph": "potpie", "kind": "claim", "properties": {} });
    let graph = home.join("graph.json");
    let mut old: Value = read_json(&graph).unwrap().unwrap();
    old["strays"] = serde_json::json!([stray]);
    fs::write(&graph, old.to_string()).unwrap();
    upgrade(home, None, &no_env).unwrap().unwrap();

    let kept = |home: &Path| {
        let stores = home.join(STORES);
        let options = LocalStoreOptions::default();
        let graphs = LmdbStore::open(stores.join("graphs"), options).unwrap();
        let no_pot = graphs.whole(&PotId(NO_POT.to_owned())).unwrap();
        let texts = documents(&stores).export(&PotId(lost.to_owned())).unwrap();
        (no_pot, texts)
    };
    let before = kept(home);
    assert_eq!(before.0.legacy.values().collect::<Vec<_>>(), [&stray]);
    assert_eq!(before.1.len(), 1);
    // A release that wrote format 4 would have left the home like this.
    let mut marker: Marker = read_json(&home.join(FORMAT_FILE)).unwrap().unwrap();
    marker.format = 4;
    marker.write(home).unwrap();
    let report = upgrade(home, None, &no_env).unwrap().unwrap();
    assert_eq!(report.from_format, 4);
    assert_eq!(kept(home), before);
}
