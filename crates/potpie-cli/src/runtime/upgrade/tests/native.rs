//! `tests/homes/2.2.0` is a home in format 4. The daemon left a WAL with the
//! documents, and all that is in it is in the database too.

use potpie_core::document::Revision;
use potpie_store::{Documents, Embedder, ResourceIndex};
use potpie_store_local::adopt::WholePot;

use super::super::native::{convert, upgrade_with};
use super::*;

const POT: &str = "pot_70fe76da878e";
/// A pot that nobody wrote to.
const EMPTY_POT: &str = "pot_31fc68b050e8";

/// A test home, in memory where Linux has room for all of them. An upgrade syncs
/// each file that it writes, so these tests would mostly wait for the disk, and
/// none of them can see whether a sync reached it.
fn home(release: &str) -> TempDir {
    let memory = Path::new("/dev/shm");
    let on_disk = super::home(release);
    if fs4::available_space(memory).is_ok_and(|free| free >= 1 << 30) {
        if let Ok(dir) = tempfile::tempdir_in(memory) {
            sources::copy(on_disk.path(), dir.path()).unwrap();
            return dir;
        }
    }
    on_disk
}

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

/// The rollback journal of a new database, as SQLite leaves it when it stops
/// before the end of the first write (`hot`), or before the start of it.
fn journal(is_hot: bool) -> Vec<u8> {
    let mut journal = vec![0; 512];
    if is_hot {
        journal[..8].copy_from_slice(&[0xd9, 0xd5, 0x05, 0xf9, 0x20, 0xa1, 0x63, 0xd7]);
    }
    journal[22] = 2; // 512 bytes in a sector
    journal[26] = 0x10; // 4096 bytes in a page
    journal
}

/// Changes the stores of a home into what a stop left in [`EMPTY_POT`].
type Make<'a> = Box<dyn Fn(&Path) + Sync + 'a>;

/// UPG-15: release 2.2.0 makes the files of a new pot one by one, and the tables
/// of its documents too. It goes on with what a stop left when it opens the pot
/// the next time, and so does the step.
///
/// An upgrade mostly waits for the disk, so each state gets a thread.
fn takes_every_state(states: &[(String, Make<'_>)]) {
    let old = &stored_in_format_4(&home("2.2.0").path().join(STORES));
    let refused: Vec<String> = std::thread::scope(|scope| {
        let mut runs = Vec::new();
        for (state, make) in states {
            runs.push(scope.spawn(move || takes(state, make, true, old)));
            // Nothing in these says whose they are.
            if state.starts_with("a graph") || state.starts_with("0 tables") {
                runs.push(scope.spawn(move || takes(state, make, false, old)));
            }
        }
        let done = runs.into_iter().map(|run| run.join().unwrap());
        done.filter_map(Result::err).collect()
    });
    assert!(refused.is_empty(), "{}", refused.join("\n"));
}

fn takes(
    state: &str,
    make: &Make<'_>,
    is_listed: bool,
    old: &(WholePot, Documents),
) -> Result<(), String> {
    let dir = home("2.2.0");
    let stores = dir.path().join(STORES);
    make(&stores);
    if !is_listed {
        let path = dir.path().join("pots.json");
        let mut pots: Value = read_json(&path).unwrap().unwrap();
        pots["pots"].as_object_mut().unwrap().remove(EMPTY_POT);
        fs::write(path, pots.to_string()).unwrap();
    }
    let before = files(&stores);
    if let Err(error) = upgrade(dir.path(), None, &no_env) {
        assert_eq!(files(&stores), before, "{state}");
        return Err(format!("{state}, listed {is_listed}: {error}"));
    }
    assert_only_new_stores(dir.path());
    assert_eq!(&stored(&stores), old, "{state}");
    // The pot is empty, and takes a write.
    let item = serde_json::json!({ "summary": "Something new" });
    ask(dir.path(), EMPTY_POT, "inbox_add", item);
    let pot = PotId(EMPTY_POT.to_owned());
    let texts = documents(&stores).export(&pot).unwrap();
    assert_eq!(texts, Documents::new(), "{state}");
    Ok(())
}

fn keep(folder: &Path, names: &[&str]) {
    for name in sources::names(folder).unwrap() {
        if !names.contains(&&*name) {
            fs::remove_file(folder.join(name)).unwrap();
        }
    }
}

/// The database of the documents of [`EMPTY_POT`].
fn database(stores: &Path) -> PathBuf {
    let folder = stores.join("documents").join(pot_dir_name(EMPTY_POT));
    folder.join("documents.sqlite")
}

#[test]
fn the_step_takes_documents_without_all_of_their_tables() {
    let source = home("2.2.0");
    // The statements that made the tables, in their order.
    let made: Vec<String> = {
        let file = rusqlite::Connection::open(database(&source.path().join(STORES))).unwrap();
        let sql = "SELECT sql FROM sqlite_master WHERE sql IS NOT NULL
                   AND name NOT LIKE 'words!_%' ESCAPE '!' AND name <> 'sqlite_sequence'
                   ORDER BY rowid";
        let mut query = file.prepare(sql).unwrap();
        let rows = query.query_map([], |row| row.get(0)).unwrap();
        rows.collect::<Result<_, _>>().unwrap()
    };
    assert_eq!(made.len(), 10);

    let mut states: Vec<(String, Make<'_>)> = Vec::new();
    for count in 0..=made.len() {
        for has_row in [false, true] {
            if has_row != (count > 0) && count != 1 {
                continue;
            }
            let made = &made[..count];
            let make = move |stores: &Path| {
                let file = database(stores);
                fs::remove_file(&file).unwrap();
                let file = rusqlite::Connection::open(file).unwrap();
                file.execute_batch("PRAGMA journal_mode = WAL").unwrap();
                for sql in made {
                    file.execute_batch(sql).unwrap();
                }
                if has_row {
                    file.execute("INSERT INTO pot VALUES (1, 0)", []).unwrap();
                }
            };
            states.push((format!("{count} tables, row {has_row}"), Box::new(make)));
        }
    }
    for (is_hot, pages) in [(false, 0), (true, 1)] {
        let make = move |stores: &Path| {
            let file = database(stores);
            let first = fs::read(&file).unwrap()[..pages * 4096].to_vec();
            fs::write(&file, first).unwrap();
            fs::write(file.with_extension("sqlite-journal"), journal(is_hot)).unwrap();
        };
        states.push((format!("journal, hot {is_hot}"), Box::new(make)));
    }
    takes_every_state(&states);
}

#[test]
fn the_step_takes_some_of_the_vector_files_of_the_claims() {
    takes_some_vector_files("graphs");
}

#[test]
fn the_step_takes_some_of_the_vector_files_of_the_passages() {
    takes_some_vector_files("documents/_resource_vectors");
}

fn takes_some_vector_files(root: &str) {
    let vectors = &Path::new(root).join(pot_dir_name(EMPTY_POT));
    let files = ["vectors.sq8", "vectors.f32", "vectors.slots"];
    let mut states: Vec<(String, Make<'_>)> = Vec::new();
    // A kill leaves the first ones only. The step takes any of them.
    for subset in 0..1 << files.len() {
        let there = (0..files.len()).filter(|at| subset & (1 << at) != 0);
        let there: Vec<_> = there.map(|at| files[at]).collect();
        let name = format!("only {there:?} in {root}");
        let make = move |stores: &Path| {
            let kept = [&["data.mdb"], &there[..]].concat();
            keep(&stores.join(vectors), &kept);
        };
        states.push((name, Box::new(make)));
    }
    for stored in ["", r#"{"embedder_id":"hash:v1:384","dims":384}"#] {
        let make = move |stores: &Path| {
            let file = stores.join(vectors).join("vectors.meta.json.tmp");
            fs::write(file, stored).unwrap();
        };
        let name = format!("a name of {} bytes in {root}", stored.len());
        states.push((name, Box::new(make)));
    }
    takes_every_state(&states);
}

#[test]
fn the_step_takes_a_graph_without_pages() {
    let make = |stores: &Path| {
        let folder = pot_dir_name(EMPTY_POT);
        let graph = stores.join("graphs").join(&folder);
        keep(&graph, &["data.mdb"]);
        fs::write(graph.join("data.mdb"), b"").unwrap();
        for root in ["documents", "documents/_resource_vectors"] {
            fs::remove_dir_all(stores.join(root).join(&folder)).unwrap();
        }
    };
    takes_every_state(&[("a graph without pages".to_owned(), Box::new(make))]);
}

/// UPG-15: a power failure can leave vector files that do not fit together. The
/// release that wrote them opens them, and reads the vectors that are whole.
#[test]
fn the_step_takes_vector_files_that_do_not_fit_together() {
    type Change = fn(&Path);
    fn cut(file: &Path, by: usize) {
        let bytes = fs::read(file).unwrap();
        fs::write(file, &bytes[..bytes.len() - by]).unwrap();
    }
    fn add(file: &Path, more: &[u8]) {
        let bytes = [fs::read(file).unwrap().as_slice(), more].concat();
        fs::write(file, bytes).unwrap();
    }
    let states: [(&str, Change, bool); 4] = [
        (
            "part of a slot",
            |dir| add(&dir.join("vectors.slots"), &[9]),
            true,
        ),
        (
            "a slot without its numbers",
            |dir| {
                add(&dir.join("vectors.slots"), &9_u32.to_le_bytes());
            },
            false,
        ),
        (
            "numbers that end",
            |dir| cut(&dir.join("vectors.f32"), 6),
            false,
        ),
        (
            "codes that end",
            |dir| cut(&dir.join("vectors.sq8"), 1),
            false,
        ),
    ];
    let vectors = Path::new(STORES).join("documents/_resource_vectors");
    let vectors = vectors.join(pot_dir_name(POT));
    let source = home("2.2.0");
    let old = stored_in_format_4(&source.path().join(STORES));
    let floats = fs::read(source.path().join(&vectors).join("vectors.f32")).unwrap();
    let floats = floats.as_chunks::<4>().0.iter();
    let floats: Vec<_> = floats.map(|one| f32::from_le_bytes(*one)).collect();
    let mut refused = Vec::new();
    for (state, change, is_whole) in states {
        let dir = home("2.2.0");
        change(&dir.path().join(&vectors));
        if let Err(error) = upgrade(dir.path(), None, &no_env) {
            refused.push(format!("{state}: {error}"));
            continue;
        }
        let stores = dir.path().join(STORES);
        assert_eq!(stored(&stores), old, "{state}");
        if is_whole {
            let pot = PotId(POT.to_owned());
            let ready = Ready(floats.clone());
            let hits = documents(&stores).search_resources(&pot, "absent", None, Some(&ready), 5);
            let found = hits.unwrap()[0].similarity.unwrap();
            assert!((found - 1.0).abs() < 1e-3, "{state}: {found}");
        }
    }
    assert!(refused.is_empty(), "{}", refused.join("\n"));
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

/// UPG-15: what the step takes for empty has to be empty in the new stores too.
#[test]
fn a_pot_that_was_not_made_to_its_end_gets_nothing_that_it_did_not_have() {
    type Change = fn(&Path);
    fn sql(folder: &Path, sql: &str) {
        let file = folder.join("documents.sqlite");
        let database = rusqlite::Connection::open(file).unwrap();
        database.execute_batch(sql).unwrap();
    }
    fn without_tables(folder: &Path) {
        sql(
            folder,
            "DROP TABLE windows; DROP TABLE words; DROP VIEW shown",
        );
        sql(folder, "DROP TABLE chunks; DROP TABLE texts");
    }
    fn without_slots(folder: &Path) {
        fs::remove_file(folder.join("vectors.slots")).unwrap();
    }
    fn with_unnamed(folder: &Path) {
        let name = r#"{"embedder_id":"hash:v1:384","dims":384}"#;
        fs::write(folder.join("vectors.meta.json.tmp"), name).unwrap();
    }
    fn take_slot(folder: &Path) {
        fs::write(folder.join("vectors.slots"), 9_u32.to_le_bytes()).unwrap();
    }
    fn name_other(folder: &Path) {
        let name = r#"{"r8":{"embedder_id":"other","dims":384}}"#;
        fs::write(folder.join("vectors.meta.json"), name).unwrap();
    }
    let vectors = "documents/_resource_vectors";
    let states: [(&str, &str, Change, Change); 8] = [
        (
            "a record in a graph without pages",
            "graphs",
            |folder| fs::write(folder.join("data.mdb"), b"").unwrap(),
            |folder| {
                let other = folder.with_file_name(pot_dir_name(POT));
                fs::copy(other.join("data.mdb"), folder.join("data.mdb")).unwrap();
            },
        ),
        ("a document", "documents", without_tables, |folder| {
            sql(folder, "INSERT INTO documents VALUES ('a', 1, 1, 1, NULL)");
        }),
        ("a text", "documents", without_tables, |folder| {
            sql(
                folder,
                "INSERT INTO texts VALUES (1, 'a', 'b', 0, 1, x'61', 1, 0, NULL)",
            );
        }),
        ("a slot of a claim", "graphs", without_slots, take_slot),
        ("a slot of a passage", vectors, without_slots, take_slot),
        ("a name for claims", "graphs", with_unnamed, name_other),
        ("a name for passages", vectors, with_unnamed, name_other),
        ("a name without slots", vectors, without_slots, name_other),
    ];
    let mut missed = Vec::new();
    for (state, root, make, damage) in states {
        let dir = home("2.2.0");
        let home = &fs::canonicalize(dir.path()).unwrap();
        let folder = Path::new(root).join(pot_dir_name(EMPTY_POT));
        make(&home.join(STORES).join(&folder));
        let before = files(home);
        let refused = upgrade_with(home, None, &no_env, |home| {
            let report = convert(home)?;
            damage(&home.join(PARTIAL).join(&folder));
            Ok(report)
        });
        let Err(refused) = refused else {
            missed.push(state);
            continue;
        };
        assert_eq!(refused.code, "upgrade_incomplete", "{state}: {refused}");
        assert!(refused.message.contains(EMPTY_POT), "{state}: {refused}");
        assert_eq!(files(home), before, "{state}");
        // Only the damage stopped it.
        assert!(upgrade(home, None, &no_env).unwrap().is_some(), "{state}");
    }
    assert!(missed.is_empty(), "not seen: {}", missed.join(", "));
}

/// UPG-15: the slots and the name of the embedder are compared whichever of the
/// vector files the old folder has.
#[test]
fn vectors_without_their_codes_are_compared_too() {
    let vectors = Path::new("documents/_resource_vectors").join(pot_dir_name(POT));
    let other = r#"{"r8":{"embedder_id":"other","dims":384}}"#;
    let mut missed = Vec::new();
    for (name, damaged) in [
        ("vectors.slots", &9_u32.to_le_bytes()[..]),
        ("vectors.meta.json", other.as_bytes()),
    ] {
        for gone in [&["vectors.sq8"][..], &["vectors.sq8", "vectors.f32"]] {
            let dir = home("2.2.0");
            let home = &fs::canonicalize(dir.path()).unwrap();
            for file in gone {
                fs::remove_file(home.join(STORES).join(&vectors).join(file)).unwrap();
            }
            let before = files(home);
            let refused = upgrade_with(home, None, &no_env, |home| {
                let report = convert(home)?;
                let file = home.join(PARTIAL).join(&vectors).join(name);
                assert_ne!(fs::read(&file).unwrap(), damaged);
                fs::write(file, damaged).unwrap();
                Ok(report)
            });
            let Err(refused) = refused else {
                missed.push(format!("{name} without {gone:?}"));
                continue;
            };
            assert_eq!(refused.code, "upgrade_incomplete", "{refused}");
            assert!(refused.message.contains(name), "{refused}");
            assert_eq!(files(home), before);
            assert!(upgrade(home, None, &no_env).unwrap().is_some());
        }
    }
    assert!(missed.is_empty(), "not seen: {}", missed.join(", "));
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
