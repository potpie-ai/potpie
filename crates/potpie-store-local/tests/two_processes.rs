//! Several processes on one pot, while its map grows and while some of them die
//! (`IDX-1` to `IDX-7` and `MAP-1` in `spec/rust-port/core-invariants.md`).

use std::collections::BTreeMap;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::Duration;

use potpie_core::document::Source;
use potpie_core::mutations::{EdgeUpsert, EntityUpsert, MutationBatch};
use potpie_core::ontology::EntityLabel;
use potpie_store::memory::MemoryGraphStore;
use potpie_store::restore::CommitFilter;
use potpie_store::HashEmbedder;
use potpie_store::{
    ClaimIndex, ClaimQueryFilter, Embedder, GraphJournal, GraphMutationDoor, GraphSnapshot,
    LocalStoreOptions, MutationId, Near, PotId, PreparedMutation, Reader, ResourceStore, Revision,
    StoreError,
};
use potpie_store_local::{LmdbStore, SqliteResourceStore};
use serde_json::json;

const HOME: &str = "POTPIE_TEST_HOME";
const NAME: &str = "POTPIE_TEST_NAME";
const WRITES: &str = "POTPIE_TEST_WRITES";
const FAILED: i32 = 101;

fn pot() -> PotId {
    PotId::from("shared")
}

/// The smallest map, so that the writes of a test outgrow it several times.
fn open(home: &Path) -> LmdbStore {
    let options = LocalStoreOptions {
        initial_map_bytes: 1024 * 1024,
        ..LocalStoreOptions::default()
    };
    LmdbStore::open(home, options).unwrap()
}

fn batch(name: &str, number: usize) -> MutationBatch {
    let entity = |key: &str, label| EntityUpsert {
        entity_key: key.to_owned(),
        labels: vec![label],
        properties: BTreeMap::new(),
    };
    let (service, team) = (format!("service:{name}-{number}"), "team:all");
    let fact = format!("{name} owns part {number} {}", "x".repeat(6000));
    MutationBatch {
        entity_upserts: vec![
            entity(&service, EntityLabel::Service),
            entity(team, EntityLabel::Team),
        ],
        edge_upserts: vec![EdgeUpsert {
            edge_type: "OWNED_BY".into(),
            properties: BTreeMap::from([
                ("claim_key".to_owned(), json!(format!("claim:{service}"))),
                ("fact".to_owned(), json!(fact)),
                ("valid_at".to_owned(), json!("2026-01-01T00:00:00Z")),
            ]),
            from_entity_key: service,
            to_entity_key: team.to_owned(),
        }],
        ..MutationBatch::default()
    }
}

/// What a query finds: the subject of each claim, and its similarity.
fn found(store: &impl ClaimIndex) -> BTreeMap<String, Option<f32>> {
    let embedder = HashEmbedder::default();
    let near = Near {
        embedder_id: embedder.embedder_id(),
        vector: &embedder.embed("owns part 7").unwrap(),
        limit: usize::MAX,
    };
    let every = ClaimQueryFilter::default();
    let found = store.find_similar_claims(&Reader::whole(&pot()), &every, &near);
    let found = found.unwrap().into_iter();
    found
        .map(|(claim, score)| (claim.subject_key, score))
        .collect()
}

/// The other process. It does nothing in a normal test run.
#[test]
fn worker() {
    let (Ok(home), Ok(name)) = (std::env::var(HOME), std::env::var(NAME)) else {
        return;
    };
    // A panic of any thread ends the process with a code that the tests refuse.
    std::panic::set_hook(Box::new(|error| {
        eprintln!("worker: {error}");
        std::process::exit(FAILED);
    }));
    let writes: usize = std::env::var(WRITES).unwrap().parse().unwrap();
    let store = open(home.as_ref());
    let embedder = HashEmbedder::default();
    std::thread::scope(|threads| {
        let reader = threads.spawn(|| {
            for _ in 0..writes {
                found(&store);
            }
        });
        for number in 0..writes {
            let id = Some(MutationId(format!("{name}-{number}")));
            let prepared = PreparedMutation::from_batch(id, batch(&name, number));
            loop {
                let revision = store.current_version(&pot()).unwrap();
                match store.compare_and_apply(&pot(), revision, &prepared, None) {
                    Ok(_) => break,
                    Err(StoreError::VersionConflict { .. }) => {}
                    Err(error) => panic!("{error}"),
                }
            }
            store.embed_claims(&pot(), &embedder, 8).unwrap();
        }
        reader.join().unwrap();
    });
}

fn start(home: &Path, name: &str, writes: usize) -> Child {
    Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "worker", "--nocapture"])
        .env(HOME, home)
        .env(NAME, name)
        .env(WRITES, writes.to_string())
        .stdout(Stdio::null())
        .spawn()
        .unwrap()
}

/// The reopened pot is whole, its measured claims have the vectors of their
/// texts, and a drain brings it to where the memory store gets.
fn check(home: &Path) -> usize {
    let store = open(home);
    let revision = store.current_version(&pot()).unwrap().0;
    let all = CommitFilter {
        limit: usize::MAX,
        ..CommitFilter::default()
    };
    let commits = store.list_commits(&pot(), &all).unwrap().commits.len();
    assert_eq!(commits as u64, revision, "each revision has its commit");

    let memory = MemoryGraphStore::new();
    let snapshot = store.export_snapshot(&pot()).unwrap();
    let start = memory.current_version(&pot()).unwrap();
    memory
        .import_snapshot(&pot(), &snapshot, start, None, None)
        .unwrap();
    let embedder = HashEmbedder::default();
    memory.embed_claims(&pot(), &embedder, usize::MAX).unwrap();
    let wanted = found(&memory);
    assert_eq!(wanted.len() as u64, revision, "each write made one claim");

    let same = |own: &BTreeMap<String, Option<f32>>, all_measured: bool| {
        assert!(own.keys().eq(wanted.keys()));
        for (subject, score) in own {
            match (score, wanted[subject]) {
                (Some(own), Some(wanted)) => {
                    // The memory store keeps floats. R8 rounds each coordinate
                    // by at most 0.5 / (127 * 254); the three-token unit query
                    // has L1 norm at most sqrt(3). Include float roundoff.
                    assert!(
                        (own - wanted).abs() < 2.8e-5,
                        "{subject}: {own}, not {wanted}"
                    );
                }
                (None, _) => assert!(!all_measured, "{subject} has no vector"),
                (_, None) => unreachable!("memory measures every claim"),
            }
        }
    };
    let before = found(&store);
    same(&before, false);
    let missing = before.values().filter(|score| score.is_none()).count();
    let pending = store.claim_index_status(&pot()).unwrap().pending;
    assert_eq!(pending, missing, "what is not measured is pending");
    let drained = store.embed_claims(&pot(), &embedder, usize::MAX).unwrap();
    assert_eq!(drained, (pending, 0));
    same(&found(&store), true);
    wanted.len()
}

#[test]
fn processes_share_a_pot_while_its_map_grows() {
    let home = tempfile::tempdir().unwrap();
    let workers = ["a", "b", "c"].map(|name| start(home.path(), name, 100));
    for mut worker in workers {
        assert!(worker.wait().unwrap().success());
    }
    assert_eq!(check(home.path()), 300);
}

#[test]
fn a_killed_process_leaves_a_whole_pot() {
    let home = tempfile::tempdir().unwrap();
    let mut beside = start(home.path(), "beside", 60);
    for (round, wait) in [90, 150, 230, 310, 170, 270].into_iter().enumerate() {
        let mut worker = start(home.path(), &format!("killed-{round}"), 10_000);
        std::thread::sleep(Duration::from_millis(wait));
        worker.kill().unwrap();
        // Only the kill may have ended it, and not an error of its own.
        assert_ne!(worker.wait().unwrap().code(), Some(FAILED));
    }
    assert!(beside.wait().unwrap().success());
    assert!(check(home.path()) >= 60);
}

/// Two stores on one home. Each has its own connection to the documents of a
/// pot, as each process has.
fn two_document_stores(home: &Path) -> [SqliteResourceStore; 2] {
    [(); 2].map(|()| SqliteResourceStore::open(home, LocalStoreOptions::default()).unwrap())
}

fn document(text: &str) -> Source {
    let section = json!({ "slug": "body", "title": "Body", "summary": "s",
        "chunks": [{ "seq": 0, "label": "all" }] });
    let meta = json!({ "source_ref": "docs/a.md", "sections": [section] });
    let files = [
        ("meta.json".to_owned(), meta.to_string()),
        ("body/0000.txt".to_owned(), text.to_owned()),
    ];
    Source::read(&files.into(), false).unwrap()
}

#[test]
fn two_processes_can_import_documents_at_the_same_time() {
    let home = tempfile::tempdir().unwrap();
    let stores = two_document_stores(home.path());
    // Both have the pot open before the race, so only the imports compete.
    for store in &stores {
        store.documents(&pot()).unwrap();
    }
    std::thread::scope(|threads| {
        for (name, store) in ["a", "b"].into_iter().zip(&stores) {
            threads.spawn(move || {
                for round in 0..200 {
                    let source = document(&format!("{name} text {round}"));
                    let imported = store.import(&pot(), name, source, Revision(1));
                    let (imported, _) = imported.unwrap();
                    assert_eq!(imported.revision.manifest.revision, round + 1);
                }
            });
        }
    });
}

#[test]
fn two_processes_can_open_a_pot_at_the_same_time() {
    for _ in 0..50 {
        let home = tempfile::tempdir().unwrap();
        let stores = two_document_stores(home.path());
        std::thread::scope(|threads| {
            for store in &stores {
                threads.spawn(|| store.documents(&pot()).unwrap());
            }
        });
    }
}

/// The file that holds the documents of the one pot in `home`.
fn documents_file(home: &Path) -> std::path::PathBuf {
    let mut folders = vec![home.to_path_buf()];
    while let Some(folder) = folders.pop() {
        for entry in std::fs::read_dir(folder).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                folders.push(path);
            } else if path.file_name().unwrap() == "documents.sqlite" {
                return path;
            }
        }
    }
    panic!("no documents in {}", home.display());
}

/// A pot that has its tables opens with reads only, so it does not wait for a
/// process that writes.
#[test]
fn a_pot_opens_while_another_process_writes() {
    let home = tempfile::tempdir().unwrap();
    let [first, second] = two_document_stores(home.path());
    first.documents(&pot()).unwrap();
    let writer = rusqlite::Connection::open(documents_file(home.path())).unwrap();
    writer.execute_batch("BEGIN IMMEDIATE").unwrap();

    let started = std::time::Instant::now();
    assert!(second.documents(&pot()).unwrap().is_empty());
    assert!(started.elapsed() < Duration::from_secs(2));
}
