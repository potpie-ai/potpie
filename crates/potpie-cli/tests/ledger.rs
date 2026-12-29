//! LED-1 to LED-8 against a ledger on this machine and the stores of a home.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use axum::extract::{Path as Route, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::routing::get;
use axum::{Json, Router};
use potpie_cli::runtime::ledger::{Follower, Pass, Pot, Stream, Trouble};
use potpie_cli::runtime::local::open_stores;
use potpie_core::protocol::{decode_payload, BoundaryError, Operation, OperationResult, Payload};
use potpie_engine::{Engine, ScopedPot};
use potpie_store::LocalStoreOptions;
use rusqlite::{Connection, OpenFlags};
use serde_json::{json, Value};

const SOURCE: &str = "github:6";

struct Shown {
    deliveries: Vec<Value>,
    /// How many of the oldest deliveries are gone.
    floor: usize,
    instance: String,
    group: &'static str,
    is_denied: bool,
    page: usize,
}

#[derive(Clone)]
struct Ledger {
    shown: Arc<Mutex<Shown>>,
    endpoint: String,
}

#[derive(serde::Deserialize)]
struct Asked {
    after: usize,
    after_instance: String,
}

async fn events(
    State(shown): State<Arc<Mutex<Shown>>>,
    Route((group, feed, source)): Route<(String, String, String)>,
    Query(asked): Query<Asked>,
    headers: HeaderMap,
) -> (StatusCode, Json<Value>) {
    assert_eq!((&*feed, &*source), ("a feed", SOURCE));
    assert_eq!(headers["authorization"], "Bearer secret");
    let shown = shown.lock().unwrap();
    let detail = |code: &str| {
        Json(json!({ "detail": {
            "code": code,
            "stream_instance": shown.instance,
            "earliest_cursor": shown.floor.to_string(),
        } }))
    };
    if group != shown.group {
        return (StatusCode::NOT_FOUND, Json(json!(null)));
    }
    if shown.is_denied {
        return (StatusCode::FORBIDDEN, Json(json!(null)));
    }
    if !asked.after_instance.is_empty() && asked.after_instance != shown.instance {
        return (StatusCode::CONFLICT, detail("stream_changed"));
    }
    if asked.after < shown.floor {
        return (StatusCode::GONE, detail("cursor_expired"));
    }
    let next = shown.deliveries.len().min(asked.after + shown.page);
    let page = json!({
        "stream_instance": shown.instance,
        "events": shown.deliveries[asked.after..next],
        "next_cursor": next.to_string(),
        "has_more": next < shown.deliveries.len(),
    });
    (StatusCode::OK, Json(page))
}

impl Ledger {
    async fn start(deliveries: Vec<Value>) -> Self {
        let shown = Arc::new(Mutex::new(Shown {
            deliveries,
            floor: 0,
            instance: "a".repeat(64),
            group: "feeds",
            is_denied: false,
            page: 100,
        }));
        let routes = Router::new()
            .route("/v1/{group}/{feed}/streams/{source}/events", get(events))
            .with_state(shown.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, routes).await });
        Self { shown, endpoint }
    }

    fn change(&self, change: impl FnOnce(&mut Shown)) {
        change(&mut self.shown.lock().unwrap());
    }

    fn stream(&self) -> Stream {
        let endpoint = self.endpoint.clone();
        stream(&endpoint, "pot", Some("a feed")).unwrap()
    }
}

fn stream(endpoint: &str, pot: &str, feed: Option<&str>) -> Result<Stream, String> {
    let found = Stream::from_env(|name| match name {
        "LEDGER_POT_ID" => Some(pot.to_owned()),
        "LEDGER_SOURCE" => Some(SOURCE.to_owned()),
        "POTPIE_LEDGER_URL" => Some(endpoint.to_owned()),
        "POTPIE_LEDGER_TOKEN" => Some("secret".to_owned()),
        "POTPIE_LEDGER_FEED_ID" => feed.map(str::to_owned),
        _ => None,
    });
    found.map(Option::unwrap)
}

fn delivery(id: &str, body: &Value) -> Value {
    json!({
        "schema_version": 1, "feed_id": "a feed", "account_id": "account",
        "source_id": SOURCE, "provider": "github", "delivery_id": id,
        "event_type": "pull_request", "received_at": "2026-01-02T00:00:00Z",
        "raw_payload": body.to_string(), "access": "event",
        "event_id": format!("[\"github\",\"{id}\"]"),
    })
}

fn merged(number: u64) -> Value {
    json!({
        "action": "closed",
        "repository": { "id": 6, "private": false, "full_name": "Example/Pay.ments" },
        "pull_request": {
            "id": 100 + number, "number": number, "merged": true,
            "merged_at": "2026-01-01T10:00:00Z",
        },
    })
}

fn open_pot(home: &Path) -> ScopedPot {
    let stores = open_stores(home, LocalStoreOptions::default(), None).unwrap();
    Engine::new(stores).pot("pot".into(), "ledger")
}

fn ask(pot: &ScopedPot, operation: &str, payload: Value) -> Value {
    let operation = Operation::from_name(operation).unwrap();
    let payload = decode_payload(operation, &payload.to_string()).unwrap();
    serde_json::to_value(pot.execute(payload).unwrap()).unwrap()
}

/// How many commits the pot has, and how many claims.
fn size(pot: &ScopedPot) -> (usize, i64) {
    let commits = ask(pot, "commits", json!({}));
    let status = ask(pot, "data_plane_status", json!({}));
    let commits = commits["document"]["headers"].as_array().unwrap().len();
    (commits, status["counts"]["claims"].as_i64().unwrap())
}

async fn pass<P: Pot + Sync>(follower: &mut Follower<P>) -> Result<Pass, Trouble> {
    let page = follower.fetch(false).await?;
    follower.apply(page, || false).await
}

fn journal(home: &Path, stream: &Stream) -> Connection {
    Connection::open(stream.directory(home).join("work.sqlite3")).unwrap()
}

#[test]
fn a_new_journal_is_readable_as_soon_as_it_exists() {
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path();
    let stream = stream("https://ledger.example", "pot", None).unwrap();
    let path = stream.directory(home).join("work.sqlite3");
    let pot = open_pot(home);
    std::thread::scope(|scope| {
        let opening = scope.spawn(move || Follower::open(home, stream, pot));
        while !path.exists() && !opening.is_finished() {
            std::thread::yield_now();
        }
        // Like the Python progress reader: no follow.lock and no schema repair.
        let db = Connection::open_with_flags(&path, OpenFlags::SQLITE_OPEN_READ_ONLY).unwrap();
        let initial: (String, i64, i64, i64) = db
            .query_row(
                "SELECT cursor, (SELECT COUNT(receipt) FROM work), (SELECT COUNT(*) FROM inbox),
                        (SELECT user_version FROM pragma_user_version) FROM progress WHERE id = 1",
                [],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
            )
            .unwrap();
        assert_eq!(initial, ("0".to_owned(), 0, 0, 1));
        opening.join().unwrap().unwrap().unwrap();
    });
}

#[test]
fn a_failed_backfill_leaves_the_old_journal_intact_for_a_retry() {
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path();
    let stream = stream("https://ledger.example", "pot", None).unwrap();
    std::fs::create_dir_all(stream.directory(home)).unwrap();
    let db = journal(home, &stream);
    db.execute_batch(
        "CREATE TABLE progress (id INTEGER PRIMARY KEY, cursor TEXT NOT NULL);
         INSERT INTO progress VALUES (1, '42');
         CREATE TABLE work (event_id TEXT PRIMARY KEY, wrong_name TEXT, plan_id TEXT, receipt TEXT);
         INSERT INTO work VALUES ('event-1', '{}', 'plan-1', 'verified');",
    )
    .unwrap();
    let pot = open_pot(home);
    let open = || Follower::open(home, stream.clone(), pot.clone());
    assert!(open().is_err());
    let added: i64 = db
        .query_row(
            "SELECT COUNT(*) FROM sqlite_master WHERE name IN
                ('inbox', 'stream_instance', 'inbox_unrouted', 'work_open')",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(added, 0);

    db.execute_batch("ALTER TABLE work RENAME COLUMN wrong_name TO event")
        .unwrap();
    let progress = open().unwrap().unwrap().progress().unwrap();
    assert_eq!(progress.downloaded_cursor, "42");
    assert_eq!(
        (progress.downloaded, progress.pending, progress.verified),
        (1, 0, 1)
    );
}

/// Commits, and loses the answer of the first commit.
struct LosesAnswer(ScopedPot, AtomicBool);

impl Pot for LosesAnswer {
    async fn ask(&self, payload: Payload) -> Result<OperationResult, BoundaryError> {
        let is_commit = payload.operation() == Operation::Commit;
        let answer = self.0.call(payload).await?;
        match is_commit && !self.1.swap(true, Ordering::SeqCst) {
            true => Err(BoundaryError::domain("write_outcome_unknown", "lost")),
            false => Ok(answer),
        }
    }
}

/// Says of the first commit that a reset or a restore took it back.
struct Undoes(ScopedPot, AtomicBool);

impl Pot for Undoes {
    async fn ask(&self, payload: Payload) -> Result<OperationResult, BoundaryError> {
        let mut answer = self.0.call(payload).await?;
        if let OperationResult::Commit(commit) = &mut answer {
            if !self.1.swap(true, Ordering::SeqCst) {
                commit.ok = false;
                commit.status = "undone".to_owned();
            }
        }
        Ok(answer)
    }
}

/// LED-5: an undone plan is no reason to refuse its merge.
#[tokio::test]
async fn a_merge_whose_plan_was_undone_asks_for_another_one() {
    let ledger = Ledger::start(vec![delivery("a", &merged(1))]).await;
    let dir = tempfile::tempdir().unwrap();
    let pot = Undoes(open_pot(dir.path()), AtomicBool::new(false));
    let mut follower = Follower::open(dir.path(), ledger.stream(), pot)
        .unwrap()
        .unwrap();
    let done = pass(&mut follower).await.unwrap();
    assert_eq!((done.verified, &done.refused), (1, &Vec::new()));
}

#[test]
fn a_journal_is_where_the_python_follower_left_it() {
    // Both names are from `stream_directory` in `ledger_follow.py`.
    let home = Path::new("/home");
    for (endpoint, pot, feed, name) in [
        (
            "https://ledger.example/base/",
            "p\u{f6}t \u{1f600}\"",
            Some("feed-1"),
            "14d31232e2221674fe8bd5009dbe2e32f755b575fc0937bd6e8c768df4a8644c",
        ),
        (
            "https://ledger.example",
            "pot-1",
            Some("pot-1"),
            "84f557e4611cd410eb5efd1e677107ac6c378523dcd81cf02a820ef117945c09",
        ),
    ] {
        let directory = stream(endpoint, pot, feed).unwrap().directory(home);
        assert_eq!(directory, home.join("ledger-sync").join(name));
    }
    for endpoint in [
        "http://ledger.example",
        "https://user@ledger.example",
        "https://ledger.example?a=b",
        "ledger",
    ] {
        assert!(stream(endpoint, "pot", None).is_err(), "{endpoint}");
    }
    assert!(stream("http://[::1]:8080", "pot", None).is_ok());
}

#[tokio::test]
async fn only_public_merges_become_facts_and_a_restart_repeats_nothing() {
    let mut private = merged(2);
    private["repository"]["private"] = json!(true);
    let mut closed = merged(3);
    closed["pull_request"]["merged"] = json!(false);
    let mut revoked = delivery("d", &merged(4));
    revoked["access"] = json!("revoke");
    let ledger = Ledger::start(vec![
        delivery("a", &merged(1)),
        delivery("b", &private),
        delivery("c", &closed),
        revoked,
        // The provider can deliver one merge twice.
        delivery("e", &merged(1)),
    ])
    .await;
    // Only the first ledgers have this route.
    ledger.change(|shown| (shown.group, shown.page) = ("bindings", 2));
    let dir = tempfile::tempdir().unwrap();
    let pot = open_pot(dir.path());
    let mut follower = Follower::open(dir.path(), ledger.stream(), pot.clone())
        .unwrap()
        .unwrap();
    let other = Follower::open(dir.path(), ledger.stream(), pot.clone()).unwrap();
    assert!(other.is_none(), "two followers of one stream");

    let first = pass(&mut follower).await.unwrap();
    assert_eq!((first.verified, first.has_more), (1, true));
    drop(follower);
    let mut follower = Follower::open(dir.path(), ledger.stream(), pot.clone())
        .unwrap()
        .unwrap();
    while pass(&mut follower).await.unwrap().has_more {}
    assert_eq!(pass(&mut follower).await.unwrap(), Pass::default());
    let progress = json!(follower.progress().unwrap());
    assert_eq!(
        progress,
        json!({ "downloaded_cursor": "5", "downloaded": 5, "pending": 0, "verified": 1 })
    );
    assert_eq!(size(&pot).0, 1);

    let journal = journal(dir.path(), &ledger.stream());
    let kept: String = journal
        .query_row(
            "SELECT envelope FROM inbox WHERE event_id = '[\"github\",\"d\"]'",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert!(!kept.contains("Example"), "{kept}");

    let found = ask(&pot, "search", json!({ "query": "PR #1 merged" }));
    let found = found.to_string();
    assert!(found.contains("https://github.com/Example/Pay.ments/pull/1"));
    assert!(found.contains("activity:github:pr:example/pay.ments:1"));
    assert!(found.contains("repo:example-pay-ments"));
}

#[tokio::test]
async fn a_lost_answer_a_lost_grant_and_a_new_stream_write_nothing_twice() {
    let ledger = Ledger::start(vec![delivery("a", &merged(1))]).await;
    let dir = tempfile::tempdir().unwrap();
    let pot = open_pot(dir.path());
    let losing = LosesAnswer(pot.clone(), AtomicBool::new(false));
    let open = || Follower::open(dir.path(), ledger.stream(), pot.clone());
    let mut follower = Follower::open(dir.path(), ledger.stream(), losing)
        .unwrap()
        .unwrap();
    let lost = pass(&mut follower).await.unwrap_err();
    assert!(matches!(lost, Trouble::Pot(_)), "{lost}");
    assert_eq!(follower.progress().unwrap().pending, 1);
    drop(follower);

    ledger.change(|shown| shown.is_denied = true);
    let mut follower = open().unwrap().unwrap();
    let denied = pass(&mut follower).await.unwrap_err();
    assert!(denied.is_final());
    assert_eq!(follower.progress().unwrap().pending, 1);

    // The replay drops the work, and finds the plan again by its key.
    ledger.change(|shown| {
        shown.is_denied = false;
        shown.instance = "b".repeat(64);
        shown.deliveries.push(delivery("b", &merged(2)));
    });
    let replayed = pass(&mut follower).await.unwrap();
    assert_eq!((replayed.verified, size(&pot).0), (2, 2));

    // The receipts outlive a stream, so another replay has nothing to do.
    ledger.change(|shown| shown.instance = "c".repeat(64));
    assert_eq!(pass(&mut follower).await.unwrap().verified, 0);
    drop(follower);
    let journal_file = ledger.stream().directory(dir.path()).join("work.sqlite3");
    std::fs::remove_file(journal_file).unwrap();
    let rebuilt = pass(&mut open().unwrap().unwrap()).await.unwrap();
    assert_eq!((rebuilt.verified, size(&pot).0), (2, 2));
}

#[tokio::test]
async fn a_gap_stops_the_follower_until_someone_accepts_it() {
    let deliveries = (1..=4).map(|n| delivery(&n.to_string(), &merged(n)));
    let ledger = Ledger::start(deliveries.collect()).await;
    ledger.change(|shown| shown.page = 1);
    let dir = tempfile::tempdir().unwrap();
    let pot = open_pot(dir.path());
    let mut follower = Follower::open(dir.path(), ledger.stream(), pot.clone())
        .unwrap()
        .unwrap();
    pass(&mut follower).await.unwrap();

    ledger.change(|shown| shown.floor = 3);
    let gap = pass(&mut follower).await.unwrap_err();
    assert!(gap.is_final());
    assert!(
        matches!(&gap, Trouble::Gap { earliest: Some(cursor) } if cursor == "3"),
        "{gap}"
    );
    assert_eq!(follower.progress().unwrap().downloaded_cursor, "1");

    let rest = follower.fetch(true).await.unwrap();
    assert_eq!(follower.apply(rest, || false).await.unwrap().verified, 1);
    assert_eq!(follower.progress().unwrap().downloaded_cursor, "4");
    assert_eq!(size(&pot).0, 2);
}

#[tokio::test]
async fn a_page_with_a_foreign_delivery_changes_nothing() {
    let mut foreign = delivery("b", &merged(2));
    foreign["feed_id"] = json!("another feed");
    let ledger = Ledger::start(vec![delivery("a", &merged(1)), foreign]).await;
    let dir = tempfile::tempdir().unwrap();
    let pot = open_pot(dir.path());
    let mut follower = Follower::open(dir.path(), ledger.stream(), pot.clone())
        .unwrap()
        .unwrap();
    let refused = pass(&mut follower).await.unwrap_err();
    assert!(matches!(refused, Trouble::Page(_)), "{refused}");
    assert_eq!(follower.progress().unwrap().downloaded, 0);
    assert_eq!(size(&pot).0, 0);
}

/// A journal of the Python follower, whose plans the pot has or not.
#[tokio::test]
async fn a_python_journal_goes_on_with_its_saved_plan() {
    let ledger = Ledger::start(Vec::new()).await;
    let dir = tempfile::tempdir().unwrap();
    let pot = open_pot(dir.path());
    let directory = ledger.stream().directory(dir.path());
    std::fs::create_dir_all(&directory).unwrap();
    let db = Connection::open(directory.join("work.sqlite3")).unwrap();
    db.execute_batch(
        "CREATE TABLE progress (id INTEGER PRIMARY KEY CHECK(id=1), cursor TEXT NOT NULL);
         INSERT INTO progress VALUES (1, '0');
         CREATE TABLE work (event_id TEXT PRIMARY KEY, event TEXT NOT NULL, plan_id TEXT,
             receipt TEXT);
         CREATE TABLE stream_instance (id INTEGER PRIMARY KEY CHECK(id=1), value TEXT NOT NULL);",
    )
    .unwrap();
    db.execute(
        "INSERT INTO stream_instance VALUES (1, ?1)",
        ["a".repeat(64)],
    )
    .unwrap();
    let key = |number: u64| format!("{SOURCE}:pr:{number}:merge");
    let proposal = json!({ "mutation": { "idempotency_key": key(1), "operations": [{
        "op": "append_event", "verb": "merged_pr", "occurred_at": "2026-01-01T10:00:00+00:00",
        "subject": { "key": format!("activity:{}", key(1)), "type": "Activity" },
        "targets": [{ "key": "repo:github.com/example/pay", "type": "Repository" }],
        "description": "PR #1 merged in example/pay",
        "evidence": [{ "source_ref": "https://github.com/example/pay/pull/1",
            "authority": "external_system" }],
    }] } });
    let old = ask(&pot, "propose", proposal);
    assert_eq!(old["ok"], true, "{old}");
    // The pot has the plan of the first merge under its old payload, but the
    // journal lost its ID. The second plan is gone.
    for (number, plan) in [(1, None), (2, Some("mutation-plan:gone"))] {
        let event = json!({
            "event_id": key(number), "source_id": SOURCE, "provider": "github",
            "kind": "pr.merged", "occurred_at": "2026-01-01T10:00:00+00:00",
            "payload": {
                "repository": "example/pay", "number": number, "pr_id": number,
                "citation": format!("https://github.com/example/pay/pull/{number}"),
            },
        });
        db.execute(
            "INSERT INTO work (event_id, event, plan_id) VALUES (?1, ?2, ?3)",
            rusqlite::params![key(number), event.to_string(), plan],
        )
        .unwrap();
    }
    drop(db);

    let mut follower = Follower::open(dir.path(), ledger.stream(), pot.clone())
        .unwrap()
        .unwrap();
    let done = pass(&mut follower).await.unwrap();
    assert_eq!((done.verified, &done.refused), (2, &Vec::new()));
    assert_eq!(size(&pot).0, 2);
    let receipt: String = journal(dir.path(), &ledger.stream())
        .query_row("SELECT receipt FROM work ORDER BY rowid", [], |row| {
            row.get(0)
        })
        .unwrap();
    let receipt: Value = serde_json::from_str(&receipt).unwrap();
    assert_eq!(receipt["plan_id"], old["plan_id"]);
}
