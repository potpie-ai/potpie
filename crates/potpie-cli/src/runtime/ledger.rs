//! The follower that records the merges of a ledger stream in a pot.
//!
//! The rules are `LED-1` to `LED-10` in `spec/rust-port/core-invariants.md`.
//! The Python follower wrote the same journal, so its place, its tables and
//! what they hold must not change.

use std::fmt::Write as _;
use std::fs::{self, File};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::time::Duration;

use potpie_core::claims::UtcMicros;
use potpie_core::protocol::requests::{CommitRequest, ProposeRequest};
use potpie_core::protocol::results::{GraphMutationCommitResult, GraphMutationProposal};
use potpie_core::protocol::{BoundaryError, OperationResult, Payload};
use potpie_engine::ScopedPot;
use reqwest::{StatusCode, Url};
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use thiserror::Error;

const PAGE: usize = 100;
const TIMEOUT: Duration = Duration::from_secs(15);
const START: &str = "0";

/// One stream of a ledger, and the pot that it goes to.
#[derive(Clone)]
pub struct Stream {
    /// Base URL of the ledger service.
    pub endpoint: String,
    /// Secret bearer token for the feed.
    pub token: String,
    /// Destination pot ID.
    pub pot: String,
    /// Provider source ID within the feed.
    pub source: String,
    /// Feed identifier, which defaults to the pot ID.
    pub feed: String,
}

impl Stream {
    /// What the environment names, if it names a pot or a source.
    pub fn from_env(variable: impl Fn(&str) -> Option<String>) -> Result<Option<Self>, String> {
        let get = |name| variable(name).unwrap_or_default().trim().to_owned();
        let (pot, source) = (get("LEDGER_POT_ID"), get("LEDGER_SOURCE"));
        if pot.is_empty() && source.is_empty() {
            return Ok(None);
        }
        let (endpoint, token) = (get("POTPIE_LEDGER_URL"), get("POTPIE_LEDGER_TOKEN"));
        if [&pot, &source, &endpoint, &token]
            .iter()
            .any(|one| one.is_empty())
        {
            return Err(
                "a ledger needs LEDGER_POT_ID, LEDGER_SOURCE, POTPIE_LEDGER_URL and \
                 POTPIE_LEDGER_TOKEN"
                    .to_owned(),
            );
        }
        let feed = Some(get("POTPIE_LEDGER_FEED_ID")).filter(|feed| !feed.is_empty());
        let stream = Self {
            endpoint: endpoint.trim_end_matches('/').to_owned(),
            token,
            feed: feed.unwrap_or_else(|| pot.clone()),
            pot,
            source,
        };
        stream.check()?;
        Ok(Some(stream))
    }

    fn check(&self) -> Result<(), String> {
        let mut source = self.source.bytes();
        let starts = source
            .next()
            .is_some_and(|first| first.is_ascii_alphanumeric());
        let is_plain = |byte: u8| byte.is_ascii_alphanumeric() || b"_.:-".contains(&byte);
        if !starts || !source.all(is_plain) || self.source.len() > 256 {
            return Err("the ledger source is not valid".to_owned());
        }
        let url = Url::parse(&self.endpoint).map_err(|_| "the ledger URL is not valid")?;
        let is_local = matches!(url.host_str(), Some("127.0.0.1" | "[::1]" | "localhost"));
        if url.scheme() != "https" && !(url.scheme() == "http" && is_local) {
            return Err("use HTTPS for a remote ledger".to_owned());
        }
        let has_more = !url.username().is_empty()
            || url.password().is_some()
            || url.query().is_some()
            || url.fragment().is_some();
        if url.host_str().is_none() || has_more {
            return Err("the ledger URL is not valid".to_owned());
        }
        Ok(())
    }

    /// Where the journal of this stream is.
    pub fn directory(&self, home: &Path) -> PathBuf {
        let mut scope = vec![&self.endpoint, &self.pot, &self.source];
        if self.feed != self.pot {
            scope.push(&self.feed);
        }
        let scope: Vec<_> = scope.into_iter().map(|one| ascii_json(one)).collect();
        let name = Sha256::digest(format!("[{}]", scope.join(", ")));
        home.join("ledger-sync").join(format!("{name:x}"))
    }

    fn url(&self, group: &str, what: &str) -> Result<Url, Trouble> {
        let url = Url::parse(&self.endpoint).ok();
        let url = url.and_then(|mut url| {
            url.path_segments_mut().ok()?.pop_if_empty().extend([
                "v1",
                group,
                &self.feed,
                "streams",
                &self.source,
                what,
            ]);
            Some(url)
        });
        url.ok_or_else(|| Trouble::Page("the ledger URL is not valid"))
    }
}

/// `json.dumps(text)`: every character outside ASCII is escaped.
fn ascii_json(text: &str) -> String {
    let mut out = String::new();
    for character in json!(text).to_string().chars() {
        if character.is_ascii() {
            out.push(character);
            continue;
        }
        for unit in character.encode_utf16(&mut [0; 2]) {
            write!(out, "\\u{unit:04x}").expect("writing to a String cannot fail");
        }
    }
    out
}

/// Why a pass stopped. What the journal has stays there.
#[derive(Debug, Error)]
pub enum Trouble {
    /// The ledger rejected the supplied credential.
    #[error("the ledger refused the token (HTTP {0})")]
    Denied(u16),
    /// The saved cursor precedes retained history.
    #[error(
        "the ledger no longer has what comes after the saved cursor; its earliest cursor is {}",
        earliest.as_deref().unwrap_or("unknown")
    )]
    Gap {
        /// Earliest cursor still available, if reported.
        earliest: Option<String>,
    },
    /// The ledger returned an unsuccessful HTTP status.
    #[error("the ledger answered HTTP {0}")]
    Http(u16),
    /// The request failed before a usable response arrived.
    #[error("the ledger did not answer: {0}")]
    Network(#[from] reqwest::Error),
    /// The response failed page validation.
    #[error("the ledger sent a page that cannot be used: {0}")]
    Page(&'static str),
    /// The local delivery journal could not be read or updated.
    #[error("the journal of the ledger failed: {0}")]
    Journal(#[from] rusqlite::Error),
    /// The destination rejected a graph operation.
    #[error("the pot did not answer: {} ({})", .0.message, .0.code)]
    Pot(BoundaryError),
}

impl Trouble {
    /// Whether only a person can help (`LED-8` and `LED-9`).
    pub fn is_final(&self) -> bool {
        matches!(self, Self::Denied(_) | Self::Gap { .. })
    }
}

#[derive(Deserialize)]
struct Page {
    #[serde(default)]
    stream_instance: Option<String>,
    events: Vec<Value>,
    next_cursor: String,
    has_more: bool,
    /// The cursor that an operator accepted instead of the saved one.
    #[serde(skip)]
    accepted: Option<String>,
}

/// A delivery, as the ledger sends it.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Envelope {
    #[serde(default = "first_version")]
    schema_version: u8,
    feed_id: String,
    account_id: String,
    source_id: String,
    provider: String,
    delivery_id: String,
    event_type: String,
    received_at: String,
    raw_payload: String,
    #[serde(default)]
    access: Access,
    event_id: String,
}

#[derive(Default, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Access {
    #[default]
    Event,
    Revoke,
}

const fn first_version() -> u8 {
    1
}

impl Envelope {
    fn read(event: Value, stream: &Stream) -> Result<Self, Trouble> {
        let mut envelope: Self =
            serde_json::from_value(event).map_err(|_| Trouble::Page("unknown envelope"))?;
        let named = [
            &envelope.account_id,
            &envelope.provider,
            &envelope.delivery_id,
            &envelope.event_type,
        ];
        let id = [&envelope.provider, &envelope.delivery_id].map(|one| ascii_json(one));
        let fits = envelope.schema_version == 1
            && named.iter().all(|one| !one.is_empty())
            && instant(&envelope.received_at).is_some()
            && envelope.event_id == format!("[{}]", id.join(","))
            && envelope.source_id == stream.source
            && envelope.feed_id == stream.feed;
        if !fits {
            return Err(Trouble::Page("an envelope is not of this stream"));
        }
        if envelope.access == Access::Revoke {
            envelope.raw_payload = "{}".to_owned();
        }
        Ok(envelope)
    }

    /// The merge that this delivery reports, if it is one in a public
    /// repository (`LED-3`).
    fn merge(&self) -> Option<Merge> {
        let is_pull_request = self.provider == "github" && self.event_type == "pull_request";
        if self.access == Access::Revoke || !is_pull_request {
            return None;
        }
        let body: Value = serde_json::from_str(&self.raw_payload).ok()?;
        let (repository, pull) = (&body["repository"], &body["pull_request"]);
        let id = &repository["id"];
        let is_public_merge = body["action"] == "closed"
            && pull["merged"] == true
            && repository["private"] == false
            && format!("github:{id}") == self.source_id;
        if !is_public_merge {
            return None;
        }
        let occurred_at = pull["merged_at"].as_str()?;
        instant(occurred_at)?;
        let name = repository["full_name"].as_str()?;
        let positive = |field: &str| pull[field].as_u64().filter(|&number| number > 0);
        let (pr_id, number) = (positive("id")?, positive("number")?);
        is_repository(name).then(|| Merge {
            provider: "github".to_owned(),
            kind: "pr.merged".to_owned(),
            source_id: self.source_id.clone(),
            event_id: format!("{}:pr:{pr_id}:merge", self.source_id),
            occurred_at: occurred_at.to_owned(),
            payload: MergedPull {
                pr_id,
                number,
                repository: name.to_owned(),
                citation: pull_url(name, number),
            },
        })
    }
}

/// The time that a text says, if it also says its offset.
fn instant(text: &str) -> Option<UtcMicros> {
    let has_offset = text.ends_with(['Z', 'z'])
        || text.len() > 6 && b"+-".contains(&text.as_bytes()[text.len() - 6]);
    UtcMicros::parse_iso8601(text).ok().filter(|_| has_offset)
}

fn is_repository(name: &str) -> bool {
    let is_part = |part: &str| {
        let is_plain = |byte: u8| byte.is_ascii_alphanumeric() || b"_.-".contains(&byte);
        !part.is_empty() && part.bytes().all(is_plain)
    };
    let parts = name.split_once('/');
    parts.is_some_and(|(owner, name)| is_part(owner) && is_part(name))
}

fn pull_url(repository: &str, number: u64) -> String {
    format!("https://github.com/{repository}/pull/{number}")
}

/// A merge, as the journal keeps it.
#[derive(Serialize, Deserialize)]
struct Merge {
    provider: String,
    kind: String,
    source_id: String,
    event_id: String,
    occurred_at: String,
    payload: MergedPull,
}

#[derive(Serialize, Deserialize)]
struct MergedPull {
    pr_id: u64,
    number: u64,
    repository: String,
    citation: String,
}

impl Merge {
    fn is_of(&self, source: &str) -> bool {
        let pull = &self.payload;
        self.provider == "github"
            && self.kind == "pr.merged"
            && self.source_id == source
            && self.event_id == format!("{source}:pr:{}:merge", pull.pr_id)
            && is_repository(&pull.repository)
            && pull.citation == pull_url(&pull.repository, pull.number)
    }

    fn operation(&self) -> Value {
        let pull = &self.payload;
        let repository = pull.repository.to_lowercase();
        let parts = repository.split(|c: char| !c.is_ascii_alphanumeric());
        let slug: Vec<_> = parts.filter(|part| !part.is_empty()).collect();
        self.event(
            &format!("activity:github:pr:{repository}:{}", pull.number),
            &format!("repo:{}", slug.join("-")),
        )
    }

    /// What the first Python follower asked for. Its plan can own the key.
    fn first_operation(&self) -> Value {
        self.event(
            &format!("activity:{}", self.event_id),
            &format!("repo:github.com/{}", self.payload.repository),
        )
    }

    fn event(&self, subject: &str, repository: &str) -> Value {
        let pull = &self.payload;
        json!({
            "op": "append_event",
            "verb": "merged_pr",
            "occurred_at": self.occurred_at,
            "subject": { "key": subject, "type": "Activity" },
            "targets": [{ "key": repository, "type": "Repository" }],
            "description": format!("PR #{} merged in {}", pull.number, pull.repository),
            "evidence": [{ "source_ref": pull.citation, "authority": "external_system" }],
        })
    }
}

/// How far a journal is.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Progress {
    /// Cursor saved with the last downloaded page.
    pub downloaded_cursor: String,
    /// Number of deliveries stored locally.
    pub downloaded: u64,
    /// Work still waiting to be published.
    pub pending: u64,
    /// Merges whose writes have been verified.
    pub verified: u64,
}

struct Work {
    event_id: String,
    merge: Merge,
    plan_id: Option<String>,
}

/// The deliveries and the work of one stream, in SQLite.
struct Journal(Connection);

impl Journal {
    fn open(path: &Path) -> rusqlite::Result<Self> {
        let db = Connection::open(path)?;
        db.busy_timeout(Duration::from_secs(10))?;
        db.execute_batch(
            "CREATE TABLE IF NOT EXISTS progress (
                 id INTEGER PRIMARY KEY CHECK (id = 1), cursor TEXT NOT NULL);
             INSERT OR IGNORE INTO progress (id, cursor) VALUES (1, '0');
             CREATE TABLE IF NOT EXISTS stream_instance (
                 id INTEGER PRIMARY KEY CHECK (id = 1), value TEXT NOT NULL);
             CREATE TABLE IF NOT EXISTS inbox (
                 event_id TEXT PRIMARY KEY, envelope TEXT NOT NULL,
                 routed INTEGER NOT NULL DEFAULT 0);
             CREATE TABLE IF NOT EXISTS work (
                 event_id TEXT PRIMARY KEY, event TEXT NOT NULL, plan_id TEXT, receipt TEXT);
             -- Deliveries stay, so a pass must not read them all to find the new ones.
             CREATE INDEX IF NOT EXISTS inbox_unrouted ON inbox (routed) WHERE routed = 0;
             CREATE INDEX IF NOT EXISTS work_open ON work (receipt) WHERE receipt IS NULL;",
        )?;
        let version: i64 = db.query_row("PRAGMA user_version", [], |row| row.get(0))?;
        if version == 0 {
            db.execute_batch(
                "BEGIN IMMEDIATE;
                 INSERT OR IGNORE INTO inbox (event_id, envelope, routed)
                     SELECT event_id, event, 1 FROM work;
                 PRAGMA user_version = 1;
                 COMMIT;",
            )?;
        }
        Ok(Self(db))
    }

    /// The cursor, and the identity of its stream if one is known.
    fn position(&self) -> rusqlite::Result<(String, Option<String>)> {
        let cursor = "SELECT cursor FROM progress WHERE id = 1";
        let instance = "SELECT value FROM stream_instance WHERE id = 1";
        let instance = self.0.query_row(instance, [], |row| row.get(0));
        Ok((
            self.0.query_row(cursor, [], |row| row.get(0))?,
            instance.optional()?,
        ))
    }

    /// Saves a page and its cursor (`LED-2`).
    fn save(&mut self, page: Page, stream: &Stream) -> Result<(), Trouble> {
        let (mut cursor, known) = self.position()?;
        let is_new = match (&page.stream_instance, &known) {
            (None, Some(_)) => return Err(Trouble::Page("it does not say its stream")),
            (Some(new), _) if !is_identity(new) => {
                return Err(Trouble::Page("the identity of its stream is not valid"));
            }
            (new, known) => new != known,
        };
        if is_new {
            START.clone_into(&mut cursor);
        }
        if let Some(accepted) = page.accepted {
            if position(&accepted) < position(&cursor) {
                return Err(Trouble::Page("its history moved backwards"));
            }
            cursor = accepted;
        }
        let moves_back = position(&page.next_cursor)
            .zip(position(&cursor))
            .is_some_and(|(next, cursor)| next < cursor);
        let is_whole = match page.events.is_empty() {
            true => !page.has_more && page.next_cursor == cursor,
            false => page.next_cursor != cursor && page.events.len() <= PAGE,
        };
        if moves_back || !is_whole {
            return Err(Trouble::Page("its cursor does not fit"));
        }

        let change = self.0.transaction()?;
        if is_new {
            change.execute("DELETE FROM work WHERE receipt IS NULL", [])?;
            change.execute("DELETE FROM inbox", [])?;
            change.execute(
                "INSERT OR REPLACE INTO stream_instance VALUES (1, ?1)",
                [&page.stream_instance],
            )?;
        }
        for event in page.events {
            if event.get("schema_version").is_some() {
                let envelope = Envelope::read(event, stream)?;
                change.execute(
                    "INSERT OR IGNORE INTO inbox (event_id, envelope) VALUES (?1, ?2)",
                    params![envelope.event_id, json!(envelope).to_string()],
                )?;
                continue;
            }
            // The first ledgers sent merges instead of deliveries.
            let merge = serde_json::from_value(event).ok();
            let merge: Merge = merge
                .filter(|merge: &Merge| merge.is_of(&stream.source))
                .ok_or(Trouble::Page("an event is not of this stream"))?;
            let saved = json!(merge).to_string();
            for table in [
                "INSERT OR IGNORE INTO inbox (event_id, envelope, routed) VALUES (?1, ?2, 1)",
                "INSERT OR IGNORE INTO work (event_id, event) VALUES (?1, ?2)",
            ] {
                change.execute(table, params![merge.event_id, saved])?;
            }
        }
        change.execute(
            "UPDATE progress SET cursor = ?1 WHERE id = 1",
            [&page.next_cursor],
        )?;
        Ok(change.commit()?)
    }

    /// Makes work of the saved deliveries, or skips them (`LED-3`).
    fn route(&mut self) -> rusqlite::Result<()> {
        let change = self.0.transaction()?;
        {
            let mut saved = change
                .prepare("SELECT rowid, envelope FROM inbox WHERE routed = 0 ORDER BY rowid")?;
            let mut work =
                change.prepare("INSERT OR IGNORE INTO work (event_id, event) VALUES (?1, ?2)")?;
            let mut done = change.prepare("UPDATE inbox SET routed = 1 WHERE rowid = ?1")?;
            let saved = saved.query_map([], |row| Ok((row.get(0)?, row.get(1)?)))?;
            // Read first, because the loop changes what the query looks for.
            for (row, envelope) in saved.collect::<rusqlite::Result<Vec<(i64, String)>>>()? {
                let envelope = serde_json::from_str::<Envelope>(&envelope).ok();
                if let Some(merge) = envelope.and_then(|envelope| envelope.merge()) {
                    work.execute(params![merge.event_id, json!(merge).to_string()])?;
                }
                done.execute([row])?;
            }
        }
        change.commit()
    }

    fn open_work(&self) -> rusqlite::Result<Vec<Work>> {
        let mut found = self.0.prepare(
            "SELECT event_id, event, plan_id FROM work WHERE receipt IS NULL ORDER BY rowid",
        )?;
        let found = found.query_map([], |row| {
            let event: String = row.get(1)?;
            let merge = serde_json::from_str(&event).map_err(|error| {
                let kind = rusqlite::types::Type::Text;
                rusqlite::Error::FromSqlConversionFailure(1, kind, Box::new(error))
            })?;
            Ok(Work {
                event_id: row.get(0)?,
                merge,
                plan_id: row.get(2)?,
            })
        })?;
        found.collect()
    }

    fn set(&self, column: &str, event_id: &str, value: &str) -> rusqlite::Result<()> {
        let change = format!("UPDATE work SET {column} = ?1 WHERE event_id = ?2");
        self.0.execute(&change, [value, event_id]).map(drop)
    }

    fn progress(&self) -> rusqlite::Result<Progress> {
        self.0.query_row(
            "SELECT (SELECT cursor FROM progress WHERE id = 1),
                    (SELECT COUNT(*) FROM inbox),
                    (SELECT COUNT(*) FROM inbox WHERE routed = 0)
                        + (SELECT COUNT(*) FROM work WHERE receipt IS NULL),
                    (SELECT COUNT(receipt) FROM work)",
            [],
            |row| {
                Ok(Progress {
                    downloaded_cursor: row.get(0)?,
                    downloaded: row.get(1)?,
                    pending: row.get(2)?,
                    verified: row.get(3)?,
                })
            },
        )
    }
}

fn is_identity(text: &str) -> bool {
    let is_hex = |byte: u8| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte);
    text.len() == 64 && text.bytes().all(is_hex)
}

/// A cursor as a number, if it is one.
fn position(cursor: &str) -> Option<u64> {
    let is_number = (1..=19).contains(&cursor.len()) && cursor.bytes().all(|b| b.is_ascii_digit());
    is_number.then(|| cursor.parse().ok()).flatten()
}

/// The pot that a follower writes to.
pub trait Pot {
    /// Submits one operation to the stream's destination pot.
    fn ask(
        &self,
        payload: Payload,
    ) -> impl Future<Output = Result<OperationResult, BoundaryError>> + Send;
}

impl Pot for ScopedPot {
    fn ask(
        &self,
        payload: Payload,
    ) -> impl Future<Output = Result<OperationResult, BoundaryError>> + Send {
        self.call(payload)
    }
}

/// What one pass did.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Pass {
    /// Whether the page had deliveries.
    pub moved: bool,
    /// Whether the ledger reports another page.
    pub has_more: bool,
    /// Number of merges verified in this pass.
    pub verified: usize,
    /// The merges that wait for the next pass, and why.
    pub refused: Vec<(String, String)>,
}

enum Settled {
    Verified(Value),
    Refused(String),
}

struct Ledger {
    stream: Stream,
    http: reqwest::Client,
}

impl Ledger {
    async fn get(
        &self,
        group: &str,
        after: &str,
        instance: &str,
    ) -> Result<(StatusCode, Value), Trouble> {
        let request = self
            .http
            .get(self.stream.url(group, "events")?)
            .query(&[("after", after), ("after_instance", instance)])
            .query(&[("limit", PAGE)])
            .bearer_auth(&self.stream.token);
        let answer = request.send().await?;
        let status = answer.status();
        let body = answer.bytes().await?;
        Ok((status, serde_json::from_slice(&body).unwrap_or_default()))
    }
}

/// The only follower of its stream, while it lives (`LED-1`).
pub struct Follower<P> {
    ledger: Ledger,
    publisher: Publisher<P>,
    journal: Journal,
    _lock: File,
}

impl<P: Pot + Sync> Follower<P> {
    /// Nothing if another process follows the stream.
    pub fn open(home: &Path, stream: Stream, pot: P) -> Result<Option<Self>, String> {
        let directory = stream.directory(home);
        let failed = |error: std::io::Error| format!("{}: {error}", directory.display());
        fs::create_dir_all(&directory).map_err(failed)?;
        let mut options = File::options();
        options.read(true).write(true).create(true).truncate(false);
        #[cfg(unix)]
        {
            use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
            let private = fs::Permissions::from_mode(0o700);
            fs::set_permissions(&directory, private).map_err(failed)?;
            options.mode(0o600);
        }
        let lock = options
            .open(directory.join("follow.lock"))
            .map_err(failed)?;
        match lock.try_lock() {
            Ok(()) => {}
            Err(fs::TryLockError::WouldBlock) => return Ok(None),
            Err(fs::TryLockError::Error(error)) => return Err(failed(error)),
        }
        let journal = Journal::open(&directory.join("work.sqlite3"));
        let http = http_client();
        Ok(Some(Self {
            ledger: Ledger {
                stream,
                http: http.map_err(|error| error.to_string())?,
            },
            publisher: Publisher(pot),
            journal: journal.map_err(|error| error.to_string())?,
            _lock: lock,
        }))
    }

    /// Reads the durable progress of the open follower.
    pub fn progress(&self) -> Result<Progress, Trouble> {
        Ok(self.journal.progress()?)
    }

    /// Asks for the next page. It changes nothing, so the caller can drop it.
    pub async fn fetch(&mut self, accept_gap: bool) -> Result<Fetched, Trouble> {
        let (after, known) = self.journal.position()?;
        let known = known.unwrap_or_default();
        let mut group = "feeds";
        let mut answer = self.ledger.get(group, &after, &known).await?;
        if answer.0 == StatusCode::NOT_FOUND {
            // The first ledgers know only this route.
            group = "bindings";
            answer = self.ledger.get(group, &after, &known).await?;
        }
        if answer.0 == StatusCode::CONFLICT {
            if let Some(identity) = refusal(&answer.1, "stream_changed").and_then(identity) {
                answer = self.ledger.get(group, START, &identity).await?;
            }
        }
        let mut accepted = None;
        if answer.0 == StatusCode::GONE {
            let detail = refusal(&answer.1, "cursor_expired");
            let earliest = detail.and_then(|detail| detail["earliest_cursor"].as_str());
            let earliest = earliest.filter(|cursor| position(cursor).is_some());
            let earliest = earliest.map(str::to_owned);
            match (&earliest, detail.and_then(identity)) {
                (Some(cursor), Some(identity)) if accept_gap => {
                    answer = self.ledger.get(group, cursor, &identity).await?;
                    accepted = earliest;
                }
                _ => return Err(Trouble::Gap { earliest }),
            }
        }
        match answer.0 {
            status if status.is_success() => {}
            StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN => {
                return Err(Trouble::Denied(answer.0.as_u16()));
            }
            StatusCode::GONE => return Err(Trouble::Gap { earliest: accepted }),
            status => return Err(Trouble::Http(status.as_u16())),
        }
        let page: Page =
            serde_json::from_value(answer.1).map_err(|_| Trouble::Page("it is not a page"))?;
        Ok(Fetched(Page { accepted, ..page }))
    }

    /// Saves a page, and then publishes everything that waits, until
    /// `stopping` says so (`LED-4` and `LED-10`).
    pub async fn apply(
        &mut self,
        Fetched(page): Fetched,
        stopping: impl Fn() -> bool,
    ) -> Result<Pass, Trouble> {
        let mut pass = Pass {
            moved: !page.events.is_empty(),
            has_more: page.has_more,
            ..Pass::default()
        };
        self.journal.save(page, &self.ledger.stream)?;
        self.journal.route()?;
        for work in self.journal.open_work()? {
            if stopping() {
                break;
            }
            let event_id = work.event_id.clone();
            match self.settle(work).await? {
                Settled::Verified(receipt) => {
                    let receipt = receipt.to_string();
                    self.journal.set("receipt", &event_id, &receipt)?;
                    pass.verified += 1;
                }
                Settled::Refused(reason) => pass.refused.push((event_id, reason)),
            }
        }
        Ok(pass)
    }

    /// Commits a merge under its own key (`LED-5`).
    async fn settle(&mut self, work: Work) -> Result<Settled, Trouble> {
        let mut saved = work.plan_id;
        for _ in 0..2 {
            let plan_id = match saved.take() {
                Some(plan_id) => plan_id,
                None => match self.publisher.propose(&work.event_id, &work.merge).await? {
                    Ok(plan_id) => {
                        self.journal.set("plan_id", &work.event_id, &plan_id)?;
                        plan_id
                    }
                    Err(reason) => return Ok(Settled::Refused(reason)),
                },
            };
            let commit = self.publisher.commit(&plan_id).await?;
            let checked = commit.verification.as_ref().is_some_and(|check| check.ok);
            if commit.ok && checked {
                return Ok(Settled::Verified(json!({
                    "plan_id": plan_id,
                    "mutation_id": commit.mutation_id,
                    "verified": true,
                })));
            }
            let ended = ["expired", "conflict", "undone", "not_found"];
            let has_ended = ended.contains(&&*commit.status);
            if commit.ok || !has_ended {
                let check = commit.verification.and_then(|check| check.detail);
                let reason = commit.detail.or(check);
                return Ok(Settled::Refused(reason.unwrap_or(commit.status)));
            }
        }
        Ok(Settled::Refused(
            "the pot changed during every attempt".to_owned(),
        ))
    }
}

fn http_client() -> reqwest::Result<reqwest::Client> {
    reqwest::Client::builder()
        .connect_timeout(TIMEOUT)
        .read_timeout(TIMEOUT)
        .redirect(reqwest::redirect::Policy::none())
        .build()
}

/// How far the ledger itself is with a stream.
pub async fn captured_position(stream: &Stream) -> Result<Value, Trouble> {
    let http = http_client()?;
    let get = |url| http.get(url).bearer_auth(&stream.token).send();
    let mut answer = get(stream.url("feeds", "status")?).await?;
    if answer.status() == StatusCode::NOT_FOUND {
        answer = get(stream.url("bindings", "status")?).await?;
    }
    match answer.status() {
        status if status.is_success() => {}
        status @ (StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN) => {
            return Err(Trouble::Denied(status.as_u16()));
        }
        status => return Err(Trouble::Http(status.as_u16())),
    }
    let body: Value = serde_json::from_slice(&answer.bytes().await?).unwrap_or_default();
    Ok(body["captured_position"].clone())
}

/// How far the journal of a stream is. A follower can be at work on it.
pub fn progress(home: &Path, stream: &Stream) -> Result<Progress, Trouble> {
    let path = stream.directory(home).join("work.sqlite3");
    if !path.exists() {
        return Ok(Progress {
            downloaded_cursor: START.to_owned(),
            downloaded: 0,
            pending: 0,
            verified: 0,
        });
    }
    Ok(Journal::open(&path)?.progress()?)
}

struct Publisher<P>(P);

impl<P: Pot + Sync> Publisher<P> {
    /// The ID of a plan that can be committed, or why there is none.
    async fn propose(&self, key: &str, merge: &Merge) -> Result<Result<String, String>, Trouble> {
        let mut proposal = self.plan(key, merge.operation()).await?;
        let mut issues = proposal.issues.iter();
        if issues.any(|issue| issue["code"] == "idempotency_key_reused") {
            proposal = self.plan(key, merge.first_operation()).await?;
        }
        let has_started = matches!(&*proposal.status, "committing" | "committed");
        if proposal.ok && (has_started || proposal.auto_applicable) {
            return Ok(Ok(proposal.plan_id));
        }
        let reason = proposal.detail.unwrap_or(proposal.status);
        Ok(Err(format!("the engine refused the merge: {reason}")))
    }

    async fn plan(&self, key: &str, operation: Value) -> Result<GraphMutationProposal, Trouble> {
        let mutation = json!({ "idempotency_key": key, "operations": [operation] });
        let Value::Object(mutation) = mutation else {
            unreachable!("the mutation is an object");
        };
        let request = Payload::Propose(ProposeRequest {
            mutation,
            ..ProposeRequest::default()
        });
        match self.0.ask(request).await.map_err(Trouble::Pot)? {
            OperationResult::Propose(proposal) => Ok(proposal),
            _ => unreachable!("an operation has its own result"),
        }
    }

    async fn commit(&self, plan_id: &str) -> Result<GraphMutationCommitResult, Trouble> {
        let request = Payload::Commit(CommitRequest {
            plan_id: plan_id.to_owned(),
            verify: true,
            ..CommitRequest::default()
        });
        match self.0.ask(request).await.map_err(Trouble::Pot)? {
            OperationResult::Commit(commit) => Ok(commit),
            _ => unreachable!("an operation has its own result"),
        }
    }
}

/// A page that is not saved yet.
pub struct Fetched(Page);

/// The detail of a refusal with this code.
fn refusal<'a>(body: &'a Value, code: &str) -> Option<&'a Value> {
    let detail = &body["detail"];
    (detail["code"] == code).then_some(detail)
}

fn identity(detail: &Value) -> Option<String> {
    let identity = detail["stream_instance"].as_str();
    let identity = identity.filter(|identity| is_identity(identity));
    identity.map(str::to_owned)
}
