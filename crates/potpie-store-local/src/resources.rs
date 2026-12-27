//! The texts of documents in one SQLite file per pot, with their hybrid index.
//!
//! The rules are `DOC-1` to `DOC-9` in `spec/rust-port/core-invariants.md`.
//! Each text is stored once, from the revision on that it is new in. FTS5 reads
//! it through a view, and the vectors of its windows are in a separate
//! `VectorFiles`, so that window and claim IDs never meet.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use potpie_core::document::{
    self, came_before, DocumentError, Imported, Manifest, ResourceId, Source,
};
use potpie_core::fts::build_fts5_match_expression;
use potpie_core::identity::pot_dir_name;
use potpie_core::redaction::redact_text;
use potpie_store::{
    embedding_windows, Documents, DurabilityMode, Embedder, Indexed, LocalStoreOptions, PotId,
    ResourceHit, ResourceIndex, ResourceIndexStatus, ResourceStore, Revision, StoreError,
};
use roaring::RoaringBitmap;
use rusqlite::{
    params, Connection, ErrorCode, OptionalExtension, Transaction, TransactionBehavior,
};

use crate::vector::VectorFiles;

const RRF_K: f64 = 60.0;
/// How many windows one call to the embedder takes.
const EMBED_BATCH: usize = 64;
const SNIPPET_CHARS: usize = 240;
/// How long a statement waits for another process.
const BUSY_TIMEOUT: Duration = Duration::from_secs(5);
/// WAL pages buffered before an automatic checkpoint in `DurabilityMode::Bulk`.
/// At 4 KiB pages this holds about 40 MiB before checkpointing; callers make
/// Bulk writes durable by calling [`SqliteResourceStore::sync_pot`].
const BULK_WAL_AUTOCHECKPOINT: i64 = 10_000;

/// Window lookup for a document-scoped semantic search. Kept separate from the
/// unscoped query so SQLite probes `chunks` by slug instead of scanning every
/// row of `windows` (which `(?1 IS NULL OR ...)` forced).
const SCOPED_WINDOWS_SQL: &str = "SELECT window_id FROM chunks JOIN windows USING (chunk_id)
                                  WHERE embedded = 1
                                    AND slug IN (SELECT value FROM json_each(?1))";

/// The tables of a pot's documents.
const SCHEMA: &str = "
    CREATE TABLE IF NOT EXISTS pot (
        id INTEGER PRIMARY KEY CHECK (id = 1),
        -- The graph revision of the last reset.
        purged INTEGER NOT NULL
    );
    INSERT OR IGNORE INTO pot VALUES (1, 0);
    CREATE TABLE IF NOT EXISTS documents (
        slug TEXT PRIMARY KEY,
        -- NULL after the document was deleted.
        current INTEGER,
        highest INTEGER NOT NULL,
        -- The graph revision at which the document last changed.
        changed INTEGER NOT NULL,
        source_ref TEXT
    );
    CREATE TABLE IF NOT EXISTS revisions (
        slug TEXT NOT NULL,
        revision INTEGER NOT NULL,
        manifest TEXT NOT NULL,
        PRIMARY KEY (slug, revision)
    );
    CREATE TABLE IF NOT EXISTS texts (
        text_id INTEGER PRIMARY KEY,
        slug TEXT NOT NULL,
        section TEXT NOT NULL,
        seq INTEGER NOT NULL,
        -- The first revision with this text. It holds until the next.
        since INTEGER NOT NULL,
        body TEXT NOT NULL,
        UNIQUE (slug, section, seq, since)
    );
    -- The chunks of the current revisions.
    CREATE TABLE IF NOT EXISTS chunks (
        chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
        slug TEXT NOT NULL,
        section TEXT NOT NULL,
        seq INTEGER NOT NULL,
        title TEXT NOT NULL,
        label TEXT NOT NULL,
        text_id INTEGER NOT NULL,
        -- The text without its credentials, if it has any.
        safe TEXT,
        UNIQUE (slug, section, seq)
    );
    CREATE VIEW IF NOT EXISTS shown AS
        SELECT chunk_id, title, label, COALESCE(safe, body) AS body
        FROM chunks JOIN texts USING (text_id);
    CREATE VIRTUAL TABLE IF NOT EXISTS words USING fts5(
        title,
        label,
        body,
        content = 'shown',
        content_rowid = 'chunk_id',
        tokenize = \"unicode61 tokenchars '_'\"
    );
    CREATE TABLE IF NOT EXISTS windows (
        window_id INTEGER PRIMARY KEY AUTOINCREMENT,
        chunk_id INTEGER NOT NULL REFERENCES chunks ON DELETE CASCADE,
        ordinal INTEGER NOT NULL,
        embedded INTEGER NOT NULL DEFAULT 0
    );
    CREATE INDEX IF NOT EXISTS windows_by_chunk ON windows (chunk_id);
    CREATE INDEX IF NOT EXISTS windows_pending ON windows (window_id)
        WHERE embedded = 0;";

struct PotSqlite {
    conn: Connection,
    last_used: AtomicU64,
}

impl PotSqlite {
    fn open(dir: &Path, durability: DurabilityMode) -> Result<Self, StoreError> {
        fs::create_dir_all(dir).map_err(|e| {
            StoreError::Internal(format!("create resource dir {}: {e}", dir.display()))
        })?;
        let db_path = dir.join("documents.sqlite");
        let conn = Connection::open(&db_path)
            .map_err(|e| StoreError::Internal(format!("open {}: {e}", db_path.display())))?;

        conn.busy_timeout(BUSY_TIMEOUT).map_err(map_sql_err)?;
        use_wal(&conn).map_err(map_sql_err)?;
        let pragmas = match durability {
            DurabilityMode::Strict => {
                "PRAGMA synchronous = FULL; PRAGMA foreign_keys = ON;".to_owned()
            }
            DurabilityMode::Bulk => format!(
                "PRAGMA synchronous = NORMAL; PRAGMA foreign_keys = ON; \
                 PRAGMA wal_autocheckpoint = {BULK_WAL_AUTOCHECKPOINT};"
            ),
        };
        conn.execute_batch(&pragmas).map_err(map_sql_err)?;
        // A pot that has its tables opens with reads only, so it does not wait
        // for a process that writes. This index is the last thing `SCHEMA` makes.
        let last = "SELECT 1 FROM sqlite_master WHERE name = 'windows_pending'";
        let made = conn.query_row(last, [], |_| Ok(())).optional();
        if made.map_err(map_sql_err)?.is_none() {
            conn.execute_batch(SCHEMA).map_err(map_sql_err)?;
        }

        Ok(Self {
            conn,
            last_used: AtomicU64::new(0),
        })
    }
}

/// Switches a new file to WAL. SQLite reads the file before it locks it for the
/// switch, and it never waits to upgrade a lock, so the busy timeout does not
/// apply when another process switches the same file.
fn use_wal(conn: &Connection) -> rusqlite::Result<()> {
    let deadline = Instant::now() + BUSY_TIMEOUT;
    loop {
        match conn.execute_batch("PRAGMA journal_mode = WAL") {
            Err(error)
                if error.sqlite_error_code() == Some(ErrorCode::DatabaseBusy)
                    && Instant::now() < deadline =>
            {
                std::thread::sleep(Duration::from_millis(5));
            }
            done => return done,
        }
    }
}

fn map_sql_err(err: rusqlite::Error) -> StoreError {
    StoreError::Internal(format!("SQLite error: {err}"))
}

type Handle = Arc<Mutex<PotSqlite>>;

fn lock(handle: &Handle) -> MutexGuard<'_, PotSqlite> {
    // A panic rolled its transaction back, so the connection is usable.
    handle.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The documents of each pot in SQLite, with BM25 and SQ8 search.
///
/// In [`DurabilityMode::Bulk`], connections run with `synchronous = NORMAL` and
/// `wal_autocheckpoint = 10000`, so writes become durable only after
/// [`Self::sync_pot`] returns `Ok(())`.
pub struct SqliteResourceStore {
    root: PathBuf,
    options: LocalStoreOptions,
    open: Mutex<BTreeMap<String, Arc<Mutex<PotSqlite>>>>,
    clock: AtomicU64,
    vectors: VectorFiles,
}

impl SqliteResourceStore {
    /// Opens the resource store for a root, with a separate SQLite database per pot.
    pub fn open(root: impl Into<PathBuf>, options: LocalStoreOptions) -> Result<Self, StoreError> {
        let root = root.into();
        fs::create_dir_all(&root)
            .map_err(|e| StoreError::Internal(format!("create resource root: {e}")))?;
        let vectors = VectorFiles::new(root.join("_resource_vectors"), options);
        Ok(Self {
            root,
            options,
            open: Mutex::new(BTreeMap::new()),
            clock: AtomicU64::new(1),
            vectors,
        })
    }

    fn get_or_open(&self, pot_id: &PotId) -> Result<Arc<Mutex<PotSqlite>>, StoreError> {
        let tick = self.clock.fetch_add(1, Ordering::Relaxed);
        let mut guard = self
            .open
            .lock()
            .map_err(|_| StoreError::Internal("poisoned sqlite pool lock".into()))?;
        if let Some(existing) = guard.get(pot_id.as_str()) {
            if let Ok(db) = existing.lock() {
                db.last_used.store(tick, Ordering::Relaxed);
            }
            return Ok(Arc::clone(existing));
        }

        let max_open = self.options.max_open_pots.max(1);
        while guard.len() >= max_open {
            let victim = guard
                .iter()
                .filter(|(_, db)| Arc::strong_count(db) == 1)
                .min_by_key(|(_, db)| {
                    db.lock()
                        .map(|g| g.last_used.load(Ordering::Relaxed))
                        .unwrap_or(0)
                })
                .map(|(k, _)| k.clone());
            match victim {
                Some(key) => {
                    guard.remove(&key);
                }
                None => break,
            }
        }

        let dir = self.root.join(pot_dir_name(pot_id.as_str()));
        let db = PotSqlite::open(&dir, self.options.durability)?;
        db.last_used.store(tick, Ordering::Relaxed);
        let handle = Arc::new(Mutex::new(db));
        guard.insert(pot_id.0.clone(), Arc::clone(&handle));
        Ok(handle)
    }

    /// Changes a pot in one transaction, and then drops the vectors of the
    /// windows that `change` says are gone. A vector that is left behind is
    /// harmless, because no window gets its ID again.
    pub(crate) fn write<T>(
        &self,
        pot_id: &PotId,
        change: impl FnOnce(&Transaction<'_>, &mut Vec<u32>) -> Result<T, StoreError>,
    ) -> Result<T, StoreError> {
        let (answer, gone) = self.commit(pot_id, change)?;
        if !gone.is_empty() {
            // The write has landed, whatever happens to the vectors.
            let _ = self.vectors.change(pot_id, |files| {
                gone.iter().try_for_each(|&window| files.remove(window))
            });
        }
        Ok(answer)
    }

    /// Changes a pot, and returns the windows that are gone.
    fn commit<T>(
        &self,
        pot_id: &PotId,
        change: impl FnOnce(&Transaction<'_>, &mut Vec<u32>) -> Result<T, StoreError>,
    ) -> Result<(T, Vec<u32>), StoreError> {
        let handle = self.get_or_open(pot_id)?;
        let mut pot = lock(&handle);
        let mut gone = Vec::new();
        // Every change reads first, and SQLite refuses to turn a read into a
        // write once another process has written. So it locks from the start.
        let txn = pot
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(map_sql_err)?;
        let answer = change(&txn, &mut gone)?;
        txn.commit().map_err(map_sql_err)?;
        Ok((answer, gone))
    }

    pub(crate) fn read<T>(
        &self,
        pot_id: &PotId,
        read: impl FnOnce(&Connection) -> Result<T, StoreError>,
    ) -> Result<T, StoreError> {
        let handle = self.get_or_open(pot_id)?;
        let pot = lock(&handle);
        read(&pot.conn)
    }

    /// Makes the writes of a document store in bulk mode safe against a power
    /// failure.
    ///
    /// In [`DurabilityMode::Bulk`], imports commit with `synchronous = NORMAL`
    /// and `wal_autocheckpoint = 10000`; they are visible to other connections
    /// immediately but are **not** durable until this call returns `Ok(())`.
    /// Vectors are synced first so `windows.embedded = 1` marks never point
    /// past unsynced vectors (`IDX-4`), then `PRAGMA wal_checkpoint(TRUNCATE)`
    /// checkpoints and truncates the SQLite WAL. Returns an error if another
    /// reader or writer blocks the checkpoint.
    pub fn sync_pot(&self, pot_id: &PotId) -> Result<(), StoreError> {
        self.vectors.sync(pot_id)?;
        let handle = self.get_or_open(pot_id)?;
        let pot = lock(&handle);
        let (busy, log, checkpointed): (i64, i64, i64) = pot
            .conn
            .query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |row| {
                Ok((row.get(0)?, row.get(1)?, row.get(2)?))
            })
            .map_err(map_sql_err)?;
        if busy != 0 || (log >= 0 && checkpointed < log) {
            return Err(StoreError::Internal(format!(
                "SQLite WAL checkpoint for {} did not finish (busy={busy}, log={log}, checkpointed={checkpointed})",
                pot_id.as_str()
            )));
        }
        Ok(())
    }
}

pub(crate) fn rows<T>(
    conn: &Connection,
    sql: &str,
    params: impl rusqlite::Params,
    row: impl FnMut(&rusqlite::Row<'_>) -> rusqlite::Result<T>,
) -> Result<Vec<T>, StoreError> {
    let mut statement = conn.prepare_cached(sql).map_err(map_sql_err)?;
    let found = statement.query_map(params, row).map_err(map_sql_err)?;
    found.collect::<Result<_, _>>().map_err(map_sql_err)
}

pub(crate) fn run(
    conn: &Connection,
    sql: &str,
    params: impl rusqlite::Params,
) -> Result<usize, StoreError> {
    let mut statement = conn.prepare_cached(sql).map_err(map_sql_err)?;
    statement.execute(params).map_err(map_sql_err)
}

fn count(conn: &Connection, sql: &str, params: impl rusqlite::Params) -> Result<usize, StoreError> {
    let found: i64 = conn
        .query_row(sql, params, |row| row.get(0))
        .map_err(map_sql_err)?;
    Ok(usize::try_from(found).unwrap_or(0))
}

/// What a pot knows of one slug, also after its document was deleted.
struct Entry {
    current: Option<u32>,
    highest: u32,
    changed: u64,
}

fn entry(conn: &Connection, slug: &str) -> Result<Option<Entry>, StoreError> {
    let sql = "SELECT current, highest, changed FROM documents WHERE slug = ?1";
    let found = rows(conn, sql, [slug], |row| {
        Ok(Entry {
            current: row.get(0)?,
            highest: row.get(1)?,
            changed: row.get::<_, i64>(2)? as u64,
        })
    });
    Ok(found?.pop())
}

pub(crate) fn purged(conn: &Connection) -> Result<u64, StoreError> {
    count(conn, "SELECT purged FROM pot", []).map(|revision| revision as u64)
}

fn manifest(
    conn: &Connection,
    slug: &str,
    revision: Option<u32>,
) -> Result<Option<Manifest>, StoreError> {
    let sql = "SELECT manifest FROM revisions JOIN documents USING (slug)
               WHERE slug = ?1 AND revision = COALESCE(?2, current)";
    let stored: Option<String> = conn
        .query_row(sql, params![slug, revision], |row| row.get(0))
        .optional()
        .map_err(map_sql_err)?;
    stored
        .map(|text| {
            serde_json::from_str(&text)
                .map_err(|error| StoreError::Internal(format!("manifest of {slug}: {error}")))
        })
        .transpose()
}

fn text(
    conn: &Connection,
    slug: &str,
    section: &str,
    seq: u32,
    revision: Option<u32>,
) -> Result<Option<(i64, String)>, StoreError> {
    let sql = "SELECT text_id, body FROM texts
               WHERE slug = ?1 AND section = ?2 AND seq = ?3 AND since <= ?4
               ORDER BY since DESC LIMIT 1";
    let revision = revision.unwrap_or(u32::MAX);
    let params = params![slug, section, seq, revision];
    let found = rows(conn, sql, params, |row| Ok((row.get(0)?, row.get(1)?)));
    Ok(found?.pop())
}

fn load(conn: &Connection, manifest: Manifest) -> Result<document::Revision, StoreError> {
    let mut texts = BTreeMap::new();
    for section in &manifest.sections {
        for chunk in &section.chunks {
            let revision = Some(manifest.revision);
            let found = text(conn, &manifest.doc, &section.slug, chunk.seq, revision)?;
            let (_, body) = found.ok_or_else(|| {
                let id = manifest.id(section, chunk);
                StoreError::Internal(format!("the text of {id} is missing"))
            })?;
            texts.insert((section.slug.clone(), chunk.seq), body);
        }
    }
    Ok(document::Revision { manifest, texts })
}

fn history(conn: &Connection, slug: &str) -> Result<Vec<document::Revision>, StoreError> {
    let sql = "SELECT revision FROM revisions WHERE slug = ?1 ORDER BY revision";
    let numbers: Vec<u32> = rows(conn, sql, [slug], |row| row.get(0))?;
    let mut revisions = Vec::with_capacity(numbers.len());
    for number in numbers {
        if let Some(manifest) = manifest(conn, slug, Some(number))? {
            revisions.push(load(conn, manifest)?);
        }
    }
    Ok(revisions)
}

/// Stores the next revision, and only the texts that are new in it.
fn store(conn: &Connection, revision: &document::Revision, at: Revision) -> Result<(), StoreError> {
    let document::Revision { manifest, texts } = revision;
    let (slug, number) = (&manifest.doc, manifest.revision);
    for ((section, seq), body) in texts {
        let before = text(conn, slug, section, *seq, None)?;
        if before.is_none_or(|(_, before)| &before != body) {
            let sql = "INSERT INTO texts (slug, section, seq, since, body)
                       VALUES (?1, ?2, ?3, ?4, ?5)";
            run(conn, sql, params![slug, section, seq, number, body])?;
        }
    }
    write_manifest(conn, manifest)?;
    let sql = "INSERT INTO documents (slug, current, highest, changed, source_ref)
               VALUES (?1, ?2, ?2, ?3, ?4)
               ON CONFLICT (slug) DO UPDATE SET current = ?2,
                   highest = MAX(highest, ?2), changed = ?3, source_ref = ?4";
    let changed = at.0 as i64;
    run(
        conn,
        sql,
        params![slug, number, changed, manifest.source_ref],
    )?;
    Ok(())
}

fn write_manifest(conn: &Connection, manifest: &Manifest) -> Result<(), StoreError> {
    let text =
        serde_json::to_string(manifest).map_err(|error| StoreError::Internal(error.to_string()))?;
    let sql = "INSERT OR REPLACE INTO revisions (slug, revision, manifest) VALUES (?1, ?2, ?3)";
    run(conn, sql, params![manifest.doc, manifest.revision, text])?;
    Ok(())
}

/// Takes one chunk out of the index.
fn forget(conn: &Connection, chunk_id: i64, gone: &mut Vec<u32>) -> Result<(), StoreError> {
    let sql = "INSERT INTO words (words, rowid, title, label, body)
               SELECT 'delete', chunk_id, title, label, body FROM shown WHERE chunk_id = ?1";
    run(conn, sql, [chunk_id])?;
    let sql = "SELECT window_id FROM windows WHERE chunk_id = ?1";
    gone.extend(rows(conn, sql, [chunk_id], |row| row.get::<_, u32>(0))?);
    // The windows go with it.
    run(conn, "DELETE FROM chunks WHERE chunk_id = ?1", [chunk_id])?;
    Ok(())
}

/// Brings the index of a document up to date (`DOC-9`). It leaves the chunks
/// alone that did not change, unless `anew` is set.
fn index(
    conn: &Connection,
    revision: &document::Revision,
    anew: bool,
    gone: &mut Vec<u32>,
) -> Result<Indexed, StoreError> {
    let document::Revision { manifest, texts } = revision;
    let slug = &manifest.doc;
    let mut indexed = Indexed::default();
    let sql = "SELECT chunk_id, section, seq, title, label, text_id FROM chunks WHERE slug = ?1";
    let stored = rows(conn, sql, [slug], |row| {
        let key: (String, u32) = (row.get(1)?, row.get(2)?);
        let shown: (String, String, i64) = (row.get(3)?, row.get(4)?, row.get(5)?);
        Ok((key, (row.get::<_, i64>(0)?, shown)))
    })?;
    let mut stored: HashMap<_, _> = stored.into_iter().collect();
    for section in &manifest.sections {
        for chunk in &section.chunks {
            indexed.chunks += 1;
            let key = (section.slug.clone(), chunk.seq);
            let current = Some(manifest.revision);
            let Some((text_id, _)) = text(conn, slug, &section.slug, chunk.seq, current)? else {
                continue;
            };
            let wanted = (section.title.clone(), chunk.label.clone(), text_id);
            if let Some((chunk_id, shown)) = stored.remove(&key) {
                if !anew && shown == wanted {
                    continue;
                }
                forget(conn, chunk_id, gone)?;
                indexed.removed_chunks += 1;
            }
            let body = &texts[&key];
            let safe = redact_text(body);
            let sql = "INSERT INTO chunks (slug, section, seq, title, label, text_id, safe)
                       VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)";
            let (title, label, text_id) = &wanted;
            let params = params![slug, section.slug, chunk.seq, title, label, text_id, safe];
            run(conn, sql, params)?;
            let chunk_id = conn.last_insert_rowid();
            let body = safe.as_deref().unwrap_or(body);
            let sql = "INSERT INTO words (rowid, title, label, body) VALUES (?1, ?2, ?3, ?4)";
            run(conn, sql, params![chunk_id, title, label, body])?;
            for ordinal in 0..embedding_windows(title, label, body).len() {
                let sql = "INSERT INTO windows (chunk_id, ordinal) VALUES (?1, ?2)";
                run(conn, sql, params![chunk_id, ordinal as i64])?;
            }
        }
    }
    for (chunk_id, _) in stored.into_values() {
        forget(conn, chunk_id, gone)?;
        indexed.removed_chunks += 1;
    }
    let sql = "SELECT COUNT(*) FROM windows JOIN chunks USING (chunk_id) WHERE slug = ?1";
    indexed.windows = count(conn, sql, [slug])?;
    indexed.pending = count(conn, &format!("{sql} AND embedded = 0"), [slug])?;
    Ok(indexed)
}

/// Deletes a document, but not its highest revision.
fn delete(
    conn: &Connection,
    slug: &str,
    at: Revision,
    gone: &mut Vec<u32>,
) -> Result<(), StoreError> {
    let sql = "SELECT chunk_id FROM chunks WHERE slug = ?1";
    for chunk_id in rows(conn, sql, [slug], |row| row.get(0))? {
        forget(conn, chunk_id, gone)?;
    }
    run(conn, "DELETE FROM texts WHERE slug = ?1", [slug])?;
    run(conn, "DELETE FROM revisions WHERE slug = ?1", [slug])?;
    let sql = "UPDATE documents SET current = NULL, source_ref = NULL, changed = ?2
               WHERE slug = ?1";
    run(conn, sql, params![slug, at.0 as i64])?;
    Ok(())
}

fn live(conn: &Connection) -> Result<Vec<String>, StoreError> {
    let sql = "SELECT slug FROM documents WHERE current IS NOT NULL ORDER BY slug";
    rows(conn, sql, [], |row| row.get(0))
}

fn check_same(
    conn: &Connection,
    slug: &str,
    revisions: &[document::Revision],
) -> Result<(), StoreError> {
    let stored = history(conn, slug)?;
    if stored.is_empty() || stored == revisions {
        return Ok(());
    }
    let message = format!("snapshot document conflicts with target: {slug}");
    Err(DocumentError::new("validation_error", message).into())
}

impl ResourceStore for SqliteResourceStore {
    fn location(&self) -> Option<String> {
        Some(self.root.display().to_string())
    }

    fn documents(&self, pot_id: &PotId) -> Result<Vec<String>, StoreError> {
        self.read(pot_id, live)
    }

    fn manifest(
        &self,
        pot_id: &PotId,
        doc: &str,
        revision: Option<u32>,
    ) -> Result<Option<Manifest>, StoreError> {
        self.read(pot_id, |conn| manifest(conn, doc, revision))
    }

    fn texts(&self, pot_id: &PotId, ids: &[ResourceId]) -> Result<Vec<Option<String>>, StoreError> {
        self.read(pot_id, |conn| {
            ids.iter()
                .map(|id| {
                    let found = text(conn, &id.doc, &id.section, id.seq, id.revision)?;
                    Ok(found.map(|(_, body)| body))
                })
                .collect()
        })
    }

    fn import(
        &self,
        pot_id: &PotId,
        doc: &str,
        source: Source,
        at: Revision,
    ) -> Result<(Imported, Indexed), StoreError> {
        self.write(pot_id, |txn, gone| {
            let prior = manifest(txn, doc, None)?;
            let prior = prior.map(|one| load(txn, one)).transpose()?;
            let highest = entry(txn, doc)?.map_or(0, |entry| entry.highest);
            let imported = document::import(doc, source, prior.as_ref(), highest);
            if imported.is_new {
                store(txn, &imported.revision, at)?;
            }
            let indexed = index(txn, &imported.revision, false, gone)?;
            Ok((imported, indexed))
        })
    }

    fn reviewed(&self, pot_id: &PotId, doc: &str, revision: u32) -> Result<(), StoreError> {
        self.write(pot_id, |txn, _| {
            let Some(mut stored) = manifest(txn, doc, Some(revision))? else {
                return Ok(());
            };
            stored.clear_review();
            write_manifest(txn, &stored)
        })
    }

    fn remove(&self, pot_id: &PotId, doc: &str, at: Revision) -> Result<bool, StoreError> {
        self.write(pot_id, |txn, gone| {
            let is_live = entry(txn, doc)?.is_some_and(|entry| entry.current.is_some());
            if is_live {
                delete(txn, doc, at, gone)?;
            }
            Ok(is_live)
        })
    }

    fn purge(&self, pot_id: &PotId, landed: Revision) -> Result<usize, StoreError> {
        self.write(pot_id, |txn, gone| {
            let mut removed = 0;
            for slug in live(txn)? {
                let changed = entry(txn, &slug)?.map_or(0, |entry| entry.changed);
                if came_before(changed, 0, landed.0) {
                    delete(txn, &slug, landed, gone)?;
                    removed += 1;
                }
            }
            let sql = "UPDATE pot SET purged = MAX(purged, ?1)";
            run(txn, sql, [landed.0 as i64])?;
            Ok(removed)
        })
    }

    fn export(&self, pot_id: &PotId) -> Result<Documents, StoreError> {
        self.read(pot_id, |conn| {
            let slugs = live(conn)?.into_iter();
            slugs
                .map(|slug| Ok((slug.clone(), history(conn, &slug)?)))
                .collect()
        })
    }

    fn check_publish(&self, pot_id: &PotId, documents: &Documents) -> Result<(), StoreError> {
        self.read(pot_id, |conn| {
            let mut documents = documents.iter();
            documents.try_for_each(|(slug, revisions)| check_same(conn, slug, revisions))
        })
    }

    fn publish(
        &self,
        pot_id: &PotId,
        documents: &Documents,
        landed: Revision,
    ) -> Result<(), StoreError> {
        self.write(pot_id, |txn, gone| {
            let purged = purged(txn)?;
            for (slug, revisions) in documents {
                let known = entry(txn, slug)?;
                let changed = known.as_ref().map_or(0, |entry| entry.changed);
                if !came_before(changed, purged, landed.0) {
                    continue;
                }
                check_same(txn, slug, revisions)?;
                if known.is_some_and(|entry| entry.current.is_some()) {
                    // It is there already, but a late reset must spare it.
                    let sql = "UPDATE documents SET changed = ?2 WHERE slug = ?1";
                    run(txn, sql, params![slug, landed.0 as i64])?;
                    continue;
                }
                for revision in revisions {
                    store(txn, revision, landed)?;
                }
                if let Some(current) = revisions.last() {
                    index(txn, current, false, gone)?;
                }
            }
            Ok(())
        })
    }
}

/// A chunk that one or both of the searches found.
#[derive(Default)]
struct Candidate {
    lexical_rank: Option<usize>,
    semantic_rank: Option<usize>,
    similarity: Option<f64>,
    snippet: Option<String>,
}

impl Candidate {
    fn score(&self) -> f64 {
        let ranks = [self.lexical_rank, self.semantic_rank]
            .into_iter()
            .flatten();
        ranks.map(|rank| 1.0 / (RRF_K + rank as f64)).sum()
    }
}

impl SqliteResourceStore {
    /// The next pending windows and their texts.
    fn pending(&self, pot_id: &PotId, limit: usize) -> Result<Vec<(u32, String)>, StoreError> {
        self.read(pot_id, |conn| {
            let sql = "SELECT window_id, ordinal, title, label, body
                       FROM windows JOIN shown USING (chunk_id)
                       WHERE embedded = 0 ORDER BY window_id LIMIT ?1";
            rows(conn, sql, [limit as i64], |row| {
                let texts: [String; 3] = [row.get(2)?, row.get(3)?, row.get(4)?];
                let [title, label, body] = &texts;
                let ordinal: i64 = row.get(1)?;
                let windows = embedding_windows(title, label, body);
                let window = windows.into_iter().nth(ordinal as usize);
                Ok((row.get(0)?, window.unwrap_or_default()))
            })
        })
    }

    /// The windows that are nearest to the query, best first. It must not run
    /// inside [`Self::read`], because it can wait for a drain (`IDX-6`).
    fn nearest(
        &self,
        pot_id: &PotId,
        embedder: &dyn Embedder,
        query: &str,
        docs: Option<&str>,
        limit: usize,
    ) -> Result<Vec<(u32, f32)>, StoreError> {
        let windows = self.read(pot_id, |conn| match docs {
            Some(docs) => rows(conn, SCOPED_WINDOWS_SQL, [docs], |row| row.get::<_, u32>(0)),
            None => {
                let sql = "SELECT window_id FROM windows WHERE embedded = 1";
                rows(conn, sql, [], |row| row.get::<_, u32>(0))
            }
        })?;
        // Only a pot with vectors needs the query as one.
        if windows.is_empty() {
            return Ok(Vec::new());
        }
        let windows: RoaringBitmap = windows.into_iter().collect();
        let query = embedder.embed(query)?;
        let embedder_id = embedder.embedder_id();
        self.vectors
            .search(pot_id, embedder_id, &query, &windows, limit)
    }
}

/// The chunks of `windows`, each with its best similarity, in the same order.
fn chunks_of(conn: &Connection, windows: &[(u32, f32)]) -> Result<Vec<(i64, f64)>, StoreError> {
    let mut found: Vec<(i64, f64)> = Vec::new();
    for (window, similarity) in windows {
        let sql = "SELECT chunk_id FROM windows WHERE window_id = ?1";
        let chunk = rows(conn, sql, [window], |row| row.get(0))?.pop();
        if let Some(chunk) = chunk.filter(|chunk| found.iter().all(|(one, _)| one != chunk)) {
            found.push((chunk, f64::from(*similarity)));
        }
    }
    Ok(found)
}

impl ResourceIndex for SqliteResourceStore {
    fn resource_index_status(&self, pot_id: &PotId) -> Result<ResourceIndexStatus, StoreError> {
        let mut status = self.read(pot_id, |conn| {
            let sql = "SELECT COUNT(*) FROM documents WHERE current IS NOT NULL";
            Ok(ResourceIndexStatus {
                documents: count(conn, sql, [])?,
                chunks: count(conn, "SELECT COUNT(*) FROM chunks", [])?,
                windows: count(conn, "SELECT COUNT(*) FROM windows", [])?,
                pending: count(conn, "SELECT COUNT(*) FROM windows WHERE embedded = 0", [])?,
                embedder: None,
            })
        })?;
        status.embedder = self.vectors.embedder(pot_id)?;
        Ok(status)
    }

    /// It embeds without the lock of the pot, so searches go on meanwhile.
    fn embed_pending(
        &self,
        pot_id: &PotId,
        embedder: &dyn Embedder,
        budget: usize,
    ) -> Result<(usize, usize), StoreError> {
        let mut embedded = 0;
        while embedded < budget {
            let batch = self.pending(pot_id, EMBED_BATCH.min(budget - embedded))?;
            if batch.is_empty() {
                break;
            }
            let texts: Vec<_> = batch.iter().map(|(_, text)| text.as_str()).collect();
            let vectors = embedder.embed_batch(&texts)?;
            self.vectors.change(pot_id, |files| {
                files.bind(embedder)?;
                for ((window, _), vector) in batch.iter().zip(&vectors) {
                    files.put(*window, vector)?;
                }
                files.sync()
            })?;
            self.write(pot_id, |txn, gone| {
                for (window, _) in &batch {
                    let sql = "UPDATE windows SET embedded = 1 WHERE window_id = ?1";
                    if run(txn, sql, [window])? == 0 {
                        gone.push(*window);
                    }
                }
                Ok(())
            })?;
            embedded += batch.len();
        }
        let sql = "SELECT COUNT(*) FROM windows WHERE embedded = 0";
        let left = self.read(pot_id, |conn| count(conn, sql, []))?;
        Ok((embedded, left))
    }

    fn rebuild_resource_index(
        &self,
        pot_id: &PotId,
        doc: Option<&str>,
    ) -> Result<Vec<(String, Indexed)>, StoreError> {
        let rebuild = |txn: &Transaction<'_>, gone: &mut Vec<u32>| {
            let slugs = match doc {
                Some(doc) => vec![doc.to_owned()],
                None => live(txn)?,
            };
            let mut rebuilt = Vec::new();
            for slug in slugs {
                if let Some(current) = manifest(txn, &slug, None)? {
                    let current = load(txn, current)?;
                    rebuilt.push((slug, index(txn, &current, true, gone)?));
                }
            }
            Ok(rebuilt)
        };
        if doc.is_some() {
            return self.write(pot_id, rebuild);
        }
        // Every window is pending after it, so another embedder may take over.
        // Nobody can add a vector in between, because the files are locked.
        self.vectors.change(pot_id, |files| {
            let (rebuilt, _) = self.commit(pot_id, rebuild)?;
            files.clear()?;
            Ok(rebuilt)
        })
    }

    fn search_resources(
        &self,
        pot_id: &PotId,
        query: &str,
        docs: Option<&[String]>,
        embedder: Option<&dyn Embedder>,
        limit: usize,
    ) -> Result<Vec<ResourceHit>, StoreError> {
        if limit == 0 || query.trim().is_empty() {
            return Ok(Vec::new());
        }
        let docs = docs.map(|docs| serde_json::json!(docs).to_string());
        let docs = docs.as_deref();
        let pool = limit.saturating_mul(4).max(20);
        let near = match embedder {
            Some(embedder) => self.nearest(pot_id, embedder, query, docs, pool)?,
            None => Vec::new(),
        };
        self.read(pot_id, |conn| {
            let mut found: HashMap<i64, Candidate> = HashMap::new();
            if let Some(words) = build_fts5_match_expression(query) {
                let hits: Vec<(i64, String)> = match docs {
                    Some(docs) => {
                        let sql = "SELECT words.rowid, snippet(words, 2, '', '', '...', 24)
                                   FROM words JOIN chunks ON chunk_id = words.rowid
                                   WHERE words MATCH ?1 AND slug IN (SELECT value FROM json_each(?2))
                                   ORDER BY bm25(words, 2.0, 1.5, 1.0), words.rowid LIMIT ?3";
                        rows(conn, sql, params![words, docs, pool as i64], |row| {
                            Ok((row.get(0)?, row.get(1)?))
                        })?
                    }
                    None => {
                        let sql = "SELECT words.rowid, snippet(words, 2, '', '', '...', 24)
                                   FROM words
                                   WHERE words MATCH ?1
                                   ORDER BY bm25(words, 2.0, 1.5, 1.0), words.rowid LIMIT ?2";
                        rows(conn, sql, params![words, pool as i64], |row| {
                            Ok((row.get(0)?, row.get(1)?))
                        })?
                    }
                };
                for (place, (chunk, snippet)) in hits.into_iter().enumerate() {
                    let candidate = found.entry(chunk).or_default();
                    candidate.lexical_rank = Some(place + 1);
                    candidate.snippet = Some(snippet);
                }
            }
            for (place, (chunk, similarity)) in chunks_of(conn, &near)?.into_iter().enumerate() {
                let candidate = found.entry(chunk).or_default();
                candidate.semantic_rank = Some(place + 1);
                candidate.similarity = Some(similarity);
            }
            let mut found: Vec<_> = found.into_iter().collect();
            found.sort_by(|(a, x), (b, y)| y.score().total_cmp(&x.score()).then(a.cmp(b)));
            found.truncate(limit);
            let hits = found.into_iter().map(|(chunk, one)| hit(conn, chunk, one));
            hits.collect()
        })
    }
}

fn hit(conn: &Connection, chunk: i64, found: Candidate) -> Result<ResourceHit, StoreError> {
    let sql = "SELECT slug, section, seq, current, chunks.title, chunks.label, source_ref,
                      length(body), substr(body, 1, ?2)
               FROM chunks JOIN documents USING (slug) JOIN shown USING (chunk_id)
               WHERE chunk_id = ?1";
    let params = params![chunk, SNIPPET_CHARS as i64];
    let hit = conn.query_row(sql, params, |row| {
        let chars: i64 = row.get(7)?;
        let start: String = row.get(8)?;
        let cut = if chars as usize > SNIPPET_CHARS {
            "..."
        } else {
            ""
        };
        Ok(ResourceHit {
            id: ResourceId {
                doc: row.get(0)?,
                section: row.get(1)?,
                seq: row.get(2)?,
                revision: row.get(3)?,
            },
            section_title: row.get(4)?,
            label: row.get(5)?,
            source_ref: row.get(6)?,
            snippet: start + cut,
            chars: chars as usize,
            score: found.score(),
            lexical_rank: found.lexical_rank,
            semantic_rank: found.semantic_rank,
            similarity: found.similarity,
        })
    });
    let mut hit = hit.map_err(map_sql_err)?;
    if let Some(snippet) = found.snippet {
        hit.snippet = snippet;
    }
    Ok(hit)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scoped_windows_query_probes_chunks_by_slug() {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(SCHEMA).unwrap();
        let plan: Vec<String> = rows(
            &conn,
            &format!("EXPLAIN QUERY PLAN {SCOPED_WINDOWS_SQL}"),
            [r#"["doc-a"]"#],
            |row| row.get(3),
        )
        .unwrap();
        let joined = plan.join("\n");
        assert!(
            joined.contains("sqlite_autoindex_chunks_1") && joined.contains("windows_by_chunk"),
            "unexpected query plan:\n{joined}"
        );
        assert!(
            !joined.contains("SCAN windows"),
            "query must not scan all windows:\n{joined}"
        );
    }

    fn sample_source(text: &str) -> Source {
        let meta = serde_json::json!({
            "source_ref": "docs/a.md",
            "sections": [{
                "slug": "body",
                "title": "Body",
                "summary": "s",
                "chunks": [{ "seq": 0, "label": "all" }]
            }]
        });
        let files = [
            ("meta.json".to_owned(), meta.to_string()),
            ("body/0000.txt".to_owned(), text.to_owned()),
        ];
        Source::read(&files.into(), false).unwrap()
    }

    #[test]
    fn bulk_mode_sets_wal_autocheckpoint_and_sync_pot_truncates_wal() {
        let dir = tempfile::tempdir().unwrap();
        let pot = PotId::from("bulk-test");

        let strict_dir = dir.path().join("strict");
        let strict = SqliteResourceStore::open(&strict_dir, LocalStoreOptions::default()).unwrap();
        strict.documents(&pot).unwrap();
        let (sync, wal_auto): (i64, i64) = strict
            .read(&pot, |conn| {
                let s: i64 = conn
                    .query_row("PRAGMA synchronous", [], |r| r.get(0))
                    .map_err(map_sql_err)?;
                let w: i64 = conn
                    .query_row("PRAGMA wal_autocheckpoint", [], |r| r.get(0))
                    .map_err(map_sql_err)?;
                Ok((s, w))
            })
            .unwrap();
        assert_eq!(sync, 2); // FULL
        assert_eq!(wal_auto, 1_000);

        let bulk_dir = dir.path().join("bulk");
        let bulk_opts = LocalStoreOptions {
            durability: DurabilityMode::Bulk,
            ..Default::default()
        };
        let bulk = SqliteResourceStore::open(&bulk_dir, bulk_opts).unwrap();
        bulk.import(&pot, "doc-a", sample_source("hello bulk"), Revision(1))
            .unwrap();
        let (sync, wal_auto): (i64, i64) = bulk
            .read(&pot, |conn| {
                let s: i64 = conn
                    .query_row("PRAGMA synchronous", [], |r| r.get(0))
                    .map_err(map_sql_err)?;
                let w: i64 = conn
                    .query_row("PRAGMA wal_autocheckpoint", [], |r| r.get(0))
                    .map_err(map_sql_err)?;
                Ok((s, w))
            })
            .unwrap();
        assert_eq!(sync, 1); // NORMAL
        assert_eq!(wal_auto, BULK_WAL_AUTOCHECKPOINT);

        let db_path = bulk_dir.join(pot_dir_name(pot.as_str())).join("documents.sqlite");
        let wal_path = db_path.with_file_name("documents.sqlite-wal");
        assert!(fs::metadata(&wal_path).map_or(0, |m| m.len()) > 0);

        // An open read transaction holding the pre-write snapshot blocks TRUNCATE.
        let reader = Connection::open(&db_path).unwrap();
        reader.execute_batch("BEGIN; SELECT COUNT(*) FROM documents;").unwrap();
        bulk.import(&pot, "doc-b", sample_source("second bulk"), Revision(2))
            .unwrap();
        let err = bulk.sync_pot(&pot).unwrap_err();
        assert!(err.to_string().contains("did not finish"), "got: {err}");

        // Dropping the snapshot lets sync_pot finish and truncate the WAL.
        reader.execute_batch("COMMIT;").unwrap();
        drop(reader);
        bulk.sync_pot(&pot).unwrap();
        assert_eq!(fs::metadata(&wal_path).map_or(0, |m| m.len()), 0);
    }
}
