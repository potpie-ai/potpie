//! The texts of documents in one SQLite file per pot, with their hybrid index.
//!
//! The rules are `DOC-1` to `DOC-10` in `spec/rust-port/core-invariants.md`.
//! Each text is stored once, from the revision on that it is new in. FTS5 reads
//! it through a view, and the vectors of its windows are in a separate
//! `VectorFiles`, so that window and claim IDs never meet.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use potpie_core::document::{
    self, came_before, DocumentError, Imported, Manifest, ResourceId, Source,
};
use potpie_core::fts::{build_fts5_match_expression, tokenize_fts_query, FTS_PREFIX_MIN_LEN};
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

use crate::upgrade::Difference;
use crate::vector::VectorFiles;

const RRF_K: f64 = 60.0;
/// How many windows one call to the embedder takes.
const EMBED_BATCH: usize = 64;
const SNIPPET_CHARS: usize = 240;
/// Maximum tokens returned by Rust lexical snippets, matching SQLite's
/// `snippet(words, 2, '', '', '...', 24)`.
const SNIPPET_TOKENS: usize = 24;
/// Codec tags stored in `texts.codec`.
const CODEC_RAW: i64 = 0;
const CODEC_ZSTD: i64 = 1;
const CODEC_REV_DELTA_RAW: i64 = 2;
const CODEC_REV_DELTA_ZSTD: i64 = 3;
/// zstd compression level for bodies, manifests, and large reverse deltas.
const ZSTD_LEVEL: i32 = 3;
/// Skip zstd below this byte length, where framing usually outweighs savings.
const ZSTD_MIN_BYTES: usize = 64;
/// How long a statement waits for another process.
const BUSY_TIMEOUT: Duration = Duration::from_secs(5);
/// Page size for newly created and upgraded `documents.sqlite` files.
/// Compressed bodies leave less unused space in the B-tree of `texts` on 16 KiB
/// pages than on 4 KiB ones.
const DB_PAGE_SIZE: i64 = 16_384;
/// WAL pages buffered before an automatic checkpoint in `DurabilityMode::Bulk`
/// on 4 KiB databases (~40 MiB). Scaled down proportionally on 16 KiB pages
/// (`2_500` pages = ~40 MiB) so WAL growth and checkpoint time stay bounded.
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
        manifest BLOB NOT NULL,
        raw_len INTEGER NOT NULL,
        PRIMARY KEY (slug, revision)
    );
    CREATE TABLE IF NOT EXISTS texts (
        text_id INTEGER PRIMARY KEY,
        slug TEXT NOT NULL,
        section TEXT NOT NULL,
        seq INTEGER NOT NULL,
        -- The first revision with this text. It holds until the next.
        since INTEGER NOT NULL,
        body BLOB NOT NULL,
        raw_len INTEGER NOT NULL,
        codec INTEGER NOT NULL,
        -- For CODEC_REV_DELTA_*, the newer text_id this row diffs against.
        base_id INTEGER,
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
    -- Contentless-delete FTS5 (SQLite 3.43+): keeps default detail='full' so
    -- bm25() stays exact (detail='column'/'none' returns -0.0 in SQLite 3.49)
    -- while allowing compressed texts.body without a view join.
    CREATE VIRTUAL TABLE IF NOT EXISTS words USING fts5(
        title,
        label,
        body,
        content = '',
        contentless_delete = 1,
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

// ---------------------------------------------------------------------------
// Compression, reverse line-delta, and snippet helpers
// ---------------------------------------------------------------------------

fn encode_blob(data: &[u8]) -> (Vec<u8>, i64) {
    if data.len() >= ZSTD_MIN_BYTES {
        if let Ok(compressed) = zstd::bulk::compress(data, ZSTD_LEVEL) {
            if compressed.len() < data.len() {
                return (compressed, CODEC_ZSTD);
            }
        }
    }
    (data.to_vec(), CODEC_RAW)
}

pub(crate) fn decode_manifest(blob: &[u8], raw_len: usize) -> Result<Vec<u8>, StoreError> {
    if blob.len() == raw_len {
        return Ok(blob.to_vec());
    }
    zstd::bulk::decompress(blob, raw_len)
        .map_err(|e| StoreError::Internal(format!("manifest zstd decompress: {e}")))
}

fn split_lines_keep_delim(bytes: &[u8]) -> Vec<&[u8]> {
    let mut lines = Vec::new();
    let mut start = 0;
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'\n' {
            lines.push(&bytes[start..=i]);
            start = i + 1;
        }
    }
    if start < bytes.len() {
        lines.push(&bytes[start..]);
    }
    lines
}

/// Encodes `target` as a byte-exact line patch against `base`:
/// - op `0`: copy `len: u32 LE` lines from `base` starting at `start: u32 LE`
/// - op `1`: append `len: u32 LE` literal bytes
fn encode_line_delta(base: &[u8], target: &[u8]) -> Vec<u8> {
    let base_lines = split_lines_keep_delim(base);
    let tgt_lines = split_lines_keep_delim(target);
    let mut index: HashMap<&[u8], usize> = HashMap::with_capacity(base_lines.len());
    for (i, &line) in base_lines.iter().enumerate() {
        index.entry(line).or_insert(i);
    }
    let mut out = Vec::with_capacity(128);
    let mut lit = Vec::new();
    let flush_lit = |out: &mut Vec<u8>, lit: &mut Vec<u8>| {
        if !lit.is_empty() {
            out.push(1);
            out.extend_from_slice(&(lit.len() as u32).to_le_bytes());
            out.extend_from_slice(lit);
            lit.clear();
        }
    };
    let mut ti = 0usize;
    let mut bi_hint = 0usize;
    while ti < tgt_lines.len() {
        let matched = if bi_hint < base_lines.len() && base_lines[bi_hint] == tgt_lines[ti] {
            Some(bi_hint)
        } else {
            index.get(tgt_lines[ti]).copied()
        };
        if let Some(start) = matched {
            let mut len = 1usize;
            while ti + len < tgt_lines.len()
                && start + len < base_lines.len()
                && base_lines[start + len] == tgt_lines[ti + len]
            {
                len += 1;
            }
            let copied: usize = tgt_lines[ti..ti + len].iter().map(|l| l.len()).sum();
            if copied > 10 {
                flush_lit(&mut out, &mut lit);
                out.push(0);
                out.extend_from_slice(&(start as u32).to_le_bytes());
                out.extend_from_slice(&(len as u32).to_le_bytes());
                ti += len;
                bi_hint = start + len;
                continue;
            }
        }
        lit.extend_from_slice(tgt_lines[ti]);
        ti += 1;
    }
    flush_lit(&mut out, &mut lit);
    out
}

fn decode_line_delta(base: &[u8], delta: &[u8]) -> Result<Vec<u8>, StoreError> {
    let base_lines = split_lines_keep_delim(base);
    let mut out = Vec::with_capacity(base.len());
    let mut p = 0usize;
    while p < delta.len() {
        match delta[p] {
            0 if p + 9 <= delta.len() => {
                let start = u32::from_le_bytes(delta[p + 1..p + 5].try_into().unwrap()) as usize;
                let len = u32::from_le_bytes(delta[p + 5..p + 9].try_into().unwrap()) as usize;
                let end = start
                    .checked_add(len)
                    .filter(|&e| e <= base_lines.len())
                    .ok_or_else(|| StoreError::Internal("line delta range out of bounds".into()))?;
                for &line in &base_lines[start..end] {
                    out.extend_from_slice(line);
                }
                p += 9;
            }
            1 if p + 5 <= delta.len() => {
                let blen = u32::from_le_bytes(delta[p + 1..p + 5].try_into().unwrap()) as usize;
                let end = p
                    .checked_add(5)
                    .and_then(|s| s.checked_add(blen))
                    .filter(|&e| e <= delta.len())
                    .ok_or_else(|| {
                        StoreError::Internal("line delta literal out of bounds".into())
                    })?;
                out.extend_from_slice(&delta[p + 5..end]);
                p = end;
            }
            other => return Err(StoreError::Internal(format!("bad line delta op {other}"))),
        }
    }
    Ok(out)
}

/// Encodes `old_body` against a newer `new_body` and returns the smaller
/// reverse-delta representation `(blob, codec)` when it beats `old_stored_len`.
fn encode_reverse_delta(
    new_body: &[u8],
    old_body: &[u8],
    old_stored_len: usize,
) -> Option<(Vec<u8>, i64)> {
    let patch = encode_line_delta(new_body, old_body);
    let (blob, codec) = encode_blob(&patch);
    if blob.len() < old_stored_len {
        let delta_codec = if codec == CODEC_ZSTD {
            CODEC_REV_DELTA_ZSTD
        } else {
            CODEC_REV_DELTA_RAW
        };
        Some((blob, delta_codec))
    } else {
        None
    }
}

fn decode_text_chain(conn: &Connection, text_id: i64) -> Result<String, StoreError> {
    let mut chain = Vec::new();
    let mut cur = text_id;
    let sql = "SELECT body, raw_len, codec, base_id FROM texts WHERE text_id = ?1";
    loop {
        let mut stmt = conn.prepare_cached(sql).map_err(map_sql_err)?;
        let (blob, raw_len, codec, base_id): (Vec<u8>, i64, i64, Option<i64>) = stmt
            .query_row([cur], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))
            .map_err(map_sql_err)?;
        let raw_len = usize::try_from(raw_len)
            .map_err(|_| StoreError::Internal(format!("negative raw_len for text_id {cur}")))?;
        chain.push((cur, blob, raw_len, codec));
        match base_id {
            Some(next) => cur = next,
            None => break,
        }
    }
    chain.reverse();
    let mut current = Vec::new();
    for (id, blob, raw_len, codec) in chain {
        current = decode_text(&current, id, blob, raw_len, codec)?;
    }
    String::from_utf8(current).map_err(|e| StoreError::Internal(format!("text utf8: {e}")))
}

/// Decodes one stored text. `base` is the text that a delta is against.
fn decode_text(
    base: &[u8],
    id: i64,
    blob: Vec<u8>,
    raw_len: usize,
    codec: i64,
) -> Result<Vec<u8>, StoreError> {
    let text = match codec {
        CODEC_RAW => blob,
        CODEC_ZSTD => zstd::bulk::decompress(&blob, raw_len)
            .map_err(|e| StoreError::Internal(format!("text zstd decompress {id}: {e}")))?,
        CODEC_REV_DELTA_RAW => decode_line_delta(base, &blob)?,
        CODEC_REV_DELTA_ZSTD => {
            // Stream decode avoids assuming an upper bound on patch length.
            let patch = zstd::stream::decode_all(Cursor::new(&blob)).map_err(|e| {
                StoreError::Internal(format!("text delta zstd decompress {id}: {e}"))
            })?;
            decode_line_delta(base, &patch)?
        }
        other => {
            return Err(StoreError::Internal(format!(
                "unknown text codec {other} for text_id {id}"
            )));
        }
    };
    if text.len() != raw_len {
        return Err(StoreError::Internal(format!(
            "text length mismatch for text_id {id}: got {} expected {raw_len}",
            text.len()
        )));
    }
    Ok(text)
}

fn is_fts_token_char(ch: char) -> bool {
    ch.is_alphanumeric() || ch == '_'
}

fn token_spans(text: &str) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut start: Option<usize> = None;
    for (i, ch) in text.char_indices() {
        if is_fts_token_char(ch) {
            if start.is_none() {
                start = Some(i);
            }
        } else if let Some(s) = start.take() {
            spans.push((s, i));
        }
    }
    if let Some(s) = start {
        spans.push((s, text.len()));
    }
    spans
}

fn matches_query_token(token: &str, query_tok: &str) -> bool {
    let token_lower = token.to_lowercase();
    if query_tok.len() >= FTS_PREFIX_MIN_LEN {
        token_lower.starts_with(query_tok)
    } else {
        token_lower == query_tok
    }
}

/// Builds a lexical snippet of up to `SNIPPET_TOKENS` tokens from `body`,
/// approximating SQLite's `snippet(words, 2, '', '', '...', 24)`.
fn make_snippet(body: &str, query: &str) -> String {
    let spans = token_spans(body);
    if spans.is_empty() {
        return truncate_chars(body, SNIPPET_CHARS);
    }
    let query_tokens: Vec<String> = tokenize_fts_query(query)
        .into_iter()
        .map(|t| t.to_lowercase())
        .collect();
    if spans.len() <= SNIPPET_TOKENS {
        return body[spans[0].0..spans[spans.len() - 1].1].to_owned();
    }

    // Track which query token (if any) each body token matches.
    let mut hit_bits: Vec<u32> = Vec::with_capacity(spans.len());
    for &(s, e) in &spans {
        let tok = &body[s..e];
        let mut mask = 0u32;
        for (qi, qt) in query_tokens.iter().enumerate() {
            if matches_query_token(tok, qt) {
                mask |= 1u32 << qi;
            }
        }
        hit_bits.push(mask);
    }

    // Pick the 24-token window with the most distinct matched query tokens,
    // breaking ties by total matched tokens, then favoring matches near the
    // center of the window (instead of sitting at the last token).
    let last_start = spans.len() - SNIPPET_TOKENS;
    let mut best_start = 0usize;
    let mut best_score = (0u32, 0u32, 0isize);
    let half = (SNIPPET_TOKENS / 2) as isize;
    for start in 0..=last_start {
        let mut distinct = 0u32;
        let mut total = 0u32;
        let mut edge_dist = 0isize;
        for (offset, &mask) in hit_bits[start..start + SNIPPET_TOKENS].iter().enumerate() {
            if mask != 0 {
                distinct |= mask;
                total += 1;
                edge_dist += half - (offset as isize - half).abs();
            }
        }
        let score = (distinct.count_ones(), total, edge_dist);
        if score > best_score {
            best_score = score;
            best_start = start;
        }
    }

    let end = best_start + SNIPPET_TOKENS - 1;
    let mut out = String::new();
    if best_start > 0 {
        out.push_str("...");
    }
    out.push_str(&body[spans[best_start].0..spans[end].1]);
    if end + 1 < spans.len() {
        out.push_str("...");
    }
    out
}

fn truncate_chars(body: &str, max: usize) -> String {
    let mut out: String = body.chars().take(max).collect();
    if body.chars().count() > max {
        out.push_str("...");
    }
    out
}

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
        let is_new = !db_path.exists() || fs::metadata(&db_path).is_ok_and(|m| m.len() == 0);
        let conn = Connection::open(&db_path)
            .map_err(|e| StoreError::Internal(format!("open {}: {e}", db_path.display())))?;

        conn.busy_timeout(BUSY_TIMEOUT).map_err(map_sql_err)?;
        if is_new {
            // Must run before WAL mode and before creating any tables.
            conn.execute_batch(&format!("PRAGMA page_size = {DB_PAGE_SIZE};"))
                .map_err(map_sql_err)?;
        }
        use_wal(&conn).map_err(map_sql_err)?;
        let pragmas = match durability {
            DurabilityMode::Strict => {
                "PRAGMA synchronous = FULL; PRAGMA foreign_keys = ON;".to_owned()
            }
            DurabilityMode::Bulk => {
                let page_size: i64 = conn
                    .query_row("PRAGMA page_size", [], |r| r.get(0))
                    .map_err(map_sql_err)?;
                let wal_auto = if page_size >= DB_PAGE_SIZE {
                    BULK_WAL_AUTOCHECKPOINT / 4
                } else {
                    BULK_WAL_AUTOCHECKPOINT
                };
                format!(
                    "PRAGMA synchronous = NORMAL; PRAGMA foreign_keys = ON; \
                     PRAGMA wal_autocheckpoint = {wal_auto};"
                )
            }
        };
        conn.execute_batch(&pragmas).map_err(map_sql_err)?;
        // A pot that has its tables opens with reads only, so it does not wait
        // for a process that writes.
        if !has_every_table(&conn)? {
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
/// `wal_autocheckpoint` sized for ~40 MiB (`10000` on 4 KiB pages, `2500` on
/// 16 KiB pages), so writes become durable only after [`Self::sync_pot`]
/// returns `Ok(())`.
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
        // An answer takes several statements. Between two of them, another
        // process can delete a text, and SQLite gives its ID to a new one. A
        // transaction sees one state of the file (`DOC-10`).
        let snapshot = pot.conn.unchecked_transaction().map_err(map_sql_err)?;
        read(&snapshot)
    }

    /// Makes the writes of a document store in bulk mode safe against a power
    /// failure.
    ///
    /// In [`DurabilityMode::Bulk`], imports commit with `synchronous = NORMAL`
    /// and a ~40 MiB `wal_autocheckpoint` (`10000` on 4 KiB pages, `2500` on
    /// 16 KiB pages); they are visible to other connections immediately but are
    /// **not** durable until this call returns `Ok(())`.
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
    let sql = "SELECT manifest, raw_len FROM revisions JOIN documents USING (slug)
               WHERE slug = ?1 AND revision = COALESCE(?2, current)";
    let stored: Option<(Vec<u8>, i64)> = conn
        .query_row(sql, params![slug, revision], |row| {
            Ok((row.get(0)?, row.get(1)?))
        })
        .optional()
        .map_err(map_sql_err)?;
    stored
        .map(|(blob, raw_len)| {
            let raw_len = usize::try_from(raw_len).map_err(|_| {
                StoreError::Internal(format!("negative manifest raw_len for {slug}"))
            })?;
            let bytes = decode_manifest(&blob, raw_len)?;
            serde_json::from_slice(&bytes)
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
    let sql = "SELECT text_id FROM texts
               WHERE slug = ?1 AND section = ?2 AND seq = ?3 AND since <= ?4
               ORDER BY since DESC LIMIT 1";
    let revision = revision.unwrap_or(u32::MAX);
    let params = params![slug, section, seq, revision];
    let found: Option<i64> = conn
        .query_row(sql, params, |row| row.get(0))
        .optional()
        .map_err(map_sql_err)?;
    match found {
        Some(text_id) => Ok(Some((text_id, decode_text_chain(conn, text_id)?))),
        None => Ok(None),
    }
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
///
/// The newest row of each `(slug, section, seq)` is stored full (zstd level 3)
/// so current reads stay O(1); the immediately prior row is rewritten as a
/// reverse line delta against the new row when that saves bytes.
fn store(conn: &Connection, revision: &document::Revision, at: Revision) -> Result<(), StoreError> {
    let document::Revision { manifest, texts } = revision;
    let (slug, number) = (&manifest.doc, manifest.revision);
    for ((section, seq), body) in texts {
        let before = text(conn, slug, section, *seq, None)?;
        if before.as_ref().is_none_or(|(_, old)| old != body) {
            let (blob, codec) = encode_blob(body.as_bytes());
            let sql = "INSERT INTO texts (slug, section, seq, since, body, raw_len, codec, base_id)
                       VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, NULL)";
            run(
                conn,
                sql,
                params![slug, section, seq, number, blob, body.len() as i64, codec],
            )?;
            let new_id = conn.last_insert_rowid();
            if let Some((old_id, old_body)) = before {
                let old_len: i64 = conn
                    .query_row(
                        "SELECT length(body) FROM texts WHERE text_id = ?1",
                        [old_id],
                        |r| r.get(0),
                    )
                    .map_err(map_sql_err)?;
                if let Some((pblob, delta_codec)) =
                    encode_reverse_delta(body.as_bytes(), old_body.as_bytes(), old_len as usize)
                {
                    let sql = "UPDATE texts SET body = ?1, codec = ?2, base_id = ?3
                               WHERE text_id = ?4";
                    run(conn, sql, params![pblob, delta_codec, new_id, old_id])?;
                }
            }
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
    let raw =
        serde_json::to_vec(manifest).map_err(|error| StoreError::Internal(error.to_string()))?;
    let (blob, _) = encode_blob(&raw);
    let sql = "INSERT OR REPLACE INTO revisions (slug, revision, manifest, raw_len)
               VALUES (?1, ?2, ?3, ?4)";
    run(
        conn,
        sql,
        params![manifest.doc, manifest.revision, blob, raw.len() as i64],
    )?;
    Ok(())
}

/// Takes one chunk out of the index.
fn forget(conn: &Connection, chunk_id: i64, gone: &mut Vec<u32>) -> Result<(), StoreError> {
    run(conn, "DELETE FROM words WHERE rowid = ?1", [chunk_id])?;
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
            let sql = "SELECT window_id, ordinal, title, label, text_id, safe
                       FROM windows JOIN chunks USING (chunk_id)
                       WHERE embedded = 0 ORDER BY window_id LIMIT ?1";
            let items: Vec<(u32, i64, String, String, i64, Option<String>)> =
                rows(conn, sql, [limit as i64], |row| {
                    Ok((
                        row.get(0)?,
                        row.get(1)?,
                        row.get(2)?,
                        row.get(3)?,
                        row.get(4)?,
                        row.get(5)?,
                    ))
                })?;
            items
                .into_iter()
                .map(|(window_id, ordinal, title, label, text_id, safe)| {
                    let body = match safe {
                        Some(s) => s,
                        None => decode_text_chain(conn, text_id)?,
                    };
                    let windows = embedding_windows(&title, &label, &body);
                    let window = windows.into_iter().nth(ordinal as usize);
                    Ok((window_id, window.unwrap_or_default()))
                })
                .collect()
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
                let hits: Vec<i64> = match docs {
                    Some(docs) => {
                        let sql = "SELECT words.rowid
                                   FROM words JOIN chunks ON chunk_id = words.rowid
                                   WHERE words MATCH ?1 AND slug IN (SELECT value FROM json_each(?2))
                                   ORDER BY bm25(words, 2.0, 1.5, 1.0), words.rowid LIMIT ?3";
                        rows(conn, sql, params![words, docs, pool as i64], |row| {
                            row.get(0)
                        })?
                    }
                    None => {
                        let sql = "SELECT words.rowid
                                   FROM words
                                   WHERE words MATCH ?1
                                   ORDER BY bm25(words, 2.0, 1.5, 1.0), words.rowid LIMIT ?2";
                        rows(conn, sql, params![words, pool as i64], |row| row.get(0))?
                    }
                };
                for (place, chunk) in hits.into_iter().enumerate() {
                    let candidate = found.entry(chunk).or_default();
                    candidate.lexical_rank = Some(place + 1);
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
            let hits = found
                .into_iter()
                .map(|(chunk, one)| hit(conn, chunk, one, query));
            hits.collect()
        })
    }
}

fn hit(
    conn: &Connection,
    chunk: i64,
    found: Candidate,
    query: &str,
) -> Result<ResourceHit, StoreError> {
    struct HitRow {
        doc: String,
        section: String,
        seq: u32,
        current: Option<u32>,
        section_title: String,
        label: String,
        source_ref: Option<String>,
        text_id: i64,
        safe: Option<String>,
    }
    let sql = "SELECT slug, section, seq, current, chunks.title, chunks.label, source_ref,
                      chunks.text_id, chunks.safe
               FROM chunks JOIN documents USING (slug)
               WHERE chunk_id = ?1";
    let row = conn
        .query_row(sql, [chunk], |row| {
            Ok(HitRow {
                doc: row.get(0)?,
                section: row.get(1)?,
                seq: row.get(2)?,
                current: row.get(3)?,
                section_title: row.get(4)?,
                label: row.get(5)?,
                source_ref: row.get(6)?,
                text_id: row.get(7)?,
                safe: row.get(8)?,
            })
        })
        .map_err(map_sql_err)?;
    let body = match row.safe {
        Some(s) => s,
        None => decode_text_chain(conn, row.text_id)?,
    };
    let chars = body.chars().count();
    let snippet = if found.lexical_rank.is_some() {
        make_snippet(&body, query)
    } else {
        truncate_chars(&body, SNIPPET_CHARS)
    };
    Ok(ResourceHit {
        id: ResourceId {
            doc: row.doc,
            section: row.section,
            seq: row.seq,
            revision: row.current,
        },
        section_title: row.section_title,
        label: row.label,
        source_ref: row.source_ref,
        snippet,
        chars,
        score: found.score(),
        lexical_rank: found.lexical_rank,
        semantic_rank: found.semantic_rank,
        similarity: found.similarity,
    })
}

// ---------------------------------------------------------------------------
// Format-4 -> Format-5 upgrade (compressed documents + contentless_delete FTS5)
// ---------------------------------------------------------------------------

/// Converts every pot's format-4 `documents.sqlite` under `documents_root` to
/// the compressed format-5 layout. Skips `_resource_vectors` (owned by
/// `vector::upgrade_v4`). Safe to call repeatedly: already-converted files are
/// left untouched.
pub fn upgrade_v4(documents_root: &Path) -> Result<(), StoreError> {
    if !documents_root.exists() {
        return Ok(());
    }
    let mut entries: Vec<PathBuf> = fs::read_dir(documents_root)
        .map_err(|e| {
            StoreError::Internal(format!(
                "read documents root {}: {e}",
                documents_root.display()
            ))
        })?
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|path| path.is_dir())
        .collect();
    entries.sort();
    for dir in entries {
        if dir.file_name().and_then(|n| n.to_str()) == Some("_resource_vectors") {
            continue;
        }
        let db_path = dir.join("documents.sqlite");
        if db_path.exists() {
            upgrade_v4_file(&db_path)?;
        }
    }
    Ok(())
}

/// Converts a single format-4 `documents.sqlite` file to format 5.
///
/// The old file (and its WAL, if any) stays valid until the new file is built,
/// verified, switched to WAL mode, closed, and fsynced. Only then is the old
/// WAL checkpointed/removed and the new file atomically renamed into place,
/// followed by fsyncing the parent directory.
fn upgrade_v4_file(db_path: &Path) -> Result<(), StoreError> {
    if !db_path.exists() {
        return Ok(());
    }
    let old = open_copy(db_path)?;
    if !needs_v4_upgrade(&old)? {
        return Ok(());
    }

    let tmp_path = db_path.with_file_name("documents.sqlite.v5.tmp");
    let remove_tmp = |path: &Path| {
        for suffix in ["", "-wal", "-shm"] {
            let mut name = path.as_os_str().to_owned();
            name.push(suffix);
            let _ = fs::remove_file(PathBuf::from(name));
        }
    };
    remove_tmp(&tmp_path);

    let result = convert_v4_to_tmp(&old, &tmp_path);
    drop(old);
    if let Err(err) = result {
        remove_tmp(&tmp_path);
        return Err(err);
    }

    // Fsync the completed temp DB before touching the old file.
    fs::File::options()
        .read(true)
        .write(true)
        .open(&tmp_path)
        .and_then(|f| f.sync_all())
        .map_err(|e| StoreError::Internal(format!("sync {}: {e}", tmp_path.display())))?;

    // If the old file has a WAL, fold it into the old main file first so
    // removing `-wal`/`-shm` leaves the old file valid right up to rename.
    let wal_path = sidecar_path(db_path, "-wal");
    let shm_path = sidecar_path(db_path, "-shm");
    if wal_path.exists() {
        if fs::metadata(&wal_path).map_or(0, |m| m.len()) > 0 {
            let conn = Connection::open(db_path).map_err(|e| {
                StoreError::Internal(format!("open {} for checkpoint: {e}", db_path.display()))
            })?;
            conn.busy_timeout(BUSY_TIMEOUT).map_err(map_sql_err)?;
            let (busy, log, checkpointed): (i64, i64, i64) = conn
                .query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |r| {
                    Ok((r.get(0)?, r.get(1)?, r.get(2)?))
                })
                .map_err(map_sql_err)?;
            if busy != 0 || (log >= 0 && checkpointed < log) {
                remove_tmp(&tmp_path);
                return Err(StoreError::Internal(format!(
                    "cannot checkpoint {} before upgrade swap (busy={busy}, log={log}, checkpointed={checkpointed})",
                    db_path.display()
                )));
            }
            drop(conn);
        }
        let _ = fs::remove_file(&wal_path);
    }
    let _ = fs::remove_file(&shm_path);
    // SQLite deletes only a journal that it used.
    let _ = fs::remove_file(sidecar_path(db_path, "-journal"));

    fs::rename(&tmp_path, db_path).map_err(|e| {
        StoreError::Internal(format!(
            "rename {} -> {}: {e}",
            tmp_path.display(),
            db_path.display()
        ))
    })?;
    #[cfg(unix)]
    if let Some(parent) = db_path.parent() {
        fs::File::open(parent)
            .and_then(|d| d.sync_all())
            .map_err(|e| StoreError::Internal(format!("sync dir {}: {e}", parent.display())))?;
    }
    Ok(())
}

fn sidecar_path(db_path: &Path, suffix: &str) -> PathBuf {
    let mut name = db_path.as_os_str().to_owned();
    name.push(suffix);
    PathBuf::from(name)
}

/// Opens a copy of an old file as the release that wrote it does. SQLite takes
/// back a change that did not finish, and the tables that the file does not have
/// yet are made.
fn open_copy(db_path: &Path) -> Result<Connection, StoreError> {
    let conn = Connection::open(db_path)
        .map_err(|e| StoreError::Internal(format!("open {}: {e}", db_path.display())))?;
    conn.busy_timeout(BUSY_TIMEOUT).map_err(map_sql_err)?;
    if !has_every_table(&conn)? {
        // A stop can leave a file of format 5 without all of its tables too.
        let is_new = table_has_column(&conn, "revisions", "raw_len")?;
        let schema = if is_new { SCHEMA } else { SCHEMA_V4 };
        conn.execute_batch(schema).map_err(map_sql_err)?;
    }
    Ok(conn)
}

/// This index is the last thing that `SCHEMA` and `SCHEMA_V4` make.
fn has_every_table(conn: &Connection) -> Result<bool, StoreError> {
    let last = "SELECT 1 FROM sqlite_master WHERE name = 'windows_pending'";
    let made = conn.query_row(last, [], |_| Ok(())).optional();
    Ok(made.map_err(map_sql_err)?.is_some())
}

/// The tables that a format-4 release makes, one by one, when it opens a file.
/// A stop can leave a file with only the first of them.
const SCHEMA_V4: &str = "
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

fn table_has_column(conn: &Connection, table: &str, column: &str) -> Result<bool, StoreError> {
    let sql = format!("PRAGMA table_info({table})");
    let cols: Vec<String> = rows(conn, &sql, [], |r| r.get(1))?;
    Ok(cols.iter().any(|c| c == column))
}

fn needs_v4_upgrade(conn: &Connection) -> Result<bool, StoreError> {
    let has_codec = table_has_column(conn, "texts", "codec")?;
    let has_raw_len = table_has_column(conn, "revisions", "raw_len")?;
    if has_codec && has_raw_len {
        return Ok(false);
    }
    if has_codec != has_raw_len {
        return Err(StoreError::Internal(
            "documents.sqlite has partially upgraded schema".into(),
        ));
    }
    Ok(true)
}

fn convert_v4_to_tmp(old: &Connection, tmp_path: &Path) -> Result<(), StoreError> {
    let mut new = Connection::open(tmp_path)
        .map_err(|e| StoreError::Internal(format!("create {}: {e}", tmp_path.display())))?;
    // Disable journaling and fsync only for the unlinked temp build; we switch
    // to WAL + FULL and fsync the file before renaming it over the old one.
    new.execute_batch(&format!(
        "PRAGMA page_size = {DB_PAGE_SIZE}; PRAGMA journal_mode = OFF; \
         PRAGMA synchronous = OFF; PRAGMA foreign_keys = OFF;"
    ))
    .map_err(map_sql_err)?;
    new.execute_batch(SCHEMA).map_err(map_sql_err)?;

    let tx = new
        .transaction_with_behavior(TransactionBehavior::Immediate)
        .map_err(map_sql_err)?;

    // 1. pot
    let old_purged: i64 = old
        .query_row("SELECT purged FROM pot WHERE id = 1", [], |r| r.get(0))
        .map_err(map_sql_err)?;
    tx.execute("UPDATE pot SET purged = ?1 WHERE id = 1", [old_purged])
        .map_err(map_sql_err)?;

    // 2. documents
    {
        let mut sel = old
            .prepare("SELECT slug, current, highest, changed, source_ref FROM documents")
            .map_err(map_sql_err)?;
        let mut ins = tx
            .prepare(
                "INSERT INTO documents (slug, current, highest, changed, source_ref)
                 VALUES (?1, ?2, ?3, ?4, ?5)",
            )
            .map_err(map_sql_err)?;
        let mut iter = sel.query([]).map_err(map_sql_err)?;
        while let Some(r) = iter.next().map_err(map_sql_err)? {
            let slug: String = r.get(0).map_err(map_sql_err)?;
            let current: Option<u32> = r.get(1).map_err(map_sql_err)?;
            let highest: u32 = r.get(2).map_err(map_sql_err)?;
            let changed: i64 = r.get(3).map_err(map_sql_err)?;
            let source_ref: Option<String> = r.get(4).map_err(map_sql_err)?;
            ins.execute(params![slug, current, highest, changed, source_ref])
                .map_err(map_sql_err)?;
        }
    }

    // 3. revisions (zstd level 3 on manifest JSON)
    {
        let mut sel = old
            .prepare("SELECT slug, revision, manifest FROM revisions")
            .map_err(map_sql_err)?;
        let mut ins = tx
            .prepare(
                "INSERT INTO revisions (slug, revision, manifest, raw_len)
                 VALUES (?1, ?2, ?3, ?4)",
            )
            .map_err(map_sql_err)?;
        let mut iter = sel.query([]).map_err(map_sql_err)?;
        while let Some(r) = iter.next().map_err(map_sql_err)? {
            let slug: String = r.get(0).map_err(map_sql_err)?;
            let revision: u32 = r.get(1).map_err(map_sql_err)?;
            let raw: String = r.get(2).map_err(map_sql_err)?;
            let (blob, _) = encode_blob(raw.as_bytes());
            ins.execute(params![slug, revision, blob, raw.len() as i64])
                .map_err(map_sql_err)?;
        }
    }

    // 4. texts (stream newest-first per chunk so only one base body sits in RAM)
    {
        let mut sel = old
            .prepare(
                "SELECT text_id, slug, section, seq, since, body FROM texts
                 ORDER BY slug, section, seq, since DESC",
            )
            .map_err(map_sql_err)?;
        let mut ins = tx
            .prepare(
                "INSERT INTO texts (text_id, slug, section, seq, since, body, raw_len, codec, base_id)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            )
            .map_err(map_sql_err)?;
        let mut prev: Option<(String, String, u32, i64, String)> = None;
        let mut iter = sel.query([]).map_err(map_sql_err)?;
        while let Some(r) = iter.next().map_err(map_sql_err)? {
            let text_id: i64 = r.get(0).map_err(map_sql_err)?;
            let slug: String = r.get(1).map_err(map_sql_err)?;
            let section: String = r.get(2).map_err(map_sql_err)?;
            let seq: u32 = r.get(3).map_err(map_sql_err)?;
            let since: u32 = r.get(4).map_err(map_sql_err)?;
            let body: String = r.get(5).map_err(map_sql_err)?;
            let (full_blob, full_codec) = encode_blob(body.as_bytes());
            let (blob, codec, base_id) = match &prev {
                Some((ps, psec, pseq, prev_id, prev_body))
                    if ps == &slug && psec == &section && *pseq == seq =>
                {
                    match encode_reverse_delta(
                        prev_body.as_bytes(),
                        body.as_bytes(),
                        full_blob.len(),
                    ) {
                        Some((dblob, dcodec)) => (dblob, dcodec, Some(*prev_id)),
                        None => (full_blob, full_codec, None),
                    }
                }
                _ => (full_blob, full_codec, None),
            };
            ins.execute(params![
                text_id,
                slug,
                section,
                seq,
                since,
                blob,
                body.len() as i64,
                codec,
                base_id
            ])
            .map_err(map_sql_err)?;
            prev = Some((slug, section, seq, text_id, body));
        }
    }

    // 5. chunks (preserve exact chunk_id)
    {
        let mut sel = old
            .prepare("SELECT chunk_id, slug, section, seq, title, label, text_id, safe FROM chunks")
            .map_err(map_sql_err)?;
        let mut ins = tx
            .prepare(
                "INSERT INTO chunks (chunk_id, slug, section, seq, title, label, text_id, safe)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            )
            .map_err(map_sql_err)?;
        let mut iter = sel.query([]).map_err(map_sql_err)?;
        while let Some(r) = iter.next().map_err(map_sql_err)? {
            let chunk_id: i64 = r.get(0).map_err(map_sql_err)?;
            let slug: String = r.get(1).map_err(map_sql_err)?;
            let section: String = r.get(2).map_err(map_sql_err)?;
            let seq: u32 = r.get(3).map_err(map_sql_err)?;
            let title: String = r.get(4).map_err(map_sql_err)?;
            let label: String = r.get(5).map_err(map_sql_err)?;
            let text_id: i64 = r.get(6).map_err(map_sql_err)?;
            let safe: Option<String> = r.get(7).map_err(map_sql_err)?;
            ins.execute(params![
                chunk_id, slug, section, seq, title, label, text_id, safe
            ])
            .map_err(map_sql_err)?;
        }
    }

    // 6. words (read plain bodies directly from the old DB; no decompression)
    {
        let mut sel = old
            .prepare(
                "SELECT chunk_id, title, label, COALESCE(safe, body)
                 FROM chunks JOIN texts USING (text_id)",
            )
            .map_err(map_sql_err)?;
        let mut ins = tx
            .prepare("INSERT INTO words (rowid, title, label, body) VALUES (?1, ?2, ?3, ?4)")
            .map_err(map_sql_err)?;
        let mut iter = sel.query([]).map_err(map_sql_err)?;
        while let Some(r) = iter.next().map_err(map_sql_err)? {
            let chunk_id: i64 = r.get(0).map_err(map_sql_err)?;
            let title: String = r.get(1).map_err(map_sql_err)?;
            let label: String = r.get(2).map_err(map_sql_err)?;
            let body: String = r.get(3).map_err(map_sql_err)?;
            ins.execute(params![chunk_id, title, label, body])
                .map_err(map_sql_err)?;
        }
    }

    // 7. windows (preserve exact window_id so passage vectors stay aligned)
    {
        let mut sel = old
            .prepare("SELECT window_id, chunk_id, ordinal, embedded FROM windows")
            .map_err(map_sql_err)?;
        let mut ins = tx
            .prepare(
                "INSERT INTO windows (window_id, chunk_id, ordinal, embedded)
                 VALUES (?1, ?2, ?3, ?4)",
            )
            .map_err(map_sql_err)?;
        let mut iter = sel.query([]).map_err(map_sql_err)?;
        while let Some(r) = iter.next().map_err(map_sql_err)? {
            let window_id: i64 = r.get(0).map_err(map_sql_err)?;
            let chunk_id: i64 = r.get(1).map_err(map_sql_err)?;
            let ordinal: i64 = r.get(2).map_err(map_sql_err)?;
            let embedded: i64 = r.get(3).map_err(map_sql_err)?;
            ins.execute(params![window_id, chunk_id, ordinal, embedded])
                .map_err(map_sql_err)?;
        }
    }

    // 8. sqlite_sequence (preserve deleted high-water marks so window_id and
    // chunk_id are never reused, protecting vector alignment under IDX-4).
    let old_seqs = read_sqlite_sequences(old)?;
    for (name, seq) in &old_seqs {
        let updated = tx
            .execute(
                "UPDATE sqlite_sequence SET seq = MAX(seq, ?2) WHERE name = ?1",
                params![name, seq],
            )
            .map_err(map_sql_err)?;
        if updated == 0 {
            tx.execute(
                "INSERT INTO sqlite_sequence (name, seq) VALUES (?1, ?2)",
                params![name, seq],
            )
            .map_err(map_sql_err)?;
        }
    }

    tx.commit().map_err(map_sql_err)?;

    // Verify row counts and sequence high-water marks match before swapping.
    for table in ["documents", "revisions", "texts", "chunks", "windows"] {
        let want = count(old, &format!("SELECT COUNT(*) FROM {table}"), [])?;
        let got = count(&new, &format!("SELECT COUNT(*) FROM {table}"), [])?;
        if want != got {
            return Err(StoreError::Internal(format!(
                "upgrade count mismatch for {table}: expected {want}, got {got}"
            )));
        }
    }
    let chunks_count = count(&new, "SELECT COUNT(*) FROM chunks", [])?;
    let fts_count = count(&new, "SELECT COUNT(*) FROM words_docsize", [])?;
    if fts_count != chunks_count {
        return Err(StoreError::Internal(format!(
            "upgrade FTS count mismatch: chunks={chunks_count}, words_docsize={fts_count}"
        )));
    }
    let new_purged: i64 = new
        .query_row("SELECT purged FROM pot WHERE id = 1", [], |r| r.get(0))
        .map_err(map_sql_err)?;
    if new_purged != old_purged {
        return Err(StoreError::Internal(format!(
            "upgrade pot.purged mismatch: expected {old_purged}, got {new_purged}"
        )));
    }

    new.execute_batch("PRAGMA journal_mode = WAL; PRAGMA synchronous = FULL;")
        .map_err(map_sql_err)?;
    drop(new);
    Ok(())
}

/// Compares the documents that [`upgrade_v4`] wrote with the old ones, row by
/// row and as a read gives them (`UPG-15`). `old` can have its last writes in a
/// WAL, or lack tables, so it has to be a copy that may change.
pub fn compare_v4(old: &Path, new: &Path) -> Result<Option<Difference>, StoreError> {
    let old = open_copy(old)?;
    let new = Connection::open(new)
        .map_err(|e| StoreError::Internal(format!("open {}: {e}", new.display())))?;
    let plain = [
        ("pot", "SELECT id, purged FROM pot"),
        (
            "documents",
            "SELECT slug, current, highest, changed, source_ref FROM documents ORDER BY slug",
        ),
        (
            "chunks",
            "SELECT chunk_id, slug, section, seq, title, label, text_id, safe
             FROM chunks ORDER BY chunk_id",
        ),
        (
            "windows",
            "SELECT window_id, chunk_id, ordinal, embedded FROM windows ORDER BY window_id",
        ),
        (
            "sqlite_sequence",
            "SELECT name, seq FROM sqlite_sequence ORDER BY name",
        ),
        // Each word with its places, which is all that the index knows.
        ("words", "SELECT term, doc, col, offset FROM temp.places"),
    ];
    for conn in [&old, &new] {
        let sql = "CREATE VIRTUAL TABLE temp.places USING fts5vocab(main, words, instance)";
        conn.execute_batch(sql).map_err(map_sql_err)?;
    }
    for (table, sql) in plain {
        let found = first_difference(table, &old, &new, [sql, sql], Ok, Ok)?;
        if found.is_some() {
            return Ok(found);
        }
    }
    let was_plain = needs_v4_upgrade(&old)?;
    let manifests = [
        "SELECT slug || ' ' || revision, manifest, length(CAST(manifest AS BLOB)) FROM revisions
         ORDER BY slug, revision",
        "SELECT slug || ' ' || revision, manifest, raw_len FROM revisions
         ORDER BY slug, revision",
    ];
    // A text comes right after the newer one that its delta is against.
    let texts = [
        "SELECT slug || ' ' || section || ' ' || seq || ' ' || since, text_id, body,
                length(CAST(body AS BLOB)), 0, NULL
         FROM texts ORDER BY slug, section, seq, since DESC",
        "SELECT slug || ' ' || section || ' ' || seq || ' ' || since, text_id, body, raw_len,
                codec, base_id
         FROM texts ORDER BY slug, section, seq, since DESC",
    ];
    let form = |sql: [&'static str; 2]| if was_plain { sql } else { [sql[1]; 2] };
    let found = first_difference(
        "revisions",
        &old,
        &new,
        form(manifests),
        plain_manifest,
        plain_manifest,
    )?;
    if found.is_some() {
        return Ok(found);
    }
    let (mut before_old, mut before_new) = Default::default();
    first_difference(
        "texts",
        &old,
        &new,
        form(texts),
        |row| plain_text(&old, &mut before_old, row),
        |row| plain_text(&new, &mut before_new, row),
    )
}

type SqlRow = Vec<rusqlite::types::Value>;

/// The first row that differs. The first column of a row is its key, and `sql`
/// puts both sides in the same order.
fn first_difference(
    table: &str,
    old: &Connection,
    new: &Connection,
    sql: [&str; 2],
    mut read_old: impl FnMut(SqlRow) -> Result<SqlRow, StoreError>,
    mut read_new: impl FnMut(SqlRow) -> Result<SqlRow, StoreError>,
) -> Result<Option<Difference>, StoreError> {
    use rusqlite::types::Value;
    let mut old = old.prepare(sql[0]).map_err(map_sql_err)?;
    let mut new = new.prepare(sql[1]).map_err(map_sql_err)?;
    let width = old.column_count();
    let row = |row: &rusqlite::Row<'_>| (0..width).map(|at| row.get(at)).collect();
    let mut old = old.query_map([], row).map_err(map_sql_err)?;
    let mut new = new.query_map([], row).map_err(map_sql_err)?;
    loop {
        let old: Option<SqlRow> = old.next().transpose().map_err(map_sql_err)?;
        let new: Option<SqlRow> = new.next().transpose().map_err(map_sql_err)?;
        let Some(first) = old.as_ref().or(new.as_ref()) else {
            return Ok(None);
        };
        let key = match &first[0] {
            Value::Text(key) => key.clone(),
            Value::Integer(key) => key.to_string(),
            other => format!("{other:?}"),
        };
        let is_same = match (old, new) {
            (Some(old), Some(new)) if old[0] == new[0] => {
                let old = read_old(old)?;
                // What cannot be read any more is not what was there.
                read_new(new).is_ok_and(|new| new == old)
            }
            _ => false,
        };
        if !is_same {
            return Ok(Some(Difference::new(table, key)));
        }
    }
}

fn bytes_of(value: rusqlite::types::Value) -> Result<Vec<u8>, StoreError> {
    use rusqlite::types::Value;
    match value {
        Value::Text(text) => Ok(text.into_bytes()),
        Value::Blob(bytes) => Ok(bytes),
        other => Err(StoreError::Internal(format!("{other:?} is no text"))),
    }
}

fn size_of(value: &rusqlite::types::Value) -> Result<usize, StoreError> {
    use rusqlite::types::Value;
    let size = match value {
        Value::Integer(size) => usize::try_from(*size).ok(),
        _ => None,
    };
    size.ok_or_else(|| StoreError::Internal(format!("{value:?} is no size")))
}

/// Puts the JSON of a manifest in the place of its stored form.
fn plain_manifest(mut row: SqlRow) -> Result<SqlRow, StoreError> {
    let size = size_of(&row[2])?;
    let stored = bytes_of(std::mem::replace(&mut row[1], rusqlite::types::Value::Null))?;
    row[1] = decode_manifest(&stored, size)?.into();
    Ok(row)
}

/// Puts a text in the place of its stored form. `before` is the text of the row
/// before this one, and its ID.
fn plain_text(
    conn: &Connection,
    before: &mut (i64, Vec<u8>),
    mut row: SqlRow,
) -> Result<SqlRow, StoreError> {
    use rusqlite::types::Value;
    let (Value::Integer(id), Value::Integer(codec)) = (&row[1], &row[4]) else {
        return Err(StoreError::Internal("a text without its ID".into()));
    };
    let (id, codec, size) = (*id, *codec, size_of(&row[3])?);
    let text = match &row[5] {
        // A read follows the deltas from the newest text. That is the same,
        // because each text was compared before the next one is made of it.
        Value::Integer(base) if *base != before.0 => decode_text_chain(conn, id)?.into_bytes(),
        _ => {
            let blob = bytes_of(std::mem::replace(&mut row[2], Value::Null))?;
            decode_text(&before.1, id, blob, size, codec)?
        }
    };
    *before = (id, text.clone());
    row[2] = text.into();
    row.truncate(3);
    Ok(row)
}

fn read_sqlite_sequences(conn: &Connection) -> Result<Vec<(String, i64)>, StoreError> {
    let exists = conn
        .query_row(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'sqlite_sequence'",
            [],
            |_| Ok(()),
        )
        .optional()
        .map_err(map_sql_err)?
        .is_some();
    if !exists {
        return Ok(Vec::new());
    }
    rows(
        conn,
        "SELECT name, seq FROM sqlite_sequence WHERE name IN ('chunks', 'windows')",
        [],
        |r| Ok((r.get(0)?, r.get(1)?)),
    )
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

    /// SQLite can give the ID of a deleted text to the next one.
    #[test]
    fn a_read_does_not_see_the_write_of_another_process() {
        let dir = tempfile::tempdir().unwrap();
        let pot = PotId::from("shared");
        let open = || SqliteResourceStore::open(dir.path(), LocalStoreOptions::default()).unwrap();
        let (here, other) = (open(), open());
        let import = |doc: &str, text: &str| {
            let imported = other.import(&pot, doc, sample_source(text), Revision(1));
            imported.unwrap();
        };
        let text_id = |conn: &Connection, doc: &str| {
            let sql = "SELECT text_id FROM texts WHERE slug = ?1";
            rows(conn, sql, [doc], |row| row.get::<_, i64>(0)).map(|found| found[0])
        };
        import("guide", "text of the guide");
        let (id, read) = here
            .read(&pot, |conn| {
                let id = text_id(conn, "guide")?;
                assert!(other.remove(&pot, "guide", Revision(2)).unwrap());
                import("notes", "text of the notes");
                Ok((id, decode_text_chain(conn, id)?))
            })
            .unwrap();
        assert_eq!(read, "text of the guide");
        // The next read sees the write, and the new text has the old ID.
        let next = here.read(&pot, |conn| text_id(conn, "notes")).unwrap();
        assert_eq!(next, id);
        assert_eq!(here.documents(&pot).unwrap(), ["notes"]);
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
        assert_eq!(wal_auto, BULK_WAL_AUTOCHECKPOINT / 4);

        let db_path = bulk_dir
            .join(pot_dir_name(pot.as_str()))
            .join("documents.sqlite");
        let wal_path = db_path.with_file_name("documents.sqlite-wal");
        assert!(fs::metadata(&wal_path).map_or(0, |m| m.len()) > 0);

        // An open read transaction holding the pre-write snapshot blocks TRUNCATE.
        let reader = Connection::open(&db_path).unwrap();
        reader
            .execute_batch("BEGIN; SELECT COUNT(*) FROM documents;")
            .unwrap();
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

    #[test]
    fn line_delta_and_zstd_roundtrip_edge_cases() {
        let cases: &[(&str, &str)] = &[
            ("", ""),
            ("", "hello"),
            ("hello", ""),
            ("no trailing newline", "no trailing newline!"),
            (
                "line one\nline two\nline three\nline four\n",
                "line one\nLINE TWO\nline three\nline four\nextra\n",
            ),
            ("αβγ\nδεζ\nηθι\n", "αβγ\nNEW\nηθι"),
        ];
        for &(base, target) in cases {
            let delta = encode_line_delta(base.as_bytes(), target.as_bytes());
            let decoded = decode_line_delta(base.as_bytes(), &delta).unwrap();
            assert_eq!(decoded, target.as_bytes());
        }
        assert!(decode_line_delta(b"a\nb\n", &[0, 5, 0, 0, 0, 1, 0, 0, 0]).is_err());
        assert!(decode_line_delta(b"a\nb\n", &[1, 10, 0, 0, 0, b'x']).is_err());
        assert!(decode_line_delta(b"a\nb\n", &[9]).is_err());

        let small = b"short text";
        let (raw, codec) = encode_blob(small);
        assert_eq!(codec, CODEC_RAW);
        assert_eq!(decode_manifest(&raw, small.len()).unwrap(), small);

        let big = "repeated paragraph about sqlite durability and wal checkpoints.\n".repeat(20);
        let (comp, codec) = encode_blob(big.as_bytes());
        assert_eq!(codec, CODEC_ZSTD);
        assert!(comp.len() < big.len());
        assert_eq!(decode_manifest(&comp, big.len()).unwrap(), big.as_bytes());
    }

    #[test]
    fn reverse_delta_chain_reads_every_revision_byte_identically() {
        let dir = tempfile::tempdir().unwrap();
        let store = SqliteResourceStore::open(dir.path(), LocalStoreOptions::default()).unwrap();
        let pot = PotId::from("delta-test");
        let base_lines: Vec<String> = (0..40)
            .map(|i| format!("Line {i:02}: storage optimization notes for document store."))
            .collect();
        let mut versions = Vec::new();
        for rev in 0..5u32 {
            let mut lines = base_lines.clone();
            lines[(rev * 5) as usize] = format!("Changed line at revision {}", rev + 1);
            let body = lines.join("\n");
            let (imported, _) = store
                .import(
                    &pot,
                    "guide",
                    sample_source(&body),
                    Revision(u64::from(rev + 1)),
                )
                .unwrap();
            assert_eq!(imported.revision.manifest.revision, rev + 1);
            versions.push(body);
        }

        // Every revision reads back byte-for-byte identically.
        for (idx, expected) in versions.iter().enumerate() {
            let id = ResourceId {
                doc: "guide".into(),
                section: "body".into(),
                seq: 0,
                revision: Some((idx + 1) as u32),
            };
            assert_eq!(
                store.texts(&pot, &[id]).unwrap(),
                vec![Some(expected.clone())]
            );
        }

        // Newest row stays full (base_id IS NULL); older rows use reverse deltas.
        let (newest_base, delta_rows): (Option<i64>, i64) = store
            .read(&pot, |conn| {
                let b: Option<i64> = conn
                    .query_row(
                        "SELECT base_id FROM texts WHERE slug = 'guide' ORDER BY since DESC LIMIT 1",
                        [],
                        |r| r.get(0),
                    )
                    .map_err(map_sql_err)?;
                let d: i64 = conn
                    .query_row(
                        "SELECT COUNT(*) FROM texts WHERE slug = 'guide' AND base_id IS NOT NULL",
                        [],
                        |r| r.get(0),
                    )
                    .map_err(map_sql_err)?;
                Ok((b, d))
            })
            .unwrap();
        assert!(newest_base.is_none());
        assert_eq!(delta_rows, 4);

        // content_hash decodes compressed manifests cleanly.
        let hash = store.content_hash(&pot).unwrap();
        assert_eq!(hash.len(), 64);
    }

    #[test]
    fn make_snippet_respects_token_boundaries_prefixes_and_windows() {
        let filler: String = (0..35)
            .map(|i| format!("filler{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        // Short token (< 4 chars) must not match inside "catalog" when "log" exists later.
        let body = format!("catalog {filler} exact log entry here");
        let snip = make_snippet(&body, "log");
        assert!(snip.contains("exact log entry"), "got: {snip}");
        assert!(snip.starts_with("..."), "got: {snip}");

        // 4+ char token matches by prefix ("durab" matches "durability").
        let body2 = format!("{filler} sqlite durability checkpoint");
        let snip2 = make_snippet(&body2, "durab");
        assert!(snip2.contains("durability"), "got: {snip2}");

        // Unicode case folding matches non-ASCII terms.
        let body3 = format!("{filler} résumé notes end");
        let snip3 = make_snippet(&body3, "RÉSUMÉ");
        assert!(snip3.contains("résumé"), "got: {snip3}");

        // Match absent from body falls back to the first 24 tokens.
        let body4 = (0..30)
            .map(|i| format!("word{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        let snip4 = make_snippet(&body4, "absent");
        assert!(snip4.starts_with("word0 "), "got: {snip4}");
        assert!(snip4.ends_with("word23..."), "got: {snip4}");
    }

    /// Damages one thing at a time in a copy of `new`.
    fn finds_every_damage(old: &Path, new: &Path) {
        assert_eq!(compare_v4(old, new).unwrap(), None);
        assert_eq!(compare_v4(new, new).unwrap(), None);
        let folder = tempfile::tempdir().unwrap();
        let copy = folder.path().join("documents.sqlite");
        for (table, sql) in [
            ("pot", "UPDATE pot SET purged = 8"),
            ("documents", "DELETE FROM documents WHERE slug = 'gone'"),
            (
                "documents",
                "UPDATE documents SET changed = 12 WHERE slug = 'guide'",
            ),
            ("chunks", "UPDATE chunks SET safe = safe || '.'"),
            ("windows", "UPDATE windows SET embedded = 0"),
            (
                "sqlite_sequence",
                "UPDATE sqlite_sequence SET seq = 1 WHERE name = 'windows'",
            ),
            ("words", "DELETE FROM words WHERE rowid = 42"),
            ("revisions", "DELETE FROM revisions WHERE revision = 1"),
            (
                "revisions",
                "UPDATE revisions SET manifest = x'00' WHERE revision = 2",
            ),
            ("texts", "DELETE FROM texts WHERE since = 1"),
            ("texts", "UPDATE texts SET body = x'00' WHERE since = 1"),
            ("texts", "UPDATE texts SET since = 4 WHERE since = 3"),
        ] {
            fs::copy(new, &copy).unwrap();
            let conn = Connection::open(&copy).unwrap();
            conn.execute_batch("PRAGMA foreign_keys = OFF").unwrap();
            conn.execute_batch(sql).unwrap();
            drop(conn);
            let found = compare_v4(old, &copy).unwrap();
            assert_eq!(
                found.map(|found| found.table).as_deref(),
                Some(table),
                "{sql}"
            );
        }
    }

    #[test]
    fn upgrade_v4_preserves_bytes_bm25_sequences_wal_and_is_idempotent() {
        let dir = tempfile::tempdir().unwrap();
        let pot = PotId::from("up-test");
        let pot_dir = dir.path().join(pot_dir_name(pot.as_str()));
        fs::create_dir_all(&pot_dir).unwrap();
        let db_path = pot_dir.join("documents.sqlite");
        // Marker inside _resource_vectors must stay untouched.
        let vec_dir = dir.path().join("_resource_vectors");
        fs::create_dir_all(&vec_dir).unwrap();
        let marker = vec_dir.join("keep.txt");
        fs::write(&marker, b"untouched").unwrap();

        let base_lines: Vec<String> = (0..30)
            .map(|i| format!("Line {i:02}: durability checkpoint note for sqlite upgrade."))
            .collect();
        let v1 = base_lines.join("\n");
        let mut l2 = base_lines.clone();
        l2[5] = "Line 05: revised checkpoint token alpha.".into();
        let v2 = l2.join("\n");
        let mut l3 = l2.clone();
        l3[12] = "Line 12: config {\"api_key\": \"abcdefghijklmnopqrstuvwxyz123456\"}.".into();
        let v3 = l3.join("\n");
        let v3_safe = redact_text(&v3).expect("should redact fake key");

        let make_manifest = |slug: &str, rev: u32| {
            serde_json::json!({
                "doc": slug,
                "revision": rev,
                "source_ref": "docs/guide.md",
                "source_kind": "markdown",
                "sections": [{
                    "slug": "body",
                    "title": "Guide",
                    "summary": "s",
                    "chunks": [{ "seq": 0, "label": "all" }]
                }],
                "needs_review": []
            })
            .to_string()
        };

        let old_bm25: Vec<(i64, f64)>;
        {
            let source = tempfile::tempdir().unwrap();
            let source_path = source.path().join("documents.sqlite");
            let conn = Connection::open(&source_path).unwrap();
            conn.execute_batch("PRAGMA journal_mode = WAL; PRAGMA synchronous = FULL;")
                .unwrap();
            conn.execute_batch(SCHEMA_V4).unwrap();
            conn.execute("UPDATE pot SET purged = 7 WHERE id = 1", [])
                .unwrap();
            conn.execute(
                "INSERT INTO documents VALUES ('guide', 3, 3, 12, 'docs/guide.md')",
                [],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO documents VALUES ('gone', NULL, 9, 10, NULL)",
                [],
            )
            .unwrap();
            for (rev, body) in [(1u32, &v1), (2, &v2), (3, &v3)] {
                conn.execute(
                    "INSERT INTO revisions VALUES ('guide', ?1, ?2)",
                    params![rev, make_manifest("guide", rev)],
                )
                .unwrap();
                conn.execute(
                    "INSERT INTO texts (slug, section, seq, since, body) VALUES ('guide', 'body', 0, ?1, ?2)",
                    params![rev, body],
                )
                .unwrap();
            }
            let last_text_id = conn.last_insert_rowid();
            conn.execute(
                "INSERT INTO chunks (chunk_id, slug, section, seq, title, label, text_id, safe)
                 VALUES (42, 'guide', 'body', 0, 'Guide', 'all', ?1, ?2)",
                params![last_text_id, &v3_safe],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO words (rowid, title, label, body) VALUES (42, 'Guide', 'all', ?1)",
                [&v3_safe],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO windows (window_id, chunk_id, ordinal, embedded) VALUES (100, 42, 0, 1)",
                [],
            )
            .unwrap();
            // Simulate higher deleted chunk_id / window_id values.
            conn.execute(
                "UPDATE sqlite_sequence SET seq = 90 WHERE name = 'chunks'",
                [],
            )
            .unwrap();
            conn.execute(
                "UPDATE sqlite_sequence SET seq = 250 WHERE name = 'windows'",
                [],
            )
            .unwrap();

            let match_expr = build_fts5_match_expression("checkpoint alpha").unwrap();
            old_bm25 = rows(
                &conn,
                "SELECT rowid, bm25(words, 2.0, 1.5, 1.0) FROM words WHERE words MATCH ?1 ORDER BY 2, 1",
                [&match_expr],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .unwrap();
            // The last write is only in the WAL. Closing the connection would move
            // it to the main file, so the files are copied before that.
            conn.query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |_| Ok(()))
                .unwrap();
            fs::copy(&source_path, &db_path).unwrap();
            conn.execute("UPDATE documents SET changed = 15 WHERE slug = 'guide'", [])
                .unwrap();
            assert_eq!(fs::read(&source_path).unwrap(), fs::read(&db_path).unwrap());
            let (from, to) = [&source_path, &db_path]
                .map(|path| sidecar_path(path, "-wal"))
                .into();
            assert!(fs::copy(from, to).unwrap() > 0);
        }
        let before = tempfile::tempdir().unwrap();
        for name in ["documents.sqlite", "documents.sqlite-wal"] {
            fs::copy(pot_dir.join(name), before.path().join(name)).unwrap();
        }

        // Convert once: no stale WAL/SHM sidecars remain after the swap.
        upgrade_v4(dir.path()).unwrap();
        assert!(!sidecar_path(&db_path, "-wal").exists());
        assert!(!sidecar_path(&db_path, "-shm").exists());

        // Calling again is idempotent (SQLite may create an empty WAL on open).
        upgrade_v4(dir.path()).unwrap();
        assert_eq!(fs::read(&marker).unwrap(), b"untouched");
        assert_eq!(
            fs::metadata(sidecar_path(&db_path, "-wal")).map_or(0, |m| m.len()),
            0
        );
        finds_every_damage(&before.path().join("documents.sqlite"), &db_path);

        let store = SqliteResourceStore::open(dir.path(), LocalStoreOptions::default()).unwrap();
        for (rev, expected) in [(1u32, &v1), (2, &v2), (3, &v3)] {
            let id = ResourceId {
                doc: "guide".into(),
                section: "body".into(),
                seq: 0,
                revision: Some(rev),
            };
            assert_eq!(
                store.texts(&pot, &[id]).unwrap(),
                vec![Some(expected.clone())]
            );
        }

        // Check sequences, purged, deleted highest, WAL-updated changed, and exact BM25.
        store
            .read(&pot, |conn| {
                assert_eq!(purged(conn)?, 7);
                let (highest, changed): (u32, i64) = conn
                    .query_row("SELECT highest, changed FROM documents WHERE slug = 'gone'", [], |r| {
                        Ok((r.get(0)?, r.get(1)?))
                    })
                    .map_err(map_sql_err)?;
                assert_eq!((highest, changed), (9, 10));
                let g_changed: i64 = conn
                    .query_row("SELECT changed FROM documents WHERE slug = 'guide'", [], |r| r.get(0))
                    .map_err(map_sql_err)?;
                assert_eq!(g_changed, 15);
                let seqs = read_sqlite_sequences(conn)?;
                assert!(seqs.contains(&("chunks".into(), 90)));
                assert!(seqs.contains(&("windows".into(), 250)));
                let match_expr = build_fts5_match_expression("checkpoint alpha").unwrap();
                let new_bm25: Vec<(i64, f64)> = rows(
                    conn,
                    "SELECT rowid, bm25(words, 2.0, 1.5, 1.0) FROM words WHERE words MATCH ?1 ORDER BY 2, 1",
                    [&match_expr],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                )?;
                assert_eq!(new_bm25, old_bm25);
                // Secret must NOT be searchable or returned in snippets.
                let secret_hits = rows(
                    conn,
                    "SELECT rowid FROM words WHERE words MATCH '\"abcdefghijklmnopqrstuvwxyz123456\"'",
                    [],
                    |r| r.get::<_, i64>(0),
                )?;
                assert!(secret_hits.is_empty());
                Ok(())
            })
            .unwrap();
        let hits = store
            .search_resources(&pot, "checkpoint alpha", None, None, 5)
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert!(!hits[0].snippet.contains("abcdefghijklmnopqrstuvwxyz123456"));
    }
}
