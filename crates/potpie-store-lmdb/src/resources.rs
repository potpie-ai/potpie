//! Per-pot SQLite WAL + FTS5 `ResourceStore` and hybrid BM25 + SQ8 `ResourceIndex`.
//!
//! Each pot stores its resource documents, chunks, FTS5 inverted index
//! (`tokenize="unicode61 tokenchars '_'"`), and 900-char/150-overlap embedding
//! windows in `<root>/<pot_dir>/resources.sqlite`. Semantic vectors for windows
//! are stored in a dedicated disk-backed [`Sq8VectorIndex`] rooted at
//! `<root>/_resource_vectors` so claim IDs and window IDs never share an ID space.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use potpie_core::claims::UtcMicros;
use potpie_core::fts::{
    build_fts5_match_expression, split_embedding_windows, EMBED_WINDOW_CHARS,
    EMBED_WINDOW_OVERLAP_CHARS,
};
use potpie_core::identity::pot_dir_name;
use potpie_store_api::{
    DurabilityMode, Embedder, LocalStoreOptions, PotId, ResourceChunk, ResourceDocument,
    ResourceHit, ResourceIndex, ResourceIndexStatus, ResourceStore, ResourceSummary, StoreError,
    VectorIndex,
};
use roaring::RoaringBitmap;
use rusqlite::{params, Connection, OptionalExtension};

use crate::vector::Sq8VectorIndex;

const RRF_K: f64 = 60.0;

struct PotSqlite {
    conn: Connection,
    last_used: AtomicU64,
}

impl PotSqlite {
    fn open(dir: &Path, durability: DurabilityMode) -> Result<Self, StoreError> {
        fs::create_dir_all(dir).map_err(|e| {
            StoreError::Internal(format!("create resource dir {}: {e}", dir.display()))
        })?;
        let db_path = dir.join("resources.sqlite");
        let conn = Connection::open(&db_path)
            .map_err(|e| StoreError::Internal(format!("open {}: {e}", db_path.display())))?;

        let sync_mode = match durability {
            DurabilityMode::Strict => "FULL",
            DurabilityMode::Bulk => "NORMAL",
        };
        conn.execute_batch(&format!(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = {sync_mode};
             PRAGMA foreign_keys = ON;
             PRAGMA busy_timeout = 5000;
             CREATE TABLE IF NOT EXISTS documents (
                 slug TEXT PRIMARY KEY,
                 title TEXT NOT NULL,
                 source_kind TEXT NOT NULL,
                 source_ref TEXT,
                 imported_at INTEGER NOT NULL
             );
             CREATE TABLE IF NOT EXISTS chunks (
                 chunk_rowid INTEGER PRIMARY KEY AUTOINCREMENT,
                 doc_slug TEXT NOT NULL REFERENCES documents(slug) ON DELETE CASCADE,
                 chunk_id TEXT NOT NULL,
                 heading TEXT,
                 body TEXT NOT NULL,
                 ordinal INTEGER NOT NULL,
                 UNIQUE(doc_slug, chunk_id)
             );
             CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                 doc_slug UNINDEXED,
                 chunk_id UNINDEXED,
                 title,
                 heading,
                 body,
                 tokenize = \"unicode61 tokenchars '_'\"
             );
             CREATE TABLE IF NOT EXISTS windows (
                 window_id INTEGER PRIMARY KEY AUTOINCREMENT,
                 doc_slug TEXT NOT NULL REFERENCES documents(slug) ON DELETE CASCADE,
                 chunk_id TEXT NOT NULL,
                 window_ordinal INTEGER NOT NULL,
                 window_text TEXT NOT NULL,
                 indexed INTEGER NOT NULL DEFAULT 0
             );
             CREATE INDEX IF NOT EXISTS idx_chunks_slug ON chunks(doc_slug, ordinal);
             CREATE INDEX IF NOT EXISTS idx_windows_slug ON windows(doc_slug);
             CREATE INDEX IF NOT EXISTS idx_windows_indexed ON windows(indexed);"
        ))
        .map_err(map_sql_err)?;

        Ok(Self {
            conn,
            last_used: AtomicU64::new(0),
        })
    }
}

fn map_sql_err(err: rusqlite::Error) -> StoreError {
    StoreError::Internal(format!("SQLite error: {err}"))
}

/// Persistent per-pot SQLite WAL + FTS5 + SQ8 hybrid resource store and index.
pub struct SqliteResourceStore {
    root: PathBuf,
    options: LocalStoreOptions,
    open: Mutex<BTreeMap<String, Arc<Mutex<PotSqlite>>>>,
    clock: AtomicU64,
    vectors: Sq8VectorIndex,
}

impl SqliteResourceStore {
    pub fn open(root: impl Into<PathBuf>, options: LocalStoreOptions) -> Result<Self, StoreError> {
        let root = root.into();
        fs::create_dir_all(&root)
            .map_err(|e| StoreError::Internal(format!("create resource root: {e}")))?;
        let vectors = Sq8VectorIndex::open(root.join("_resource_vectors"), options)?;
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

    fn embed_pending_windows(
        &self,
        pot_id: &PotId,
        conn: &mut Connection,
        embedder: &dyn Embedder,
    ) -> Result<(), StoreError> {
        self.vectors.check_or_bind_embedder(
            pot_id,
            embedder.embedder_id(),
            embedder.dimensions(),
        )?;

        let pending: Vec<(u32, String)> = {
            let mut stmt = conn
                .prepare("SELECT window_id, window_text FROM windows WHERE indexed = 0 ORDER BY window_id ASC")
                .map_err(map_sql_err)?;
            let rows = stmt
                .query_map([], |row| {
                    let id: i64 = row.get(0)?;
                    let text: String = row.get(1)?;
                    Ok((id as u32, text))
                })
                .map_err(map_sql_err)?;
            let mut out = Vec::new();
            for r in rows {
                out.push(r.map_err(map_sql_err)?);
            }
            out
        };

        if pending.is_empty() {
            return Ok(());
        }

        let refs: Vec<&str> = pending.iter().map(|(_, t)| t.as_str()).collect();
        let vecs = embedder.embed_batch(&refs)?;
        for ((wid, _), vec) in pending.iter().zip(vecs.iter()) {
            self.vectors.upsert(pot_id, *wid, vec)?;
        }

        let tx = conn.transaction().map_err(map_sql_err)?;
        {
            let mut upd = tx
                .prepare("UPDATE windows SET indexed = 1 WHERE window_id = ?1")
                .map_err(map_sql_err)?;
            for (wid, _) in &pending {
                upd.execute(params![*wid as i64]).map_err(map_sql_err)?;
            }
        }
        tx.commit().map_err(map_sql_err)?;
        Ok(())
    }

    fn status_from_conn(
        &self,
        pot_id: &PotId,
        conn: &Connection,
    ) -> Result<ResourceIndexStatus, StoreError> {
        let document_count: i64 = conn
            .query_row("SELECT COUNT(*) FROM documents", [], |r| r.get(0))
            .map_err(map_sql_err)?;
        let chunk_count: i64 = conn
            .query_row("SELECT COUNT(*) FROM chunks", [], |r| r.get(0))
            .map_err(map_sql_err)?;
        let indexed_windows: i64 = conn
            .query_row("SELECT COUNT(*) FROM windows WHERE indexed = 1", [], |r| {
                r.get(0)
            })
            .map_err(map_sql_err)?;
        let pending_windows: i64 = conn
            .query_row("SELECT COUNT(*) FROM windows WHERE indexed = 0", [], |r| {
                r.get(0)
            })
            .map_err(map_sql_err)?;
        let embedder_id = self.vectors.bound_embedder(pot_id)?.map(|(id, _)| id);

        Ok(ResourceIndexStatus {
            pot_id: pot_id.clone(),
            backend: "sqlite-wal-fts5+sq8".to_string(),
            document_count: document_count.max(0) as usize,
            chunk_count: chunk_count.max(0) as usize,
            indexed_windows: indexed_windows.max(0) as usize,
            pending_windows: pending_windows.max(0) as usize,
            embedder_id,
        })
    }
}

impl ResourceStore for SqliteResourceStore {
    fn import_resource(
        &self,
        doc: ResourceDocument,
        embedder: Option<&dyn Embedder>,
    ) -> Result<ResourceSummary, StoreError> {
        if doc.slug.trim().is_empty() {
            return Err(StoreError::Validation(
                "resource slug cannot be empty".into(),
            ));
        }
        if doc.title.trim().is_empty() {
            return Err(StoreError::Validation(
                "resource title cannot be empty".into(),
            ));
        }

        // Fail fast on embedder mismatch before modifying SQLite state.
        if let Some(emb) = embedder {
            self.vectors.check_or_bind_embedder(
                &doc.pot_id,
                emb.embedder_id(),
                emb.dimensions(),
            )?;
        }

        let handle = self.get_or_open(&doc.pot_id)?;
        let mut guard = handle
            .lock()
            .map_err(|_| StoreError::Internal("poisoned sqlite pot lock".into()))?;

        // Collect existing window IDs for this slug so we can evict old vectors.
        let old_window_ids: Vec<u32> = {
            let mut stmt = guard
                .conn
                .prepare("SELECT window_id FROM windows WHERE doc_slug = ?1")
                .map_err(map_sql_err)?;
            let rows = stmt
                .query_map(params![&doc.slug], |r| {
                    let id: i64 = r.get(0)?;
                    Ok(id as u32)
                })
                .map_err(map_sql_err)?;
            let mut out = Vec::new();
            for r in rows {
                out.push(r.map_err(map_sql_err)?);
            }
            out
        };

        let tx = guard.conn.transaction().map_err(map_sql_err)?;
        tx.execute(
            "DELETE FROM chunks_fts WHERE doc_slug = ?1",
            params![&doc.slug],
        )
        .map_err(map_sql_err)?;
        tx.execute("DELETE FROM documents WHERE slug = ?1", params![&doc.slug])
            .map_err(map_sql_err)?;

        tx.execute(
            "INSERT INTO documents (slug, title, source_kind, source_ref, imported_at)
             VALUES (?1, ?2, ?3, ?4, ?5)",
            params![
                &doc.slug,
                &doc.title,
                &doc.source_kind,
                &doc.source_ref,
                doc.imported_at.0,
            ],
        )
        .map_err(map_sql_err)?;

        {
            let mut ins_chunk = tx
                .prepare(
                    "INSERT INTO chunks (doc_slug, chunk_id, heading, body, ordinal)
                     VALUES (?1, ?2, ?3, ?4, ?5)",
                )
                .map_err(map_sql_err)?;
            let mut ins_fts = tx
                .prepare(
                    "INSERT INTO chunks_fts (doc_slug, chunk_id, title, heading, body)
                     VALUES (?1, ?2, ?3, ?4, ?5)",
                )
                .map_err(map_sql_err)?;
            let mut ins_win = tx
                .prepare(
                    "INSERT INTO windows (doc_slug, chunk_id, window_ordinal, window_text, indexed)
                     VALUES (?1, ?2, ?3, ?4, 0)",
                )
                .map_err(map_sql_err)?;

            for chunk in &doc.chunks {
                let heading_str = chunk.heading.as_deref().unwrap_or("");
                ins_chunk
                    .execute(params![
                        &doc.slug,
                        &chunk.chunk_id,
                        &chunk.heading,
                        &chunk.body,
                        chunk.ordinal as i64,
                    ])
                    .map_err(map_sql_err)?;
                ins_fts
                    .execute(params![
                        &doc.slug,
                        &chunk.chunk_id,
                        &doc.title,
                        heading_str,
                        &chunk.body,
                    ])
                    .map_err(map_sql_err)?;

                let composite = if heading_str.is_empty() {
                    format!("{}\n{}", doc.title, chunk.body)
                } else {
                    format!("{}\n{}\n{}", doc.title, heading_str, chunk.body)
                };
                let windows = split_embedding_windows(
                    &composite,
                    EMBED_WINDOW_CHARS,
                    EMBED_WINDOW_OVERLAP_CHARS,
                );
                let win_list: Vec<String> = if windows.is_empty() {
                    vec![composite]
                } else {
                    windows
                };
                for (w_ord, w_text) in win_list.iter().enumerate() {
                    ins_win
                        .execute(params![
                            &doc.slug,
                            &chunk.chunk_id,
                            w_ord as i64,
                            w_text.as_str(),
                        ])
                        .map_err(map_sql_err)?;
                }
            }
        }
        tx.commit().map_err(map_sql_err)?;

        for wid in old_window_ids {
            self.vectors.remove(&doc.pot_id, wid)?;
        }

        if let Some(emb) = embedder {
            self.embed_pending_windows(&doc.pot_id, &mut guard.conn, emb)?;
        }

        Ok(ResourceSummary {
            pot_id: doc.pot_id,
            slug: doc.slug,
            title: doc.title,
            source_kind: doc.source_kind,
            source_ref: doc.source_ref,
            imported_at: doc.imported_at,
            chunk_count: doc.chunks.len(),
        })
    }

    fn get_resource(
        &self,
        pot_id: &PotId,
        slug: &str,
    ) -> Result<Option<ResourceDocument>, StoreError> {
        let handle = self.get_or_open(pot_id)?;
        let guard = handle
            .lock()
            .map_err(|_| StoreError::Internal("poisoned sqlite pot lock".into()))?;
        let header: Option<(String, String, Option<String>, i64)> = guard
            .conn
            .query_row(
                "SELECT title, source_kind, source_ref, imported_at FROM documents WHERE slug = ?1",
                params![slug],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
            )
            .optional()
            .map_err(map_sql_err)?;
        let Some((title, source_kind, source_ref, imported_at)) = header else {
            return Ok(None);
        };
        let mut stmt = guard
            .conn
            .prepare(
                "SELECT chunk_id, heading, body, ordinal
                 FROM chunks WHERE doc_slug = ?1 ORDER BY ordinal ASC, chunk_rowid ASC",
            )
            .map_err(map_sql_err)?;
        let rows = stmt
            .query_map(params![slug], |r| {
                let ord: i64 = r.get(3)?;
                Ok(ResourceChunk {
                    chunk_id: r.get(0)?,
                    heading: r.get(1)?,
                    body: r.get(2)?,
                    ordinal: ord.max(0) as u32,
                })
            })
            .map_err(map_sql_err)?;
        let mut chunks = Vec::new();
        for r in rows {
            chunks.push(r.map_err(map_sql_err)?);
        }
        Ok(Some(ResourceDocument {
            pot_id: pot_id.clone(),
            slug: slug.to_string(),
            title,
            source_kind,
            source_ref,
            imported_at: UtcMicros(imported_at),
            chunks,
        }))
    }

    fn list_resources(&self, pot_id: &PotId) -> Result<Vec<ResourceSummary>, StoreError> {
        let handle = self.get_or_open(pot_id)?;
        let guard = handle
            .lock()
            .map_err(|_| StoreError::Internal("poisoned sqlite pot lock".into()))?;
        let mut stmt = guard
            .conn
            .prepare(
                "SELECT d.slug, d.title, d.source_kind, d.source_ref, d.imported_at,
                        (SELECT COUNT(*) FROM chunks c WHERE c.doc_slug = d.slug)
                 FROM documents d
                 ORDER BY d.slug ASC",
            )
            .map_err(map_sql_err)?;
        let rows = stmt
            .query_map([], |r| {
                let imported_at: i64 = r.get(4)?;
                let chunk_count: i64 = r.get(5)?;
                Ok(ResourceSummary {
                    pot_id: pot_id.clone(),
                    slug: r.get(0)?,
                    title: r.get(1)?,
                    source_kind: r.get(2)?,
                    source_ref: r.get(3)?,
                    imported_at: UtcMicros(imported_at),
                    chunk_count: chunk_count.max(0) as usize,
                })
            })
            .map_err(map_sql_err)?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r.map_err(map_sql_err)?);
        }
        Ok(out)
    }

    fn remove_resource(&self, pot_id: &PotId, slug: &str) -> Result<bool, StoreError> {
        let handle = self.get_or_open(pot_id)?;
        let mut guard = handle
            .lock()
            .map_err(|_| StoreError::Internal("poisoned sqlite pot lock".into()))?;

        let window_ids: Vec<u32> = {
            let mut stmt = guard
                .conn
                .prepare("SELECT window_id FROM windows WHERE doc_slug = ?1")
                .map_err(map_sql_err)?;
            let rows = stmt
                .query_map(params![slug], |r| {
                    let id: i64 = r.get(0)?;
                    Ok(id as u32)
                })
                .map_err(map_sql_err)?;
            let mut out = Vec::new();
            for r in rows {
                out.push(r.map_err(map_sql_err)?);
            }
            out
        };

        let tx = guard.conn.transaction().map_err(map_sql_err)?;
        tx.execute("DELETE FROM chunks_fts WHERE doc_slug = ?1", params![slug])
            .map_err(map_sql_err)?;
        let deleted = tx
            .execute("DELETE FROM documents WHERE slug = ?1", params![slug])
            .map_err(map_sql_err)?;
        tx.commit().map_err(map_sql_err)?;

        for wid in window_ids {
            self.vectors.remove(pot_id, wid)?;
        }
        Ok(deleted > 0)
    }
}

impl ResourceIndex for SqliteResourceStore {
    fn resource_index_status(&self, pot_id: &PotId) -> Result<ResourceIndexStatus, StoreError> {
        let handle = self.get_or_open(pot_id)?;
        let guard = handle
            .lock()
            .map_err(|_| StoreError::Internal("poisoned sqlite pot lock".into()))?;
        self.status_from_conn(pot_id, &guard.conn)
    }

    fn build_resource_index(
        &self,
        pot_id: &PotId,
        embedder: Option<&dyn Embedder>,
    ) -> Result<ResourceIndexStatus, StoreError> {
        let handle = self.get_or_open(pot_id)?;
        let mut guard = handle
            .lock()
            .map_err(|_| StoreError::Internal("poisoned sqlite pot lock".into()))?;
        if let Some(emb) = embedder {
            self.embed_pending_windows(pot_id, &mut guard.conn, emb)?;
        }
        self.status_from_conn(pot_id, &guard.conn)
    }

    fn rebuild_resource_index(
        &self,
        pot_id: &PotId,
        embedder: Option<&dyn Embedder>,
    ) -> Result<ResourceIndexStatus, StoreError> {
        let handle = self.get_or_open(pot_id)?;
        let mut guard = handle
            .lock()
            .map_err(|_| StoreError::Internal("poisoned sqlite pot lock".into()))?;

        let tx = guard.conn.transaction().map_err(map_sql_err)?;
        tx.execute("DELETE FROM chunks_fts", [])
            .map_err(map_sql_err)?;
        tx.execute(
            "INSERT INTO chunks_fts (doc_slug, chunk_id, title, heading, body)
             SELECT c.doc_slug, c.chunk_id, d.title, COALESCE(c.heading, ''), c.body
             FROM chunks c
             JOIN documents d ON d.slug = c.doc_slug",
            [],
        )
        .map_err(map_sql_err)?;
        tx.execute("UPDATE windows SET indexed = 0", [])
            .map_err(map_sql_err)?;
        tx.commit().map_err(map_sql_err)?;

        self.vectors.clear_pot(pot_id)?;
        if let Some(emb) = embedder {
            self.embed_pending_windows(pot_id, &mut guard.conn, emb)?;
        }
        self.status_from_conn(pot_id, &guard.conn)
    }

    fn search_resources(
        &self,
        pot_id: &PotId,
        query: &str,
        embedder: Option<&dyn Embedder>,
        limit: usize,
    ) -> Result<Vec<ResourceHit>, StoreError> {
        if limit == 0 || query.trim().is_empty() {
            return Ok(Vec::new());
        }

        let handle = self.get_or_open(pot_id)?;
        let guard = handle
            .lock()
            .map_err(|_| StoreError::Internal("poisoned sqlite pot lock".into()))?;

        struct CandidateAcc {
            doc_slug: String,
            doc_title: String,
            chunk_id: String,
            heading: Option<String>,
            snippet: String,
            lexical_rank: Option<usize>,
            semantic_rank: Option<usize>,
            rrf_score: f64,
        }

        let mut merged: HashMap<(String, String), CandidateAcc> = HashMap::new();
        let fetch_limit = (limit.saturating_mul(4)).max(20);

        // Stage 1: Exact FTS5 BM25 lexical search using Kani-verified safe MATCH expression.
        if let Some(match_expr) = build_fts5_match_expression(query) {
            let mut stmt = guard
                .conn
                .prepare(
                    "SELECT c.doc_slug, d.title, c.chunk_id, c.heading,
                            snippet(chunks_fts, 4, '', '', '...', 24) AS snip,
                            bm25(chunks_fts, 0.0, 0.0, 2.0, 1.5, 1.0) AS rank_score
                     FROM chunks_fts
                     JOIN chunks c
                       ON c.doc_slug = chunks_fts.doc_slug AND c.chunk_id = chunks_fts.chunk_id
                     JOIN documents d ON d.slug = c.doc_slug
                     WHERE chunks_fts MATCH ?1
                     ORDER BY rank_score ASC
                     LIMIT ?2",
                )
                .map_err(map_sql_err)?;

            let rows = stmt
                .query_map(params![match_expr, fetch_limit as i64], |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                        r.get::<_, Option<String>>(3)?,
                        r.get::<_, String>(4)?,
                    ))
                })
                .map_err(map_sql_err)?;

            for (idx, row) in rows.enumerate() {
                let (doc_slug, doc_title, chunk_id, heading, snippet) = row.map_err(map_sql_err)?;
                let rank = idx + 1;
                let key = (doc_slug.clone(), chunk_id.clone());
                let entry = merged.entry(key).or_insert_with(|| CandidateAcc {
                    doc_slug,
                    doc_title,
                    chunk_id,
                    heading,
                    snippet,
                    lexical_rank: None,
                    semantic_rank: None,
                    rrf_score: 0.0,
                });
                if entry.lexical_rank.is_none() {
                    entry.lexical_rank = Some(rank);
                    entry.rrf_score += 1.0 / (RRF_K + rank as f64);
                }
            }
        }

        // Stage 2: SQ8 semantic search over indexed embedding windows.
        if let Some(emb) = embedder {
            let mut candidates = RoaringBitmap::new();
            {
                let mut stmt = guard
                    .conn
                    .prepare("SELECT window_id FROM windows WHERE indexed = 1")
                    .map_err(map_sql_err)?;
                let rows = stmt
                    .query_map([], |r| {
                        let id: i64 = r.get(0)?;
                        Ok(id as u32)
                    })
                    .map_err(map_sql_err)?;
                for r in rows {
                    candidates.insert(r.map_err(map_sql_err)?);
                }
            }

            if !candidates.is_empty() {
                self.vectors
                    .check_or_bind_embedder(pot_id, emb.embedder_id(), emb.dimensions())?;
                let q_vec = emb.embed(query)?;
                let hits =
                    self.vectors
                        .search_filtered(pot_id, &q_vec, &candidates, fetch_limit)?;

                let mut seen_chunks: HashMap<(String, String), usize> = HashMap::new();
                let mut sem_rank = 0usize;
                let mut stmt = guard
                    .conn
                    .prepare(
                        "SELECT w.doc_slug, d.title, w.chunk_id, c.heading, c.body
                         FROM windows w
                         JOIN chunks c ON c.doc_slug = w.doc_slug AND c.chunk_id = w.chunk_id
                         JOIN documents d ON d.slug = w.doc_slug
                         WHERE w.window_id = ?1",
                    )
                    .map_err(map_sql_err)?;

                for (wid, _sim) in hits {
                    let row: Option<(String, String, String, Option<String>, String)> = stmt
                        .query_row(params![wid as i64], |r| {
                            Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?))
                        })
                        .optional()
                        .map_err(map_sql_err)?;
                    let Some((doc_slug, doc_title, chunk_id, heading, body)) = row else {
                        continue;
                    };
                    let key = (doc_slug.clone(), chunk_id.clone());
                    if seen_chunks.contains_key(&key) {
                        continue;
                    }
                    sem_rank += 1;
                    seen_chunks.insert(key.clone(), sem_rank);

                    let snippet = if body.len() > 240 {
                        let end = body
                            .char_indices()
                            .take_while(|(i, _)| *i <= 240)
                            .last()
                            .map(|(i, c)| i + c.len_utf8())
                            .unwrap_or(body.len());
                        format!("{}...", &body[..end])
                    } else {
                        body
                    };

                    let entry = merged.entry(key).or_insert_with(|| CandidateAcc {
                        doc_slug,
                        doc_title,
                        chunk_id,
                        heading,
                        snippet,
                        lexical_rank: None,
                        semantic_rank: None,
                        rrf_score: 0.0,
                    });
                    entry.semantic_rank = Some(sem_rank);
                    entry.rrf_score += 1.0 / (RRF_K + sem_rank as f64);
                }
            }
        }

        let mut out: Vec<ResourceHit> = merged
            .into_values()
            .map(|c| ResourceHit {
                pot_id: pot_id.clone(),
                doc_slug: c.doc_slug,
                doc_title: c.doc_title,
                chunk_id: c.chunk_id,
                heading: c.heading,
                snippet: c.snippet,
                score: c.rrf_score,
                lexical_rank: c.lexical_rank,
                semantic_rank: c.semantic_rank,
            })
            .collect();

        out.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.doc_slug.cmp(&b.doc_slug))
                .then_with(|| a.chunk_id.cmp(&b.chunk_id))
        });
        out.truncate(limit);
        Ok(out)
    }
}
