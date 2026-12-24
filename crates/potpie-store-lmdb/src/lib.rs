//! Per-pot LMDB (`heed`) + `RoaringBitmap` storage backend and pure-Rust
//! `SQ8` + `f32` rescore vector index for Potpie (`potpie-store-lmdb`).
//!
//! Built directly from the DGX Spark C5 local storage benchmark results:
//! - Per-pot LMDB environment with bounded LRU handle eviction (`3 FDs/pot`)
//!   and automatic `map_size` growth on `MapFull`.
//! - `RoaringBitmap` secondary indexes with minority-set indexing
//!   (`_invalidated`, `_retired`) rather than `_active`.
//! - Co-located per-pot `PlanStore` eliminating cross-pot plan lock contention.
//! - Pure-Rust flat `SQ8` (`i8`) + top-80 `f32` rescore `VectorIndex` with zero
//!   C++ dependency.

pub mod db;
pub mod resources;
pub mod vector;

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::PathBuf;

use heed::{RoTxn, RwTxn};
use potpie_core::claims::{ClaimRow, UtcMicros};
use potpie_core::inspection::{Overview, Walk, MAX_NODES};
use potpie_core::journal::{AccessLevel, CommitReceipt, ResourceGuard, RestoreMode, RestorePlan};
use potpie_core::ontology::EntityLabel;
use potpie_core::snapshot::{
    normalize_snapshot_v2, validate_snapshot_merge, SnapshotClaim, SnapshotEntity, SnapshotV2,
    SNAPSHOT_FORMAT_VERSION,
};
use potpie_store_api::delta::{Change, ClaimView, Delta, GraphView};
use potpie_store_api::{
    AppliedMutation, ClaimQuery, ClaimQueryFilter, ClaimSummary, CommitDetail, CommitSummary,
    EntityKey, Fingerprint, GraphAnalytics, GraphCounts, GraphEntity, GraphFreshness,
    GraphInspection, GraphJournal, GraphMutationDoor, GraphSlice, GraphSnapshot, InboxChange,
    InboxFilter, InboxItem, InboxRefusal, InboxStore, LocalStoreOptions, MutationExecutionLookup,
    MutationId, MutationReceipt, MutationResult, PlanId, PlanRecord, PlanStore, PotId,
    PreparedMutation, ProvenanceContext, ReserveOutcome, Revision, StoreError,
    StoredRollbackPreview, WriteDisposition,
};
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};

use crate::db::{
    bitmap_insert, bitmap_remove, is_key, lookup, map_heed_err, read_bitmap, BitmapBucket, PotDb,
    PotPool, TxnErr,
};
pub use crate::resources::SqliteResourceStore;
pub use crate::vector::Sq8VectorIndex;

/// Persistent per-pot LMDB store implementing all Potpie graph and plan traits.
pub struct LmdbStore {
    pool: PotPool,
}

impl LmdbStore {
    pub fn open(root: impl Into<PathBuf>, options: LocalStoreOptions) -> Result<Self, StoreError> {
        let pool = PotPool::new(root.into(), options)?;
        Ok(Self { pool })
    }

    pub fn sync_pot(&self, pot_id: &PotId) -> Result<(), StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        db.force_sync()
    }
}

/// Persisted metadata for a server-generated rollback preview.
/// Never deserializes `RestorePlan` directly; reconstructs and verifies it
/// via `RestorePlan::new` on load (preserving JRN-1).
#[derive(Debug, Clone, Serialize, Deserialize)]
struct StoredPreviewMeta {
    preview_id: String,
    expected_head: String,
    mode: RestoreMode,
    target_commit_id: String,
    inverse_hash: String,
    journal_generation: String,
    resource_generation: u64,
}

// ---------------------------------------------------------------------------
// Internal helpers for loading / indexing claims & entities
// ---------------------------------------------------------------------------

fn load_all_entities(
    db: &PotDb,
    txn: &RoTxn<'_>,
) -> Result<BTreeMap<String, GraphEntity>, StoreError> {
    let mut out = BTreeMap::new();
    let iter = db.entities.iter(txn).map_err(map_heed_err)?;
    for item in iter {
        let (k, bytes) = item.map_err(map_heed_err)?;
        let ent: GraphEntity = serde_json::from_slice(bytes)
            .map_err(|e| StoreError::Internal(format!("corrupt entity {k:?}: {e}")))?;
        out.insert(k.to_string(), ent);
    }
    Ok(out)
}

fn load_all_claims(db: &PotDb, txn: &RoTxn<'_>) -> Result<BTreeMap<String, ClaimRow>, StoreError> {
    let mut out = BTreeMap::new();
    let iter = db.claims.iter(txn).map_err(map_heed_err)?;
    for item in iter {
        let (_ord, bytes) = item.map_err(map_heed_err)?;
        let row: ClaimRow = serde_json::from_slice(bytes)
            .map_err(|e| StoreError::Internal(format!("corrupt claim: {e}")))?;
        out.insert(row.record_id.clone(), row);
    }
    Ok(out)
}

struct TxnView<'a, 'env> {
    db: &'a PotDb,
    txn: &'a mut RwTxn<'env>,
}

impl ClaimView for TxnView<'_, '_> {
    type Error = TxnErr;

    fn claim(&mut self, record_id: &str) -> Result<Option<ClaimRow>, TxnErr> {
        Ok(read_claim(self.db, self.txn, record_id)?)
    }

    fn claims_from(&mut self, subject: &str, predicate: &str) -> Result<Vec<ClaimRow>, TxnErr> {
        let mut found = read_bitmap(&self.db.idx_subject, self.txn, subject)?;
        if !found.is_empty() {
            found &= read_bitmap(&self.db.idx_predicate, self.txn, predicate)?;
        }
        Ok(read_claims(self.db, self.txn, &found)?)
    }

    fn claims_touching(&mut self, entity: &str) -> Result<Vec<ClaimRow>, TxnErr> {
        let mut found = read_bitmap(&self.db.idx_subject, self.txn, entity)?;
        found |= read_bitmap(&self.db.idx_object, self.txn, entity)?;
        Ok(read_claims(self.db, self.txn, &found)?)
    }
}

impl GraphView for TxnView<'_, '_> {
    fn entity(&mut self, key: &str) -> Result<Option<GraphEntity>, TxnErr> {
        Ok(read_entity(self.db, self.txn, key)?)
    }

    fn new_id(&mut self, prefix: &str) -> Result<String, TxnErr> {
        self.db.alloc_id(self.txn, prefix)
    }
}

fn claim_ordinal(db: &PotDb, txn: &RoTxn<'_>, record_id: &str) -> Result<Option<u32>, StoreError> {
    if !is_key(record_id) {
        return Ok(None);
    }
    db.claim_by_record_id
        .get(txn, record_id)
        .map_err(map_heed_err)
}

fn read_claim(
    db: &PotDb,
    txn: &RoTxn<'_>,
    record_id: &str,
) -> Result<Option<ClaimRow>, StoreError> {
    let Some(ordinal) = claim_ordinal(db, txn, record_id)? else {
        return Ok(None);
    };
    let stored = db.claims.get(txn, &ordinal).map_err(map_heed_err)?;
    stored.map(decode).transpose()
}

fn encode<T: Serialize>(value: &T) -> Result<Vec<u8>, StoreError> {
    serde_json::to_vec(value).map_err(|error| StoreError::Internal(error.to_string()))
}

/// Stores one changed claim and moves it only in the indexes whose key changed.
fn write_claim(db: &PotDb, wtxn: &mut RwTxn<'_>, change: &Change<ClaimRow>) -> Result<(), TxnErr> {
    let (before, after) = (change.before.as_ref(), change.after.as_ref());
    let Some(claim) = after.or(before) else {
        return Ok(());
    };
    let ordinal = match claim_ordinal(db, wtxn, &claim.record_id)? {
        Some(ordinal) => ordinal,
        None => db.alloc_ordinal(wtxn)?,
    };
    match after {
        Some(after) => {
            let bytes = encode(after)?;
            db.claims
                .put(wtxn, &ordinal, &bytes)
                .map_err(TxnErr::from_heed)?;
            db.claim_by_record_id
                .put(wtxn, &after.record_id, &ordinal)
                .map_err(TxnErr::from_heed)?;
        }
        None => {
            db.claims
                .delete(wtxn, &ordinal)
                .map_err(TxnErr::from_heed)?;
            db.claim_by_record_id
                .delete(wtxn, &claim.record_id)
                .map_err(TxnErr::from_heed)?;
        }
    }
    // The few claims that ended or were retired have an index of their own.
    type Key = for<'a> fn(&'a ClaimRow) -> Option<&'a str>;
    let indexes: [(_, Key); 8] = [
        (&db.meta, |_| Some("all_ordinals")),
        (&db.idx_predicate, |one| Some(&one.predicate)),
        (&db.idx_subject, |one| Some(&one.subject_key)),
        (&db.idx_object, |one| Some(&one.object_key)),
        (&db.idx_subgraph, |one| one.subgraph.as_deref()),
        (&db.idx_environment, |one| one.environment.as_deref()),
        (&db.idx_minority, |one| {
            one.interval.end().map(|_| "_invalidated")
        }),
        (&db.idx_minority, |one| one.retired.then_some("_retired")),
    ];
    for (index, key) in indexes {
        let (old, new) = (before.and_then(key), after.and_then(key));
        if old == new {
            continue;
        }
        if let Some(old) = old {
            bitmap_remove(index, wtxn, old, ordinal)?;
        }
        if let Some(new) = new {
            bitmap_insert(index, wtxn, new, ordinal)?;
        }
    }
    Ok(())
}

/// Applies `delta`, moves the revision on and adds the commit to the journal.
/// Returns the new revision and the ID of the commit.
fn commit(
    db: &PotDb,
    wtxn: &mut RwTxn<'_>,
    delta: &Delta,
    provenance: Option<&ProvenanceContext>,
    rollback_supported: bool,
    fingerprint: &str,
) -> Result<(Revision, String), TxnErr> {
    for change in &delta.entities {
        match (&change.before, &change.after) {
            (_, Some(entity)) => {
                let bytes = encode(entity)?;
                db.entities
                    .put(wtxn, entity.key.as_str(), &bytes)
                    .map_err(TxnErr::from_heed)?;
            }
            (Some(entity), None) => {
                db.entities
                    .delete(wtxn, entity.key.as_str())
                    .map_err(TxnErr::from_heed)?;
            }
            (None, None) => {}
        }
    }
    for change in &delta.claims {
        write_claim(db, wtxn, change)?;
    }
    let revision = Revision(db.read_revision(wtxn)?.0 + 1);
    db.write_revision(wtxn, revision)?;

    let mut journal = db.read_journal_state(wtxn)?;
    let receipt = delta.receipt(&journal, provenance, rollback_supported, fingerprint);
    let (receipt_bytes, delta_bytes) = (encode(&receipt)?, encode(delta)?);
    db.commits
        .put(wtxn, &receipt.sequence, &receipt_bytes)
        .map_err(TxnErr::from_heed)?;
    db.commit_deltas
        .put(wtxn, &receipt.sequence, &delta_bytes)
        .map_err(TxnErr::from_heed)?;
    journal.sequence = receipt.sequence;
    journal.head = Some(receipt.commit_id.clone());
    db.write_journal_state(wtxn, &journal)?;
    Ok((revision, receipt.commit_id))
}

// ---------------------------------------------------------------------------
// GraphMutationDoor
// ---------------------------------------------------------------------------

impl GraphMutationDoor for LmdbStore {
    fn current_version(&self, pot_id: &PotId) -> Result<Revision, StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        db.read_txn(|rtxn| db.read_revision(rtxn))
    }

    fn lookup_execution(
        &self,
        pot_id: &PotId,
        mutation_id: &MutationId,
        batch_fingerprint: &Fingerprint,
    ) -> Result<MutationExecutionLookup, StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        db.read_txn(|rtxn| {
            let Some(bytes) = lookup(&db.receipts, rtxn, mutation_id.as_str())? else {
                return Ok(MutationExecutionLookup::NotFound);
            };
            let receipt: MutationReceipt = serde_json::from_slice(bytes)
                .map_err(|e| StoreError::Internal(format!("corrupt receipt: {e}")))?;
            if &receipt.batch_fingerprint == batch_fingerprint {
                Ok(MutationExecutionLookup::Found(receipt))
            } else {
                Ok(MutationExecutionLookup::FingerprintMismatch {
                    expected: receipt.batch_fingerprint,
                    actual: batch_fingerprint.clone(),
                })
            }
        })
    }

    fn compare_and_apply(
        &self,
        pot_id: &PotId,
        expected_version: Revision,
        prepared: &PreparedMutation,
        provenance: Option<&ProvenanceContext>,
    ) -> Result<AppliedMutation, StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        db.write_txn(|wtxn| {
            // Step 1 (GraphWrite.tla): Check receipt BEFORE expected_version CAS.
            if let Some(mid) = &prepared.mutation_id {
                if let Some(bytes) = db
                    .receipts
                    .get(wtxn, mid.as_str())
                    .map_err(TxnErr::from_heed)?
                {
                    let existing: MutationReceipt = serde_json::from_slice(bytes)
                        .map_err(|e| TxnErr::Store(StoreError::Internal(e.to_string())))?;
                    if existing.batch_fingerprint == prepared.batch_fingerprint {
                        return Ok(AppliedMutation {
                            disposition: WriteDisposition::Replayed,
                            revision: existing.revision,
                            result: existing.result,
                        });
                    }
                    return Err(TxnErr::Store(StoreError::MutationExecutionReuse {
                        mutation_id: mid.0.clone(),
                    }));
                }
            }

            // Step 2: Optimistic concurrency version check.
            let current_rev = db.read_revision(wtxn).map_err(TxnErr::Store)?;
            if current_rev != expected_version {
                return Err(TxnErr::Store(StoreError::VersionConflict {
                    expected: expected_version,
                    actual: current_rev,
                }));
            }

            if !prepared.batch.has_work() {
                let result = MutationResult::default();
                if let Some(mid) = &prepared.mutation_id {
                    let rec = MutationReceipt {
                        pot_id: pot_id.clone(),
                        mutation_id: mid.clone(),
                        batch_fingerprint: prepared.batch_fingerprint.clone(),
                        revision: current_rev,
                        result: result.clone(),
                    };
                    let bytes = serde_json::to_vec(&rec)
                        .map_err(|e| TxnErr::Store(StoreError::Internal(e.to_string())))?;
                    db.receipts
                        .put(wtxn, mid.as_str(), &bytes)
                        .map_err(TxnErr::from_heed)?;
                }
                return Ok(AppliedMutation {
                    disposition: WriteDisposition::Applied,
                    revision: current_rev,
                    result,
                });
            }

            let mut view = TxnView { db: &db, txn: wtxn };
            let mutation_id = prepared.mutation_id.as_ref();
            let (delta, mut result) =
                Delta::of_batch(&mut view, pot_id, mutation_id, &prepared.batch)?;
            let fingerprint = prepared.batch_fingerprint.as_str();
            let (next_rev, commit_id) = commit(&db, wtxn, &delta, provenance, true, fingerprint)?;
            result.commit_id = Some(commit_id);
            if let Some(mid) = &prepared.mutation_id {
                let rec = MutationReceipt {
                    pot_id: pot_id.clone(),
                    mutation_id: mid.clone(),
                    batch_fingerprint: prepared.batch_fingerprint.clone(),
                    revision: next_rev,
                    result: result.clone(),
                };
                let bytes = serde_json::to_vec(&rec)
                    .map_err(|e| TxnErr::Store(StoreError::Internal(e.to_string())))?;
                db.receipts
                    .put(wtxn, mid.as_str(), &bytes)
                    .map_err(TxnErr::from_heed)?;
            }

            Ok(AppliedMutation {
                disposition: WriteDisposition::Applied,
                revision: next_rev,
                result,
            })
        })
    }

    fn reset_pot(
        &self,
        pot_id: &PotId,
        mutation_id: Option<&MutationId>,
    ) -> Result<AppliedMutation, StoreError> {
        let reset_fp = Fingerprint::from("reset_pot");
        let db = self.pool.get_or_open(pot_id)?;
        db.write_txn(|wtxn| {
            let jstate = db.read_journal_state(wtxn).map_err(TxnErr::Store)?;
            if let Some(guard) = jstate.resource_guard {
                return Err(TxnErr::Store(StoreError::ResourceGuardActive {
                    operation_id: guard.operation_id,
                }));
            }

            if let Some(mid) = mutation_id {
                if let Some(bytes) = db
                    .receipts
                    .get(wtxn, mid.as_str())
                    .map_err(TxnErr::from_heed)?
                {
                    let existing: MutationReceipt = serde_json::from_slice(bytes)
                        .map_err(|e| TxnErr::Store(StoreError::Internal(e.to_string())))?;
                    if existing.batch_fingerprint == reset_fp {
                        return Ok(AppliedMutation {
                            disposition: WriteDisposition::Replayed,
                            revision: existing.revision,
                            result: existing.result,
                        });
                    }
                    return Err(TxnErr::Store(StoreError::MutationExecutionReuse {
                        mutation_id: mid.0.clone(),
                    }));
                }
            }

            let entities = load_all_entities(&db, wtxn)?.into_values();
            let delta = Delta::removal(entities, load_all_claims(&db, wtxn)?.into_values());
            let (next_rev, commit_id) = commit(&db, wtxn, &delta, None, false, reset_fp.as_str())?;
            let result = MutationResult {
                commit_id: Some(commit_id),
                ..MutationResult::default()
            };
            if let Some(mid) = mutation_id {
                let rec = MutationReceipt {
                    pot_id: pot_id.clone(),
                    mutation_id: mid.clone(),
                    batch_fingerprint: reset_fp.clone(),
                    revision: next_rev,
                    result: result.clone(),
                };
                let bytes = serde_json::to_vec(&rec)
                    .map_err(|e| TxnErr::Store(StoreError::Internal(e.to_string())))?;
                db.receipts
                    .put(wtxn, mid.as_str(), &bytes)
                    .map_err(TxnErr::from_heed)?;
            }

            Ok(AppliedMutation {
                disposition: WriteDisposition::Applied,
                revision: next_rev,
                result,
            })
        })
    }
}

// ---------------------------------------------------------------------------
// ClaimQuery (RoaringBitmap multi-axis intersections + minority-set subtraction)
// ---------------------------------------------------------------------------

impl ClaimQuery for LmdbStore {
    fn find_claims(&self, filter: &ClaimQueryFilter) -> Result<Vec<ClaimRow>, StoreError> {
        let pot = PotId(filter.pot_id.clone());
        let db = self.pool.get_or_open(&pot)?;
        db.read_txn(|rtxn| {
            let rev = db.read_revision(rtxn)?;
            let mut candidates = read_bitmap(&db.meta, rtxn, "all_ordinals")?;
            if candidates.is_empty() {
                return Ok(Vec::new());
            }

            // Subtract rare minority bitmaps first (served from revision-keyed hot cache).
            if !filter.include_retired {
                let retired = db.read_cached_bitmap(
                    rtxn,
                    rev,
                    BitmapBucket::Minority,
                    &db.idx_minority,
                    "_retired",
                )?;
                candidates -= &*retired;
            }
            if filter.active_at.is_none() && !filter.include_invalidated {
                let invalidated = db.read_cached_bitmap(
                    rtxn,
                    rev,
                    BitmapBucket::Minority,
                    &db.idx_minority,
                    "_invalidated",
                )?;
                candidates -= &*invalidated;
            }

            if let Some(sub) = &filter.subgraph {
                let bm = db.read_cached_bitmap(
                    rtxn,
                    rev,
                    BitmapBucket::Subgraph,
                    &db.idx_subgraph,
                    sub,
                )?;
                candidates &= &*bm;
            }
            if let Some(env) = &filter.environment {
                let bm = db.read_cached_bitmap(
                    rtxn,
                    rev,
                    BitmapBucket::Environment,
                    &db.idx_environment,
                    env,
                )?;
                candidates &= &*bm;
            }
            if !filter.predicates.is_empty() {
                let mut union = RoaringBitmap::new();
                for p in &filter.predicates {
                    let bm = db.read_cached_bitmap(
                        rtxn,
                        rev,
                        BitmapBucket::Predicate,
                        &db.idx_predicate,
                        p,
                    )?;
                    union |= &*bm;
                }
                candidates &= union;
            }
            if !filter.subject_keys.is_empty() {
                let mut union = RoaringBitmap::new();
                for s in &filter.subject_keys {
                    let bm = db.read_cached_bitmap(
                        rtxn,
                        rev,
                        BitmapBucket::Subject,
                        &db.idx_subject,
                        s,
                    )?;
                    union |= &*bm;
                }
                candidates &= union;
            }
            if !filter.object_keys.is_empty() {
                let mut union = RoaringBitmap::new();
                for o in &filter.object_keys {
                    let bm =
                        db.read_cached_bitmap(rtxn, rev, BitmapBucket::Object, &db.idx_object, o)?;
                    union |= &*bm;
                }
                candidates &= union;
            }

            let mut out = Vec::with_capacity(candidates.len().min(256) as usize);
            for ord in candidates.iter() {
                if let Some(bytes) = db.claims.get(rtxn, &ord).map_err(map_heed_err)? {
                    let row: ClaimRow = serde_json::from_slice(bytes)
                        .map_err(|e| StoreError::Internal(format!("corrupt claim: {e}")))?;
                    if let Some(at) = filter.active_at {
                        if !filter.include_invalidated && !row.interval.is_active_at(at) {
                            continue;
                        }
                    }
                    out.push(row);
                }
            }
            out.sort_by(|a, b| a.record_id.cmp(&b.record_id));
            if let Some(limit) = filter.limit {
                out.truncate(limit);
            }
            Ok(out)
        })
    }

    fn claims_by_id(
        &self,
        pot_id: &PotId,
        record_ids: &[String],
    ) -> Result<Vec<ClaimRow>, StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        db.read_txn(|rtxn| {
            let found = record_ids.iter().map(|id| read_claim(&db, rtxn, id));
            found.filter_map(Result::transpose).collect()
        })
    }

    fn entity_labels(
        &self,
        pot_id: &PotId,
        keys: &[EntityKey],
    ) -> Result<BTreeMap<EntityKey, Vec<EntityLabel>>, StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        db.read_txn(|rtxn| {
            let mut out = BTreeMap::new();
            for key in keys {
                if let Some(bytes) = lookup(&db.entities, rtxn, key.as_str())? {
                    let ent: GraphEntity = serde_json::from_slice(bytes)
                        .map_err(|e| StoreError::Internal(e.to_string()))?;
                    out.insert(key.clone(), ent.labels);
                }
            }
            Ok(out)
        })
    }

    fn entity_properties_many(
        &self,
        pot_id: &PotId,
        keys: &[EntityKey],
    ) -> Result<BTreeMap<EntityKey, BTreeMap<String, serde_json::Value>>, StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        db.read_txn(|rtxn| {
            let mut out = BTreeMap::new();
            for key in keys {
                if let Some(bytes) = lookup(&db.entities, rtxn, key.as_str())? {
                    let ent: GraphEntity = serde_json::from_slice(bytes)
                        .map_err(|e| StoreError::Internal(e.to_string()))?;
                    out.insert(key.clone(), ent.properties);
                }
            }
            Ok(out)
        })
    }
}

// ---------------------------------------------------------------------------
// GraphInspection (Bounded frontier BFS using RoaringBitmap adjacency indexes)
// ---------------------------------------------------------------------------

fn decode<T: serde::de::DeserializeOwned>(bytes: &[u8]) -> Result<T, StoreError> {
    serde_json::from_slice(bytes).map_err(|e| StoreError::Internal(e.to_string()))
}

fn read_entity(db: &PotDb, rtxn: &RoTxn<'_>, key: &str) -> Result<Option<GraphEntity>, StoreError> {
    let bytes = lookup(&db.entities, rtxn, key)?;
    bytes.map(decode).transpose()
}

fn read_claims(
    db: &PotDb,
    rtxn: &RoTxn<'_>,
    ordinals: &RoaringBitmap,
) -> Result<Vec<ClaimRow>, StoreError> {
    let mut claims = Vec::with_capacity(ordinals.len() as usize);
    for ordinal in ordinals {
        if let Some(bytes) = db.claims.get(rtxn, &ordinal).map_err(map_heed_err)? {
            claims.push(decode(bytes)?);
        }
    }
    Ok(claims)
}

impl GraphInspection for LmdbStore {
    fn neighborhood(&self, pot_id: &PotId, walk: &Walk) -> Result<GraphSlice, StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        db.read_txn(|rtxn| {
            if read_entity(&db, rtxn, &walk.root)?.is_none() {
                return Ok(GraphSlice::default());
            }
            // Claims that were returned before, and those that never are.
            let mut done = read_bitmap(&db.idx_minority, rtxn, "_retired")?;
            let (keys, drawn) = walk.run(|frontier| {
                let mut touching = RoaringBitmap::new();
                for key in frontier {
                    if walk.outward {
                        touching |= read_bitmap(&db.idx_subject, rtxn, key)?;
                    }
                    if walk.inward {
                        touching |= read_bitmap(&db.idx_object, rtxn, key)?;
                    }
                }
                touching -= &done;
                done |= &touching;
                read_claims(&db, rtxn, &touching)
            })?;
            let mut entities = Vec::with_capacity(keys.len());
            for key in &keys {
                entities.extend(read_entity(&db, rtxn, key)?);
            }
            Ok(GraphSlice::new(entities, drawn))
        })
    }

    fn overview(&self, pot_id: &PotId, view: &Overview) -> Result<GraphSlice, StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        db.read_txn(|rtxn| {
            let mut entities: Vec<GraphEntity> = Vec::new();
            let mut cut = false;
            'pages: for last in [false, true] {
                for row in db.entities.iter(rtxn).map_err(map_heed_err)? {
                    let (key, bytes) = row.map_err(map_heed_err)?;
                    if Overview::comes_last(key) != last {
                        continue;
                    }
                    if entities.len() == MAX_NODES {
                        cut = true;
                        break 'pages;
                    }
                    entities.push(decode(bytes)?);
                }
            }
            let retired = read_bitmap(&db.idx_minority, rtxn, "_retired")?;
            let keys: Vec<&str> = entities.iter().map(|one| one.key.as_str()).collect();
            let mut drawn = view.run(&keys, |key| {
                let leaving = read_bitmap(&db.idx_subject, rtxn, key)? - &retired;
                read_claims(&db, rtxn, &leaving)
            })?;
            drawn.truncated |= cut;
            Ok(GraphSlice::new(entities, drawn))
        })
    }

    fn slice(&self, filter: &ClaimQueryFilter) -> Result<GraphSlice, StoreError> {
        let claims = self.find_claims(filter)?;
        let pot = PotId(filter.pot_id.clone());
        let db = self.pool.get_or_open(&pot)?;
        db.read_txn(|rtxn| {
            let mut keys: BTreeSet<&str> = BTreeSet::new();
            for c in &claims {
                keys.insert(&c.subject_key);
                keys.insert(&c.object_key);
            }
            let mut entities = Vec::with_capacity(keys.len());
            for k in keys {
                if let Some(bytes) = db.entities.get(rtxn, k).map_err(map_heed_err)? {
                    let ent: GraphEntity = serde_json::from_slice(bytes)
                        .map_err(|e| StoreError::Internal(e.to_string()))?;
                    entities.push(ent);
                }
            }
            Ok(GraphSlice {
                entities,
                claims,
                truncated: false,
            })
        })
    }

    fn path(
        &self,
        pot_id: &PotId,
        from: &EntityKey,
        to: &EntityKey,
        max_depth: u8,
    ) -> Result<Option<GraphSlice>, StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        db.read_txn(|rtxn| {
            let Some(from_bytes) = lookup(&db.entities, rtxn, from.as_str())? else {
                return Ok(None);
            };
            if lookup(&db.entities, rtxn, to.as_str())?.is_none() {
                return Ok(None);
            }
            if from == to {
                let ent: GraphEntity = serde_json::from_slice(from_bytes)
                    .map_err(|e| StoreError::Internal(e.to_string()))?;
                return Ok(Some(GraphSlice {
                    entities: vec![ent],
                    claims: vec![],
                    truncated: false,
                }));
            }

            let excluded = read_bitmap(&db.idx_minority, rtxn, "_invalidated")?
                | read_bitmap(&db.idx_minority, rtxn, "_retired")?;
            let bound = max_depth.min(4);
            let mut visited: BTreeSet<String> = BTreeSet::new();
            let mut parent: BTreeMap<String, (String, u32)> = BTreeMap::new();
            let mut queue: VecDeque<(String, u8)> = VecDeque::new();
            visited.insert(from.0.clone());
            queue.push_back((from.0.clone(), 0));

            let mut found = false;
            while let Some((curr, d)) = queue.pop_front() {
                if d >= bound {
                    continue;
                }
                let mut incident = read_bitmap(&db.idx_subject, rtxn, &curr)?
                    | read_bitmap(&db.idx_object, rtxn, &curr)?;
                incident -= &excluded;

                for ord in incident.iter() {
                    if let Some(bytes) = db.claims.get(rtxn, &ord).map_err(map_heed_err)? {
                        let row: ClaimRow = serde_json::from_slice(bytes)
                            .map_err(|e| StoreError::Internal(e.to_string()))?;
                        let next_key = if row.subject_key == curr {
                            &row.object_key
                        } else {
                            &row.subject_key
                        };
                        if visited.insert(next_key.clone()) {
                            parent.insert(next_key.clone(), (curr.clone(), ord));
                            if next_key == to.as_str() {
                                found = true;
                                break;
                            }
                            queue.push_back((next_key.clone(), d + 1));
                        }
                    }
                }
                if found {
                    break;
                }
            }

            if !found {
                return Ok(None);
            }

            let mut path_entities = Vec::new();
            let mut path_claims = Vec::new();
            let mut cursor = to.0.clone();
            if let Some(bytes) = db.entities.get(rtxn, &cursor).map_err(map_heed_err)? {
                path_entities.push(
                    serde_json::from_slice(bytes)
                        .map_err(|e| StoreError::Internal(e.to_string()))?,
                );
            }
            while let Some((prev, ord)) = parent.get(&cursor) {
                if let Some(bytes) = db.claims.get(rtxn, ord).map_err(map_heed_err)? {
                    path_claims.push(
                        serde_json::from_slice(bytes)
                            .map_err(|e| StoreError::Internal(e.to_string()))?,
                    );
                }
                if let Some(bytes) = db.entities.get(rtxn, prev).map_err(map_heed_err)? {
                    path_entities.push(
                        serde_json::from_slice(bytes)
                            .map_err(|e| StoreError::Internal(e.to_string()))?,
                    );
                }
                cursor = prev.clone();
            }
            path_entities.reverse();
            path_claims.reverse();
            Ok(Some(GraphSlice {
                entities: path_entities,
                claims: path_claims,
                truncated: false,
            }))
        })
    }
}

// ---------------------------------------------------------------------------
// GraphAnalytics (Bitmap cardinality counts)
// ---------------------------------------------------------------------------

impl GraphAnalytics for LmdbStore {
    fn claim_summary(&self, pot_id: &PotId) -> Result<ClaimSummary, StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        db.read_txn(|rtxn| {
            let claims = db.claims.iter(rtxn).map_err(map_heed_err)?;
            ClaimSummary::of(claims.map(|item| {
                let (ordinal, bytes) = item.map_err(map_heed_err)?;
                serde_json::from_slice(bytes)
                    .map_err(|e| StoreError::Internal(format!("corrupt claim {ordinal}: {e}")))
            }))
        })
    }

    fn counts(&self, pot_id: &PotId) -> Result<GraphCounts, StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        db.read_txn(|rtxn| {
            let mut by_label: BTreeMap<String, usize> = BTreeMap::new();
            let mut entity_count = 0usize;
            for item in db.entities.iter(rtxn).map_err(map_heed_err)? {
                let (_, bytes) = item.map_err(map_heed_err)?;
                let ent: GraphEntity = serde_json::from_slice(bytes)
                    .map_err(|e| StoreError::Internal(e.to_string()))?;
                entity_count += 1;
                for lbl in ent.labels {
                    *by_label.entry(lbl.spec().name.to_string()).or_insert(0) += 1;
                }
            }

            let all = read_bitmap(&db.meta, rtxn, "all_ordinals")?;
            let inactive = read_bitmap(&db.idx_minority, rtxn, "_invalidated")?
                | read_bitmap(&db.idx_minority, rtxn, "_retired")?;
            let active = (&all - &inactive).len() as usize;

            let mut by_pred: BTreeMap<String, usize> = BTreeMap::new();
            for item in db.idx_predicate.iter(rtxn).map_err(map_heed_err)? {
                let (pred, bytes) = item.map_err(map_heed_err)?;
                let bm = RoaringBitmap::deserialize_from(bytes)
                    .map_err(|e| StoreError::Internal(e.to_string()))?;
                by_pred.insert(pred.to_string(), bm.len() as usize);
            }

            Ok(GraphCounts {
                entity_count,
                active_claim_count: active,
                total_claim_count: all.len() as usize,
                entities_by_label: by_label,
                claims_by_predicate: by_pred,
            })
        })
    }

    fn freshness(&self, pot_id: &PotId) -> Result<GraphFreshness, StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        db.read_txn(|rtxn| {
            let revision = db.read_revision(rtxn)?;
            let mut oldest: Option<UtcMicros> = None;
            let mut newest: Option<UtcMicros> = None;
            let mut newest_obs: Option<UtcMicros> = None;
            for item in db.claims.iter(rtxn).map_err(map_heed_err)? {
                let (_, bytes) = item.map_err(map_heed_err)?;
                let c: ClaimRow = serde_json::from_slice(bytes)
                    .map_err(|e| StoreError::Internal(e.to_string()))?;
                if !c.retired && c.interval.end().is_none() {
                    if let Some(v) = c.interval.valid_at {
                        oldest = Some(oldest.map_or(v, |o| o.min(v)));
                        newest = Some(newest.map_or(v, |n| n.max(v)));
                    }
                }
                if let Some(obs) = c.observed_at {
                    newest_obs = Some(newest_obs.map_or(obs, |n| n.max(obs)));
                }
            }
            Ok(GraphFreshness {
                revision,
                oldest_active_claim: oldest,
                newest_active_claim: newest,
                newest_observed_at: newest_obs,
            })
        })
    }
}

// ---------------------------------------------------------------------------
// GraphSnapshot
// ---------------------------------------------------------------------------

fn maps_to_snapshot_parts(
    entities_map: &BTreeMap<String, GraphEntity>,
    claims_map: &BTreeMap<String, ClaimRow>,
) -> (Vec<SnapshotEntity>, Vec<SnapshotClaim>) {
    let mut entities: Vec<SnapshotEntity> = entities_map
        .values()
        .map(|e| {
            let mut props = e.properties.clone();
            props.insert(
                "record_id".into(),
                serde_json::Value::String(e.record_id.clone()),
            );
            let mut labels: Vec<String> =
                e.labels.iter().map(|l| l.spec().name.to_string()).collect();
            labels.sort();
            SnapshotEntity {
                key: e.key.0.clone(),
                labels,
                properties: props,
            }
        })
        .collect();
    entities.sort_by(|a, b| a.key.cmp(&b.key));

    let mut claims: Vec<SnapshotClaim> = claims_map
        .values()
        .filter(|c| !c.retired)
        .map(|c| SnapshotClaim {
            record_id: Some(c.record_id.clone()),
            claim_key: c.claim_key.clone(),
            predicate: c.predicate.clone(),
            subject_key: c.subject_key.clone(),
            object_key: c.object_key.clone(),
            source_system: c.source_system.clone(),
            source_ref: c.source_ref.clone(),
            fact: c.fact.clone(),
            subgraph: c.subgraph.clone(),
            truth: c.truth.map(|t| t.as_str().to_string()),
            description: c.description.clone(),
            environment: c.environment.clone(),
            mutation_id: c.mutation_id.clone(),
            graph_contract_version: None,
            ontology_version: None,
            valid_at: c.interval.valid_at.map(UtcMicros::to_iso8601),
            invalid_at: c.interval.invalid_at.map(UtcMicros::to_iso8601),
            observed_at: c.observed_at.map(UtcMicros::to_iso8601),
            valid_until: c.interval.valid_until.map(UtcMicros::to_iso8601),
            confidence: c.confidence,
            evidence_strength: c.evidence_strength.as_str().to_string(),
            source_refs: c.source_refs.clone(),
            evidence: c.evidence.clone(),
            fact_embedding: c.fact_embedding.clone(),
            properties: c.properties.clone(),
        })
        .collect();
    claims.sort_by(|a, b| {
        a.snapshot_identity()
            .unwrap_or_default()
            .cmp(&b.snapshot_identity().unwrap_or_default())
    });
    (entities, claims)
}

impl GraphSnapshot for LmdbStore {
    fn export_snapshot(&self, pot_id: &PotId) -> Result<SnapshotV2, StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        db.read_txn(|rtxn| {
            let entities_map = load_all_entities(&db, rtxn)?;
            let claims_map = load_all_claims(&db, rtxn)?;
            let (entities, claims) = maps_to_snapshot_parts(&entities_map, &claims_map);
            Ok(SnapshotV2 {
                format_version: SNAPSHOT_FORMAT_VERSION.to_string(),
                pot_id: pot_id.0.clone(),
                entities,
                claims,
            })
        })
    }

    fn import_snapshot(
        &self,
        pot_id: &PotId,
        snapshot: &SnapshotV2,
        expected_version: Revision,
    ) -> Result<AppliedMutation, StoreError> {
        let raw =
            serde_json::to_value(snapshot).map_err(|e| StoreError::Snapshot(e.to_string()))?;
        let normalized = normalize_snapshot_v2(&raw, pot_id.as_str())
            .map_err(|e| StoreError::Snapshot(e.to_string()))?;

        let db = self.pool.get_or_open(pot_id)?;
        db.write_txn(|wtxn| {
            let current_rev = db.read_revision(wtxn).map_err(TxnErr::Store)?;
            if current_rev != expected_version {
                return Err(TxnErr::Store(StoreError::VersionConflict {
                    expected: expected_version,
                    actual: current_rev,
                }));
            }

            let (existing_entities, existing_claims) = maps_to_snapshot_parts(
                &load_all_entities(&db, wtxn)?,
                &load_all_claims(&db, wtxn)?,
            );
            validate_snapshot_merge(&existing_entities, &existing_claims, &normalized)
                .map_err(|e| TxnErr::Store(StoreError::Snapshot(e.to_string())))?;
            let mut view = TxnView { db: &db, txn: wtxn };
            let (delta, mut result) = Delta::of_snapshot(&mut view, pot_id, &normalized)?;
            let (revision, commit_id) = commit(&db, wtxn, &delta, None, true, "snapshot-import")?;
            result.commit_id = Some(commit_id);
            Ok(AppliedMutation {
                disposition: WriteDisposition::Applied,
                revision,
                result,
            })
        })
    }
}

// ---------------------------------------------------------------------------
// GraphJournal
// ---------------------------------------------------------------------------

/// The commit with this ID. The ID ends in the sequence number of the commit.
fn find_commit(
    db: &PotDb,
    txn: &RoTxn<'_>,
    commit_id: &str,
) -> Result<Option<CommitReceipt>, StoreError> {
    let sequence = commit_id.rsplit('-').next();
    let Some(sequence) = sequence.and_then(|text| text.parse().ok()) else {
        return Ok(None);
    };
    let stored = db.commits.get(txn, &sequence).map_err(map_heed_err)?;
    let commit: Option<CommitReceipt> = stored.map(decode).transpose()?;
    Ok(commit.filter(|commit| commit.commit_id == commit_id))
}

/// What a restore changes, and the commits that it undoes.
fn restore_delta(
    db: &PotDb,
    wtxn: &mut RwTxn<'_>,
    head: &str,
    target: &CommitReceipt,
    mode: RestoreMode,
) -> Result<(Delta, Vec<String>), TxnErr> {
    let selected = match mode {
        RestoreMode::Revert if target.commit_id != head => {
            return Err(TxnErr::Store(StoreError::Journal(
                "revert currently requires HEAD commit; use rollback for ancestors".into(),
            )));
        }
        RestoreMode::Revert => target.sequence..=target.sequence,
        RestoreMode::Rollback => target.sequence + 1..=u64::MAX,
    };
    let mut commit_ids = Vec::new();
    for item in db
        .commits
        .range(wtxn, &selected)
        .map_err(TxnErr::from_heed)?
    {
        let (_, bytes) = item.map_err(TxnErr::from_heed)?;
        let commit: CommitReceipt = decode(bytes)?;
        if !commit.can_undo() {
            return Err(TxnErr::Store(StoreError::Journal(format!(
                "non-revertible barrier: {}",
                commit.commit_id
            ))));
        }
        commit_ids.push(commit.commit_id);
    }
    let mut undone: Vec<Delta> = Vec::with_capacity(commit_ids.len());
    for item in db
        .commit_deltas
        .range(wtxn, &selected)
        .map_err(TxnErr::from_heed)?
    {
        let (_, bytes) = item.map_err(TxnErr::from_heed)?;
        undone.push(decode(bytes)?);
    }
    let mut view = TxnView { db, txn: wtxn };
    Ok((Delta::undoing(&mut view, &undone)?, commit_ids))
}

impl GraphJournal for LmdbStore {
    fn journal_status(
        &self,
        pot_id: &PotId,
    ) -> Result<potpie_core::journal::JournalState, StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        db.read_txn(|rtxn| db.read_journal_state(rtxn))
    }

    fn set_rollback_enabled(&self, pot_id: &PotId, enabled: bool) -> Result<(), StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        db.write_txn(|wtxn| {
            let mut jstate = db.read_journal_state(wtxn).map_err(TxnErr::Store)?;
            jstate.rollback_enabled = enabled;
            db.write_journal_state(wtxn, &jstate)
        })
    }

    fn set_resource_guard(
        &self,
        pot_id: &PotId,
        guard: Option<ResourceGuard>,
    ) -> Result<(), StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        db.write_txn(|wtxn| {
            let mut jstate = db.read_journal_state(wtxn).map_err(TxnErr::Store)?;
            jstate.resource_guard = guard.clone();
            db.write_journal_state(wtxn, &jstate)
        })
    }

    fn list_commits(&self, pot_id: &PotId, limit: usize) -> Result<Vec<CommitSummary>, StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        db.read_txn(|rtxn| {
            let mut summaries = Vec::new();
            let newest = db.commits.rev_iter(rtxn).map_err(map_heed_err)?;
            for item in newest.take(limit) {
                let (_, bytes) = item.map_err(map_heed_err)?;
                let commit: CommitReceipt = decode(bytes)?;
                summaries.push(CommitSummary {
                    commit_id: commit.commit_id,
                    sequence: commit.sequence,
                    parent_commit_id: commit.parent_commit_id,
                    committed_at: commit.committed_at,
                    actor: commit.actor,
                    message: commit.message,
                    origin: commit.origin,
                    rollback_supported: commit.rollback_supported,
                });
            }
            Ok(summaries)
        })
    }

    fn get_commit(
        &self,
        pot_id: &PotId,
        commit_id: &str,
    ) -> Result<Option<CommitDetail>, StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        db.read_txn(|rtxn| {
            let found = find_commit(&db, rtxn, commit_id)?;
            Ok(found.map(|receipt| CommitDetail { receipt }))
        })
    }

    fn create_restore_preview(
        &self,
        pot_id: &PotId,
        target_commit_id: &str,
        mode: RestoreMode,
    ) -> Result<StoredRollbackPreview, StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        db.write_txn(|wtxn| {
            let jstate = db.read_journal_state(wtxn).map_err(TxnErr::Store)?;
            if !jstate.rollback_enabled {
                return Err(TxnErr::Store(StoreError::RollbackDisabled {
                    pot_id: pot_id.0.clone(),
                }));
            }
            if let Some(guard) = jstate.resource_guard {
                return Err(TxnErr::Store(StoreError::ResourceGuardActive {
                    operation_id: guard.operation_id,
                }));
            }
            let expected_head = jstate
                .head
                .clone()
                .ok_or_else(|| TxnErr::Store(StoreError::NotFound("journal has no head".into())))?;

            let target = find_commit(&db, wtxn, target_commit_id)?
                .ok_or_else(|| StoreError::NotFound(format!("commit {target_commit_id}")))?;
            let (delta, selected_ids) = restore_delta(&db, wtxn, &expected_head, &target, mode)?;
            let plan = RestorePlan::new(
                pot_id.0.clone(),
                jstate.generation.clone(),
                jstate.resource_generation,
                expected_head.clone(),
                delta.patches(pot_id),
                selected_ids,
                AccessLevel::Write,
                mode,
                target_commit_id.to_string(),
                jstate.limits,
            )
            .map_err(|e| TxnErr::Store(StoreError::Journal(e.to_string())))?;

            let preview_id = db.alloc_id(wtxn, "preview")?;
            let meta = StoredPreviewMeta {
                preview_id: preview_id.clone(),
                expected_head,
                mode,
                target_commit_id: target_commit_id.to_string(),
                inverse_hash: plan.inverse_hash.clone(),
                journal_generation: jstate.generation,
                resource_generation: jstate.resource_generation,
            };
            let meta_bytes = serde_json::to_vec(&meta)
                .map_err(|e| TxnErr::Store(StoreError::Journal(e.to_string())))?;
            db.previews
                .put(wtxn, &preview_id, &meta_bytes)
                .map_err(TxnErr::from_heed)?;

            Ok(StoredRollbackPreview { preview_id, plan })
        })
    }

    fn apply_restore_preview(
        &self,
        pot_id: &PotId,
        preview_id: &str,
    ) -> Result<AppliedMutation, StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        db.write_txn(|wtxn| {
            let jstate = db.read_journal_state(wtxn).map_err(TxnErr::Store)?;
            if !jstate.rollback_enabled {
                return Err(TxnErr::Store(StoreError::RollbackDisabled {
                    pot_id: pot_id.0.clone(),
                }));
            }
            if let Some(guard) = jstate.resource_guard {
                return Err(TxnErr::Store(StoreError::ResourceGuardActive {
                    operation_id: guard.operation_id,
                }));
            }
            let bytes = db
                .previews
                .get(wtxn, preview_id)
                .map_err(TxnErr::from_heed)?
                .ok_or_else(|| {
                    TxnErr::Store(StoreError::NotFound(format!("preview {preview_id}")))
                })?;
            let meta: StoredPreviewMeta = serde_json::from_slice(bytes)
                .map_err(|e| TxnErr::Store(StoreError::Journal(e.to_string())))?;

            // JournalRestore.tla: RestoreMatchesHeadAndHash
            if jstate.head.as_deref() != Some(meta.expected_head.as_str())
                || jstate.generation != meta.journal_generation
                || jstate.resource_generation != meta.resource_generation
            {
                return Err(TxnErr::Store(StoreError::PreviewStale {
                    preview_id: preview_id.to_string(),
                }));
            }

            let stale = || StoreError::PreviewStale {
                preview_id: preview_id.to_string(),
            };
            let target = find_commit(&db, wtxn, &meta.target_commit_id)?.ok_or_else(stale)?;
            // The restore is worked out again and has to be the one shown.
            let (delta, selected_ids) =
                restore_delta(&db, wtxn, &meta.expected_head, &target, meta.mode)?;
            let recomputed = RestorePlan::new(
                pot_id.0.clone(),
                jstate.generation.clone(),
                jstate.resource_generation,
                meta.expected_head.clone(),
                delta.patches(pot_id),
                selected_ids,
                AccessLevel::Write,
                meta.mode,
                meta.target_commit_id.clone(),
                jstate.limits,
            )
            .map_err(|e| TxnErr::Store(StoreError::Journal(e.to_string())))?;

            if recomputed.inverse_hash != meta.inverse_hash {
                return Err(stale().into());
            }
            let (revision, commit_id) =
                commit(&db, wtxn, &delta, None, true, &recomputed.inverse_hash)?;
            Ok(AppliedMutation {
                disposition: WriteDisposition::Applied,
                revision,
                result: MutationResult {
                    entities_written: delta.entities.len(),
                    claims_written: delta.claims.len(),
                    claims_closed: 0,
                    commit_id: Some(commit_id),
                },
            })
        })
    }
}

// ---------------------------------------------------------------------------
// PlanStore (Per-pot co-located, IdempotencyKeyV2.tla atomic reservation)
// ---------------------------------------------------------------------------

impl PlanStore for LmdbStore {
    fn get(&self, pot_id: &PotId, plan_id: &PlanId) -> Result<Option<PlanRecord>, StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        db.read_txn(|rtxn| match lookup(&db.plans, rtxn, plan_id.as_str())? {
            Some(bytes) => serde_json::from_slice(bytes)
                .map(Some)
                .map_err(|e| StoreError::Internal(format!("corrupt plan: {e}"))),
            None => Ok(None),
        })
    }

    fn list(&self, pot_id: &PotId) -> Result<Vec<PlanRecord>, StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        db.read_txn(|rtxn| {
            let mut out = Vec::new();
            for item in db.plans.iter(rtxn).map_err(map_heed_err)? {
                let (_, bytes) = item.map_err(map_heed_err)?;
                let rec: PlanRecord = serde_json::from_slice(bytes)
                    .map_err(|e| StoreError::Internal(format!("corrupt plan: {e}")))?;
                out.push(rec);
            }
            Ok(out)
        })
    }

    fn save(&self, record: &PlanRecord) -> Result<(), StoreError> {
        let db = self.pool.get_or_open(&record.pot_id)?;
        db.write_txn(|wtxn| {
            let bytes = serde_json::to_vec(record)
                .map_err(|e| TxnErr::Store(StoreError::Internal(e.to_string())))?;
            db.plans
                .put(wtxn, record.plan_id.as_str(), &bytes)
                .map_err(TxnErr::from_heed)
        })
    }

    fn compare_and_set(
        &self,
        expected: &PlanRecord,
        replacement: &PlanRecord,
    ) -> Result<bool, StoreError> {
        let db = self.pool.get_or_open(&expected.pot_id)?;
        db.write_txn(|wtxn| {
            let Some(bytes) = db
                .plans
                .get(wtxn, expected.plan_id.as_str())
                .map_err(TxnErr::from_heed)?
            else {
                return Ok(false);
            };
            let current: PlanRecord = serde_json::from_slice(bytes)
                .map_err(|e| TxnErr::Store(StoreError::Internal(e.to_string())))?;
            if &current != expected {
                return Ok(false);
            }
            let next_bytes = serde_json::to_vec(replacement)
                .map_err(|e| TxnErr::Store(StoreError::Internal(e.to_string())))?;
            db.plans
                .put(wtxn, replacement.plan_id.as_str(), &next_bytes)
                .map_err(TxnErr::from_heed)?;
            Ok(true)
        })
    }

    fn get_reservation(
        &self,
        pot_id: &PotId,
        idempotency_key: &str,
    ) -> Result<Option<PlanRecord>, StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        db.read_txn(|rtxn| {
            let Some(owner_plan_id) = db
                .plan_reservations
                .get(rtxn, idempotency_key)
                .map_err(map_heed_err)?
            else {
                return Ok(None);
            };
            let Some(bytes) = db.plans.get(rtxn, owner_plan_id).map_err(map_heed_err)? else {
                return Ok(None);
            };
            let rec: PlanRecord = serde_json::from_slice(bytes)
                .map_err(|e| StoreError::Internal(format!("corrupt plan: {e}")))?;
            Ok(Some(rec))
        })
    }

    fn reserve_idempotency(
        &self,
        record: &PlanRecord,
        idempotency_key: &str,
        request_fingerprint: &Fingerprint,
        retire_failed_owner: bool,
    ) -> Result<ReserveOutcome, StoreError> {
        let db = self.pool.get_or_open(&record.pot_id)?;
        db.write_txn(|wtxn| {
            if let Some(owner_plan_id) = db
                .plan_reservations
                .get(wtxn, idempotency_key)
                .map_err(TxnErr::from_heed)?
                .map(str::to_string)
            {
                if let Some(bytes) = db
                    .plans
                    .get(wtxn, &owner_plan_id)
                    .map_err(TxnErr::from_heed)?
                {
                    let owner: PlanRecord = serde_json::from_slice(bytes)
                        .map_err(|e| TxnErr::Store(StoreError::Internal(e.to_string())))?;
                    if owner.request_fingerprint != *request_fingerprint {
                        return Err(TxnErr::Store(StoreError::IdempotencyConflict {
                            key: idempotency_key.to_string(),
                        }));
                    }
                    if retire_failed_owner
                        && owner.status.is_retirable_failure()
                        && owner.committed_revision.is_none()
                    {
                        let mut demoted = owner;
                        demoted.reserves_idempotency = false;
                        let demoted_bytes = serde_json::to_vec(&demoted)
                            .map_err(|e| TxnErr::Store(StoreError::Internal(e.to_string())))?;
                        db.plans
                            .put(wtxn, &owner_plan_id, &demoted_bytes)
                            .map_err(TxnErr::from_heed)?;
                    } else {
                        return Ok(ReserveOutcome::ExistingOwner(owner));
                    }
                }
            }

            let mut new_owner = record.clone();
            new_owner.idempotency_key = Some(idempotency_key.to_string());
            new_owner.request_fingerprint = request_fingerprint.clone();
            new_owner.reserves_idempotency = true;
            let bytes = serde_json::to_vec(&new_owner)
                .map_err(|e| TxnErr::Store(StoreError::Internal(e.to_string())))?;
            db.plans
                .put(wtxn, new_owner.plan_id.as_str(), &bytes)
                .map_err(TxnErr::from_heed)?;
            db.plan_reservations
                .put(wtxn, idempotency_key, new_owner.plan_id.as_str())
                .map_err(TxnErr::from_heed)?;
            Ok(ReserveOutcome::Reserved(new_owner))
        })
    }
}

// ---------------------------------------------------------------------------
// InboxStore (co-located per-pot LMDB named database `inbox`)
// ---------------------------------------------------------------------------

fn read_inbox_item(
    db: &PotDb,
    txn: &RoTxn<'_>,
    item_id: &str,
) -> Result<Option<InboxItem>, StoreError> {
    lookup(&db.inbox, txn, item_id)?
        .map(decode_inbox_item)
        .transpose()
}

fn decode_inbox_item(bytes: &[u8]) -> Result<InboxItem, StoreError> {
    serde_json::from_slice(bytes)
        .map_err(|e| StoreError::Internal(format!("corrupt inbox item: {e}")))
}

fn write_inbox_item(db: &PotDb, txn: &mut RwTxn<'_>, item: &InboxItem) -> Result<(), TxnErr> {
    let bytes = serde_json::to_vec(item).map_err(|e| StoreError::Internal(e.to_string()))?;
    db.inbox
        .put(txn, &item.item_id, &bytes)
        .map_err(TxnErr::from_heed)
}

impl InboxStore for LmdbStore {
    fn add_inbox_item(&self, item: &InboxItem) -> Result<(), StoreError> {
        let db = self.pool.get_or_open(&item.pot_id)?;
        db.write_txn(|wtxn| {
            if read_inbox_item(&db, wtxn, &item.item_id)?.is_some() {
                return Err(TxnErr::Store(StoreError::Validation(format!(
                    "inbox item '{}' already exists",
                    item.item_id
                ))));
            }
            write_inbox_item(&db, wtxn, item)
        })
    }

    fn get_inbox_item(
        &self,
        pot_id: &PotId,
        item_id: &str,
    ) -> Result<Option<InboxItem>, StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        db.read_txn(|rtxn| read_inbox_item(&db, rtxn, item_id))
    }

    fn list_inbox_items(
        &self,
        pot_id: &PotId,
        filter: &InboxFilter,
        limit: usize,
    ) -> Result<Vec<InboxItem>, StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        let mut found = Vec::new();
        db.read_txn(|rtxn| {
            for entry in db.inbox.iter(rtxn).map_err(map_heed_err)? {
                let item = decode_inbox_item(entry.map_err(map_heed_err)?.1)?;
                if filter.matches(&item) {
                    found.push(item);
                }
            }
            Ok(())
        })?;
        Ok(InboxFilter::newest(found, limit))
    }

    fn change_inbox_item(
        &self,
        pot_id: &PotId,
        item_id: &str,
        change: &InboxChange,
    ) -> Result<Option<(InboxItem, Option<InboxRefusal>)>, StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        db.write_txn(|wtxn| {
            let Some(mut item) = read_inbox_item(&db, wtxn, item_id)? else {
                return Ok(None);
            };
            let refusal = item.apply(change);
            if refusal.is_none() {
                write_inbox_item(&db, wtxn, &item)?;
            }
            Ok(Some((item, refusal)))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use potpie_core::mutations::{EdgeUpsert, EntityUpsert, MutationBatch};
    use potpie_store_api::{conformance, ResourceIndex, ResourceStore, VectorIndex};
    use potpie_store_memory::{HashEmbedder, MemoryGraphStore};
    use proptest::prelude::*;
    use tempfile::TempDir;

    fn temp_store() -> (TempDir, LmdbStore) {
        let dir = TempDir::new().unwrap();
        let store = LmdbStore::open(dir.path(), LocalStoreOptions::default()).unwrap();
        (dir, store)
    }

    #[test]
    fn lmdb_passes_mutation_door_conformance() {
        let (_dir, store) = temp_store();
        conformance::verify_mutation_door_contract(&store);
        conformance::verify_settled_write_contract(&store);
    }

    #[test]
    fn lmdb_passes_plan_store_idempotency_v2_conformance() {
        let (_dir, store) = temp_store();
        conformance::verify_plan_store_idempotency_v2(&store);
    }

    #[test]
    fn lmdb_inspection_passes_conformance() {
        let dir = TempDir::new().unwrap();
        let store = LmdbStore::open(dir.path(), LocalStoreOptions::default()).unwrap();
        conformance::verify_inspection_contract(&store);
    }

    #[test]
    fn lmdb_inbox_store_passes_conformance_and_reopen() {
        let dir = TempDir::new().unwrap();
        {
            let store = LmdbStore::open(dir.path(), LocalStoreOptions::default()).unwrap();
            conformance::verify_inbox_store_contract(&store);
        }
        // Reopen LMDB and confirm persisted terminal inbox items survive.
        let reopened = LmdbStore::open(dir.path(), LocalStoreOptions::default()).unwrap();
        let pot = PotId::from("pot-inbox");
        let item = reopened.get_inbox_item(&pot, "inb-1").unwrap().unwrap();
        assert_eq!(item.status, potpie_store_api::InboxStatus::Applied);
        assert_eq!(item.linked_plan_id.as_deref(), Some("plan-99"));
    }

    #[test]
    fn sqlite_resource_store_passes_conformance_and_reopen() {
        let dir = TempDir::new().unwrap();
        let embedder = HashEmbedder::new(64);
        {
            let store =
                SqliteResourceStore::open(dir.path(), LocalStoreOptions::default()).unwrap();
            conformance::verify_resource_store_and_index_contract(&store, &embedder);

            // Re-import a document to verify reopen persistence.
            store
                .import_resource(
                    potpie_store_api::ResourceDocument {
                        pot_id: PotId::from("pot-persist"),
                        slug: "runbook-auth".to_string(),
                        title: "Auth Token Runbook".to_string(),
                        source_kind: "markdown".to_string(),
                        source_ref: None,
                        imported_at: UtcMicros::from_secs(1_700_000_000),
                        chunks: vec![potpie_store_api::ResourceChunk {
                            chunk_id: "c-1".to_string(),
                            heading: Some("Rotation".to_string()),
                            body: "Rotate SIGNING_KEY_PRIMARY every 30 days.".to_string(),
                            ordinal: 0,
                        }],
                    },
                    Some(&embedder),
                )
                .unwrap();
        }

        let reopened = SqliteResourceStore::open(dir.path(), LocalStoreOptions::default()).unwrap();
        let hits = reopened
            .search_resources(
                &PotId::from("pot-persist"),
                "SIGNING_KEY_PRIMARY",
                Some(&embedder),
                5,
            )
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].doc_slug, "runbook-auth");

        // Different embedder is refused with EmbedderMismatch until explicit rebuild.
        let wrong_embedder = HashEmbedder::new(128);
        let err = reopened
            .search_resources(
                &PotId::from("pot-persist"),
                "rotation",
                Some(&wrong_embedder),
                5,
            )
            .unwrap_err();
        assert!(matches!(err, StoreError::EmbedderMismatch { .. }));

        // Explicit rebuild binds the new embedder and succeeds.
        let rebuilt = reopened
            .rebuild_resource_index(&PotId::from("pot-persist"), Some(&wrong_embedder))
            .unwrap();
        assert_eq!(rebuilt.indexed_windows, 1);
        assert_eq!(rebuilt.embedder_id.as_deref(), Some("hash:v1:128"));
    }

    #[test]
    fn sq8_disk_vector_index_passes_conformance_reopen_and_streaming_parity() {
        let dir = TempDir::new().unwrap();
        let pot = PotId::from("pot-vec-disk");
        let dims = 64usize;
        let count = 400u32;

        // 1. Run standard conformance on disk-backed index.
        {
            let idx = Sq8VectorIndex::open(dir.path(), LocalStoreOptions::default()).unwrap();
            conformance::verify_vector_index_contract(&idx);

            idx.check_or_bind_embedder(&pot, "test:64", dims).unwrap();
            for id in 0..count {
                let mut v = vec![0.0_f32; dims];
                for (d, slot) in v.iter_mut().enumerate() {
                    let seed = (id as f32 * 0.37) + (d as f32 * 0.13);
                    *slot = seed.sin() + (seed * 1.7).cos() * 0.5;
                }
                idx.upsert(&pot, id, &v).unwrap();
            }
        }

        // 2. Reopen in mmap mode (`memory_budget_mb: None`).
        let mut query = vec![0.0_f32; dims];
        for (d, slot) in query.iter_mut().enumerate() {
            *slot = ((d as f32) * 0.21).cos();
        }
        let mut all_ids = RoaringBitmap::new();
        all_ids.insert_range(0..count);

        let mmap_idx = Sq8VectorIndex::open(dir.path(), LocalStoreOptions::default()).unwrap();
        assert_eq!(
            mmap_idx.bound_embedder(&pot).unwrap(),
            Some(("test:64".to_string(), dims))
        );
        assert!(matches!(
            mmap_idx.check_or_bind_embedder(&pot, "other:64", dims),
            Err(StoreError::EmbedderMismatch { .. })
        ));
        let mmap_hits = mmap_idx
            .search_filtered(&pot, &query, &all_ids, 20)
            .unwrap();
        assert!(!mmap_idx.last_scan_used_streaming(&pot));
        assert_eq!(mmap_hits.len(), 20);

        // 3. Reopen with `memory_budget_mb: Some(0)` to force 4 MiB streaming `pread` scan.
        let stream_opts = LocalStoreOptions {
            memory_budget_mb: Some(0),
            ..LocalStoreOptions::default()
        };
        let stream_idx = Sq8VectorIndex::open(dir.path(), stream_opts).unwrap();
        let stream_hits = stream_idx
            .search_filtered(&pot, &query, &all_ids, 20)
            .unwrap();
        assert!(stream_idx.last_scan_used_streaming(&pot));
        assert_eq!(mmap_hits, stream_hits);
    }

    #[test]
    fn lmdb_passes_snapshot_and_query_conformance() {
        let (_dir, store) = temp_store();
        conformance::verify_snapshot_and_query_contract(&store);
    }

    #[test]
    fn lmdb_passes_journal_restore_conformance() {
        let (_dir, store) = temp_store();
        conformance::verify_journal_restore_contract(&store);
    }

    #[test]
    fn sq8_vector_index_passes_conformance() {
        let idx = Sq8VectorIndex::new();
        conformance::verify_vector_index_contract(&idx);
    }

    #[test]
    fn persistence_survives_full_drop_and_reopen() {
        let dir = TempDir::new().unwrap();
        let pot = PotId::from("pot-persist");
        let t1 = UtcMicros::from_secs(1_700_000_000);

        let batch = MutationBatch {
            entity_upserts: vec![
                EntityUpsert {
                    entity_key: "service:auth".into(),
                    labels: vec![EntityLabel::Service],
                    properties: BTreeMap::new(),
                },
                EntityUpsert {
                    entity_key: "team:security".into(),
                    labels: vec![EntityLabel::Team],
                    properties: BTreeMap::new(),
                },
            ],
            edge_upserts: vec![EdgeUpsert {
                edge_type: "OWNED_BY".into(),
                from_entity_key: "service:auth".into(),
                to_entity_key: "team:security".into(),
                properties: BTreeMap::from([
                    (
                        "claim_key".into(),
                        serde_json::json!("claim:pot-persist:code_topology:service:auth:OWNED_BY:team:security:s1"),
                    ),
                    ("subgraph".into(), serde_json::json!("code_topology")),
                    ("truth".into(), serde_json::json!("authoritative_fact")),
                    ("evidence_strength".into(), serde_json::json!("deterministic")),
                    ("valid_at".into(), serde_json::json!(t1.to_iso8601())),
                ]),
            }],
            invalidations: vec![],
            claim_resolutions: vec![],
        };
        let prepared = PreparedMutation::from_batch(Some(MutationId::from("m-persist")), batch);

        {
            let store = LmdbStore::open(dir.path(), LocalStoreOptions::default()).unwrap();
            let applied = store
                .compare_and_apply(&pot, Revision(0), &prepared, None)
                .unwrap();
            assert_eq!(applied.revision, Revision(1));
        } // Drop entire LmdbStore + close LMDB env

        let reopened = LmdbStore::open(dir.path(), LocalStoreOptions::default()).unwrap();
        assert_eq!(reopened.current_version(&pot).unwrap(), Revision(1));
        assert_eq!(reopened.counts(&pot).unwrap().entity_count, 2);
        assert_eq!(reopened.counts(&pot).unwrap().active_claim_count, 1);

        // Receipt survived reopen -> replay succeeds even with stale Revision(0).
        let replay = reopened
            .compare_and_apply(&pot, Revision(0), &prepared, None)
            .unwrap();
        assert_eq!(replay.disposition, WriteDisposition::Replayed);
        assert_eq!(replay.revision, Revision(1));
    }

    #[test]
    fn lru_eviction_and_bulk_sync_across_many_pots() {
        let dir = TempDir::new().unwrap();
        let store = LmdbStore::open(
            dir.path(),
            LocalStoreOptions {
                durability: potpie_store_api::DurabilityMode::Bulk,
                max_open_pots: 2,
                initial_map_bytes: 1024 * 1024,
                memory_budget_mb: None,
            },
        )
        .unwrap();

        let t1 = UtcMicros::from_secs(1_700_000_000);
        for i in 0..5 {
            let pot = PotId(format!("pot-lru-{i}"));
            let batch = MutationBatch {
                entity_upserts: vec![EntityUpsert {
                    entity_key: format!("service:svc-{i}"),
                    labels: vec![EntityLabel::Service],
                    properties: BTreeMap::from([(
                        "valid_at".into(),
                        serde_json::json!(t1.to_iso8601()),
                    )]),
                }],
                edge_upserts: vec![],
                invalidations: vec![],
                claim_resolutions: vec![],
            };
            let prep = PreparedMutation::from_batch(Some(MutationId(format!("m-{i}"))), batch);
            store
                .compare_and_apply(&pot, Revision(0), &prep, None)
                .unwrap();
            store.sync_pot(&pot).unwrap();
        }
        // Re-read all 5 pots across repeated LRU evictions.
        for i in 0..5 {
            let pot = PotId(format!("pot-lru-{i}"));
            assert_eq!(store.current_version(&pot).unwrap(), Revision(1));
            assert_eq!(store.counts(&pot).unwrap().entity_count, 1);
        }
    }

    #[test]
    fn sq8_vector_index_matches_exact_f32_oracle_top20() {
        use potpie_store_api::VectorIndex;
        use potpie_store_memory::MemoryVectorIndex;

        let sq8 = Sq8VectorIndex::new();
        let exact = MemoryVectorIndex::new();
        let pot = PotId::from("pot-recall");
        let mut mask = RoaringBitmap::new();

        // Generate 400 deterministic 384-D pseudo-random vectors.
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next_f32 = || -> f32 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let bits = ((state >> 40) as u32) as f32 / (u32::MAX >> 8) as f32;
            bits * 2.0 - 1.0
        };

        for id in 1..=400u32 {
            let vec: Vec<f32> = (0..384).map(|_| next_f32()).collect();
            sq8.upsert(&pot, id, &vec).unwrap();
            exact.upsert(&pot, id, &vec).unwrap();
            if id % 2 == 0 {
                mask.insert(id);
            }
        }
        let query: Vec<f32> = (0..384).map(|_| next_f32()).collect();
        let got = sq8.search_filtered(&pot, &query, &mask, 20).unwrap();
        let want = exact.search_filtered(&pot, &query, &mask, 20).unwrap();

        let got_ids: Vec<u32> = got.iter().map(|(id, _)| *id).collect();
        let want_ids: Vec<u32> = want.iter().map(|(id, _)| *id).collect();
        assert_eq!(got_ids, want_ids);
    }

    #[derive(Debug, Clone)]
    enum DiffOp {
        Write { svc_idx: u8, mid: u8, stale: bool },
        Reset { mid: u8 },
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(32))]

        #[test]
        fn differential_parity_lmdb_matches_memory_oracle(
            ops in prop::collection::vec(
                prop_oneof![
                    (0u8..5, 0u8..6, any::<bool>()).prop_map(|(s, m, stale)| DiffOp::Write { svc_idx: s, mid: m, stale }),
                    (10u8..13).prop_map(|m| DiffOp::Reset { mid: m }),
                ],
                1..12
            )
        ) {
            let dir = TempDir::new().unwrap();
            let lmdb = LmdbStore::open(dir.path(), LocalStoreOptions::default()).unwrap();
            let mem = MemoryGraphStore::new();
            let pot = PotId::from("pot-diff");

            for (step, op) in ops.into_iter().enumerate() {
                match op {
                    DiffOp::Write { svc_idx, mid, stale } => {
                        let rev = mem.current_version(&pot).unwrap();
                        prop_assert_eq!(lmdb.current_version(&pot).unwrap(), rev);
                        let expected = if stale && rev.0 > 0 { Revision(rev.0 - 1) } else { rev };
                        let svc = format!("service:s{svc_idx}");
                        let env_key = format!("environment:e{svc_idx}");
                        let ts = UtcMicros::from_secs(1_700_000_000 + (step as i64) * 10);
                        let batch = MutationBatch {
                            entity_upserts: vec![
                                EntityUpsert {
                                    entity_key: svc.clone(),
                                    labels: vec![EntityLabel::Service],
                                    properties: BTreeMap::new(),
                                },
                                EntityUpsert {
                                    entity_key: env_key.clone(),
                                    labels: vec![EntityLabel::Environment],
                                    properties: BTreeMap::new(),
                                },
                            ],
                            edge_upserts: vec![EdgeUpsert {
                                edge_type: "DEPLOYED_TO".into(),
                                from_entity_key: svc.clone(),
                                to_entity_key: env_key.clone(),
                                properties: BTreeMap::from([
                                    ("claim_key".into(), serde_json::json!(format!("claim:pot-diff:infra:{svc}:DEPLOYED_TO:{env_key}:m{mid}"))),
                                    ("subgraph".into(), serde_json::json!("infra_topology")),
                                    ("truth".into(), serde_json::json!("agent_claim")),
                                    ("evidence_strength".into(), serde_json::json!("stated")),
                                    ("valid_at".into(), serde_json::json!(ts.to_iso8601())),
                                ]),
                            }],
                            invalidations: vec![],
                            claim_resolutions: vec![],
                        };
                        let prepared = PreparedMutation::from_batch(Some(MutationId(format!("m-{mid}"))), batch);
                        let r_mem = mem.compare_and_apply(&pot, expected, &prepared, None);
                        let r_lmdb = lmdb.compare_and_apply(&pot, expected, &prepared, None);
                        match (r_mem, r_lmdb) {
                            (Ok(a), Ok(b)) => {
                                prop_assert_eq!(a.disposition, b.disposition);
                                prop_assert_eq!(a.revision, b.revision);
                            }
                            (Err(e1), Err(e2)) => {
                                prop_assert_eq!(std::mem::discriminant(&e1), std::mem::discriminant(&e2));
                            }
                            (a, b) => prop_assert!(false, "oracle mismatch: mem={a:?} vs lmdb={b:?}"),
                        }
                    }
                    DiffOp::Reset { mid } => {
                        let m = MutationId(format!("m-{mid}"));
                        let r_mem = mem.reset_pot(&pot, Some(&m));
                        let r_lmdb = lmdb.reset_pot(&pot, Some(&m));
                        match (r_mem, r_lmdb) {
                            (Ok(a), Ok(b)) => {
                                prop_assert_eq!(a.disposition, b.disposition);
                                prop_assert_eq!(a.revision, b.revision);
                            }
                            (Err(e1), Err(e2)) => {
                                prop_assert_eq!(std::mem::discriminant(&e1), std::mem::discriminant(&e2));
                            }
                            (a, b) => prop_assert!(false, "reset mismatch: mem={a:?} vs lmdb={b:?}"),
                        }
                    }
                }
                prop_assert_eq!(mem.counts(&pot).unwrap(), lmdb.counts(&pot).unwrap());
                prop_assert_eq!(mem.claim_summary(&pot).unwrap(), lmdb.claim_summary(&pot).unwrap());
            }
        }
    }
}
