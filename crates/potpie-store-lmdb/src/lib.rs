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
use potpie_core::claims::{
    apply_claim_to_rows, close_claim_at, default_singleton_predicates,
    validate_incarnation_history, ClaimInterval, ClaimRow, UtcMicros,
};
use potpie_core::journal::{
    AccessLevel, CommitReceipt, JournalRecord, JournalRecordKind, RecordChange, ResourceGuard,
    RestoreMode, RestorePlan, RestoreRecord,
};
use potpie_core::ontology::{EntityLabel, EvidenceStrength, TruthClass};
use potpie_core::snapshot::{
    normalize_snapshot_v2, validate_snapshot_merge, SnapshotClaim, SnapshotEntity, SnapshotV2,
    SNAPSHOT_FORMAT_VERSION,
};
use potpie_store_api::{
    AppliedMutation, ClaimQuery, ClaimQueryFilter, CommitDetail, CommitSummary, EntityKey,
    Fingerprint, GraphAnalytics, GraphCounts, GraphEntity, GraphFreshness, GraphInspection,
    GraphJournal, GraphMutationDoor, GraphSlice, GraphSnapshot, InboxItem, InboxStatus, InboxStore,
    LocalStoreOptions, MutationExecutionLookup, MutationId, MutationReceipt, MutationResult,
    NewInboxItem, PlanId, PlanRecord, PlanStore, PotId, PreparedMutation, ProvenanceContext,
    ReserveOutcome, Revision, StoreError, StoredRollbackPreview, WriteDisposition,
};
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};

use crate::db::{
    bitmap_insert, bitmap_remove, map_heed_err, read_bitmap, write_bitmap, BitmapBucket, PotDb,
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

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CommitSnapshotPayload {
    entities: BTreeMap<String, GraphEntity>,
    claims: BTreeMap<String, ClaimRow>,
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

fn clear_live_graph(db: &PotDb, wtxn: &mut RwTxn<'_>) -> Result<(), TxnErr> {
    db.entities.clear(wtxn).map_err(TxnErr::from_heed)?;
    db.claims.clear(wtxn).map_err(TxnErr::from_heed)?;
    db.claim_by_record_id
        .clear(wtxn)
        .map_err(TxnErr::from_heed)?;
    db.idx_predicate.clear(wtxn).map_err(TxnErr::from_heed)?;
    db.idx_subject.clear(wtxn).map_err(TxnErr::from_heed)?;
    db.idx_object.clear(wtxn).map_err(TxnErr::from_heed)?;
    db.idx_subgraph.clear(wtxn).map_err(TxnErr::from_heed)?;
    db.idx_environment.clear(wtxn).map_err(TxnErr::from_heed)?;
    db.idx_minority.clear(wtxn).map_err(TxnErr::from_heed)?;
    write_bitmap(&db.meta, wtxn, "all_ordinals", &RoaringBitmap::new())?;
    Ok(())
}

fn index_claim(
    db: &PotDb,
    wtxn: &mut RwTxn<'_>,
    ordinal: u32,
    row: &ClaimRow,
) -> Result<(), TxnErr> {
    let bytes =
        serde_json::to_vec(row).map_err(|e| TxnErr::Store(StoreError::Internal(e.to_string())))?;
    db.claims
        .put(wtxn, &ordinal, &bytes)
        .map_err(TxnErr::from_heed)?;
    db.claim_by_record_id
        .put(wtxn, &row.record_id, &ordinal)
        .map_err(TxnErr::from_heed)?;
    bitmap_insert(&db.meta, wtxn, "all_ordinals", ordinal)?;
    bitmap_insert(&db.idx_predicate, wtxn, &row.predicate, ordinal)?;
    bitmap_insert(&db.idx_subject, wtxn, &row.subject_key, ordinal)?;
    bitmap_insert(&db.idx_object, wtxn, &row.object_key, ordinal)?;
    if let Some(sub) = &row.subgraph {
        bitmap_insert(&db.idx_subgraph, wtxn, sub, ordinal)?;
    }
    if let Some(env) = &row.environment {
        bitmap_insert(&db.idx_environment, wtxn, env, ordinal)?;
    }
    // Minority-set indexing: only index rare invalidated/retired claims (~2.4%).
    if row.interval.end().is_some() {
        bitmap_insert(&db.idx_minority, wtxn, "_invalidated", ordinal)?;
    } else {
        bitmap_remove(&db.idx_minority, wtxn, "_invalidated", ordinal)?;
    }
    if row.retired {
        bitmap_insert(&db.idx_minority, wtxn, "_retired", ordinal)?;
    } else {
        bitmap_remove(&db.idx_minority, wtxn, "_retired", ordinal)?;
    }
    Ok(())
}

fn replace_live_graph(
    db: &PotDb,
    wtxn: &mut RwTxn<'_>,
    entities: &BTreeMap<String, GraphEntity>,
    claims: &BTreeMap<String, ClaimRow>,
) -> Result<(), TxnErr> {
    clear_live_graph(db, wtxn)?;
    for (k, ent) in entities {
        let bytes = serde_json::to_vec(ent)
            .map_err(|e| TxnErr::Store(StoreError::Internal(e.to_string())))?;
        db.entities
            .put(wtxn, k, &bytes)
            .map_err(TxnErr::from_heed)?;
    }
    for row in claims.values() {
        let ord = db.alloc_ordinal(wtxn)?;
        index_claim(db, wtxn, ord, row)?;
    }
    Ok(())
}

fn entity_to_journal_record(pot_id: &str, entity: &GraphEntity, active: bool) -> JournalRecord {
    let mut fields = BTreeMap::new();
    fields.insert("active".into(), serde_json::Value::Bool(active));
    fields.insert(
        "labels".into(),
        serde_json::json!(entity
            .labels
            .iter()
            .map(|l| l.spec().name)
            .collect::<Vec<_>>()),
    );
    fields.insert(
        "properties".into(),
        serde_json::to_value(&entity.properties).unwrap_or(serde_json::Value::Null),
    );
    JournalRecord {
        record_id: entity.record_id.clone(),
        pot_id: pot_id.to_string(),
        logical_key: entity.key.0.clone(),
        kind: JournalRecordKind::Entity,
        fields,
    }
}

fn claim_to_journal_record(claim: &ClaimRow, active: bool) -> JournalRecord {
    let mut fields = BTreeMap::new();
    fields.insert("active".into(), serde_json::Value::Bool(active));
    fields.insert("predicate".into(), serde_json::json!(claim.predicate));
    fields.insert("subject_key".into(), serde_json::json!(claim.subject_key));
    fields.insert("object_key".into(), serde_json::json!(claim.object_key));
    fields.insert(
        "valid_at".into(),
        claim
            .interval
            .valid_at
            .map(|t| serde_json::json!(t.to_iso8601()))
            .unwrap_or(serde_json::Value::Null),
    );
    fields.insert(
        "invalid_at".into(),
        claim
            .interval
            .invalid_at
            .map(|t| serde_json::json!(t.to_iso8601()))
            .unwrap_or(serde_json::Value::Null),
    );
    fields.insert(
        "properties".into(),
        serde_json::to_value(&claim.properties).unwrap_or(serde_json::Value::Null),
    );
    JournalRecord {
        record_id: claim.record_id.clone(),
        pot_id: claim.pot_id.clone(),
        logical_key: claim.claim_key.clone(),
        kind: JournalRecordKind::Claim,
        fields,
    }
}

fn build_diff_patches(
    pot_id: &str,
    before_entities: &BTreeMap<String, GraphEntity>,
    before_claims: &BTreeMap<String, ClaimRow>,
    after_entities: &BTreeMap<String, GraphEntity>,
    after_claims: &BTreeMap<String, ClaimRow>,
) -> Vec<RestoreRecord> {
    let mut patches = Vec::new();
    let entity_keys: BTreeSet<&str> = before_entities
        .keys()
        .chain(after_entities.keys())
        .map(String::as_str)
        .collect();
    for key in entity_keys {
        match (before_entities.get(key), after_entities.get(key)) {
            (Some(b), Some(a)) if b != a => patches.push(RestoreRecord {
                before: entity_to_journal_record(pot_id, b, true),
                after: entity_to_journal_record(pot_id, a, true),
            }),
            (Some(b), None) => patches.push(RestoreRecord {
                before: entity_to_journal_record(pot_id, b, true),
                after: entity_to_journal_record(pot_id, b, false),
            }),
            (None, Some(a)) => patches.push(RestoreRecord {
                before: entity_to_journal_record(pot_id, a, false),
                after: entity_to_journal_record(pot_id, a, true),
            }),
            _ => {}
        }
    }
    let claim_ids: BTreeSet<&str> = before_claims
        .keys()
        .chain(after_claims.keys())
        .map(String::as_str)
        .collect();
    for cid in claim_ids {
        match (before_claims.get(cid), after_claims.get(cid)) {
            (Some(b), Some(a)) if b != a => patches.push(RestoreRecord {
                before: claim_to_journal_record(b, !b.retired),
                after: claim_to_journal_record(a, !a.retired),
            }),
            (Some(b), None) => patches.push(RestoreRecord {
                before: claim_to_journal_record(b, !b.retired),
                after: claim_to_journal_record(b, false),
            }),
            (None, Some(a)) => patches.push(RestoreRecord {
                before: claim_to_journal_record(a, false),
                after: claim_to_journal_record(a, !a.retired),
            }),
            _ => {}
        }
    }
    patches
}

#[allow(clippy::too_many_arguments)]
fn record_commit_in_txn(
    db: &PotDb,
    wtxn: &mut RwTxn<'_>,
    provenance: Option<&ProvenanceContext>,
    before_entities: &BTreeMap<String, GraphEntity>,
    before_claims: &BTreeMap<String, ClaimRow>,
    after_entities: &BTreeMap<String, GraphEntity>,
    after_claims: &BTreeMap<String, ClaimRow>,
    rollback_supported: bool,
    fingerprint: &str,
) -> Result<String, TxnErr> {
    let mut jstate = db.read_journal_state(wtxn).map_err(TxnErr::Store)?;
    let seq = jstate.sequence + 1;
    let commit_id = format!("commit-{}-{seq}", jstate.generation);
    let parent = jstate.head.clone();

    let patches = build_diff_patches(
        &db.pot_id,
        before_entities,
        before_claims,
        after_entities,
        after_claims,
    );
    let semantic_changes: Vec<RecordChange> = patches
        .into_iter()
        .map(|p| {
            let before_active = p
                .before
                .fields
                .get("active")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(true);
            let after_active = p
                .after
                .fields
                .get("active")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(true);
            let action = match (before_active, after_active) {
                (false, true) => "create",
                (true, false) => "retire",
                _ => "update",
            };
            RecordChange {
                record_id: p.after.record_id.clone(),
                logical_key: p.after.logical_key.clone(),
                kind: p.after.kind,
                action: action.to_string(),
                fields: Vec::new(),
                before_record: if before_active { Some(p.before) } else { None },
                after_record: if after_active { Some(p.after) } else { None },
            }
        })
        .collect();

    let receipt = CommitReceipt {
        commit_id: commit_id.clone(),
        pot_id: db.pot_id.clone(),
        journal_generation: jstate.generation.clone(),
        sequence: seq,
        parent_commit_id: parent,
        fingerprint: fingerprint.to_string(),
        committed_at: provenance
            .and_then(|p| p.committed_at)
            .unwrap_or(UtcMicros(0)),
        actor: provenance
            .and_then(|p| p.actor_user_id.clone())
            .unwrap_or_else(|| "system".to_string()),
        message: provenance
            .and_then(|p| p.message.clone())
            .unwrap_or_else(|| "graph mutation".to_string()),
        origin: provenance
            .and_then(|p| p.origin.clone())
            .unwrap_or_else(|| "mutation".to_string()),
        required_access: provenance
            .and_then(|p| p.required_access)
            .unwrap_or(AccessLevel::Write),
        rollback_supported,
        diff_complete: rollback_supported,
        semantic_changes,
    };

    let receipt_bytes = serde_json::to_vec(&receipt)
        .map_err(|e| TxnErr::Store(StoreError::Journal(e.to_string())))?;
    db.commits
        .put(wtxn, &seq, &receipt_bytes)
        .map_err(TxnErr::from_heed)?;

    let snap = CommitSnapshotPayload {
        entities: after_entities.clone(),
        claims: after_claims.clone(),
    };
    let snap_bytes =
        serde_json::to_vec(&snap).map_err(|e| TxnErr::Store(StoreError::Journal(e.to_string())))?;
    db.commit_snapshots
        .put(wtxn, &commit_id, &snap_bytes)
        .map_err(TxnErr::from_heed)?;

    jstate.sequence = seq;
    jstate.head = Some(commit_id.clone());
    db.write_journal_state(wtxn, &jstate)?;
    Ok(commit_id)
}

fn edge_upsert_to_claim_row(
    pot_id: &str,
    record_id: String,
    mutation_id: Option<&MutationId>,
    edge: &potpie_core::mutations::EdgeUpsert,
) -> Result<ClaimRow, StoreError> {
    let str_prop = |k: &str| -> Option<String> {
        edge.properties
            .get(k)
            .and_then(serde_json::Value::as_str)
            .map(str::to_string)
    };
    let ts_prop = |k: &str| -> Result<Option<UtcMicros>, StoreError> {
        match edge.properties.get(k) {
            None | Some(serde_json::Value::Null) => Ok(None),
            Some(serde_json::Value::String(s)) => UtcMicros::parse_iso8601(s)
                .map(Some)
                .map_err(|e| StoreError::Validation(format!("{k}: {e}"))),
            _ => Err(StoreError::Validation(format!("{k}: expected string"))),
        }
    };

    let truth = str_prop("truth")
        .as_deref()
        .and_then(TruthClass::from_str_opt);
    let strength = str_prop("evidence_strength")
        .as_deref()
        .and_then(EvidenceStrength::from_str_opt)
        .or_else(|| truth.map(TruthClass::evidence_strength))
        .unwrap_or(EvidenceStrength::Stated);

    let interval = ClaimInterval {
        valid_at: ts_prop("valid_at")?.or(ts_prop("valid_from")?),
        invalid_at: ts_prop("invalid_at")?,
        valid_until: ts_prop("valid_until")?,
    };
    interval
        .validate()
        .map_err(|e| StoreError::Lifecycle(e.to_string()))?;

    let claim_key = str_prop("claim_key").unwrap_or_else(|| {
        format!(
            "claim:{pot_id}:{}:{}:{}:{}",
            str_prop("subgraph").unwrap_or_else(|| "memory".into()),
            edge.from_entity_key,
            edge.edge_type,
            edge.to_entity_key
        )
    });

    let source_refs = edge
        .properties
        .get("source_refs")
        .and_then(serde_json::Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();

    let evidence = edge
        .properties
        .get("evidence")
        .and_then(serde_json::Value::as_array)
        .cloned()
        .unwrap_or_default();

    Ok(ClaimRow {
        record_id,
        claim_key,
        pot_id: pot_id.to_string(),
        subgraph: str_prop("subgraph"),
        subject_key: edge.from_entity_key.clone(),
        predicate: edge.edge_type.clone(),
        object_key: edge.to_entity_key.clone(),
        environment: str_prop("environment"),
        source_system: str_prop("source_system"),
        source_ref: str_prop("source_ref"),
        fact: str_prop("fact"),
        description: str_prop("description"),
        truth,
        evidence_strength: strength,
        confidence: edge
            .properties
            .get("confidence")
            .and_then(serde_json::Value::as_f64),
        mutation_id: mutation_id.map(|m| m.0.clone()),
        interval,
        observed_at: ts_prop("observed_at")?,
        retired: false,
        source_refs,
        evidence,
        fact_embedding: None,
        properties: edge.properties.clone(),
    })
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
            let Some(bytes) = db
                .receipts
                .get(rtxn, mutation_id.as_str())
                .map_err(map_heed_err)?
            else {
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

            let before_entities = load_all_entities(&db, wtxn).map_err(TxnErr::Store)?;
            let before_claims = load_all_claims(&db, wtxn).map_err(TxnErr::Store)?;

            let mut next_entities = before_entities.clone();
            let mut next_claims_vec: Vec<ClaimRow> = before_claims.values().cloned().collect();

            if prepared.batch.reset_pot {
                let jstate = db.read_journal_state(wtxn).map_err(TxnErr::Store)?;
                if let Some(guard) = jstate.resource_guard {
                    return Err(TxnErr::Store(StoreError::ResourceGuardActive {
                        operation_id: guard.operation_id,
                    }));
                }
                next_entities.clear();
                next_claims_vec.clear();
            }

            let mut entities_written = 0usize;
            for upsert in &prepared.batch.entity_upserts {
                if !next_entities.contains_key(&upsert.entity_key) {
                    let rid = db.alloc_id(wtxn, "ent")?;
                    next_entities.insert(
                        upsert.entity_key.clone(),
                        GraphEntity {
                            key: EntityKey(upsert.entity_key.clone()),
                            record_id: rid,
                            labels: Vec::new(),
                            properties: BTreeMap::new(),
                        },
                    );
                }
                let entry = next_entities.get_mut(&upsert.entity_key).expect("inserted");
                for &lbl in &upsert.labels {
                    if !entry.labels.contains(&lbl) {
                        entry.labels.push(lbl);
                    }
                }
                for (k, v) in &upsert.properties {
                    entry.properties.insert(k.clone(), v.clone());
                }
                entities_written += 1;
            }

            let mut claims_closed = 0usize;
            for inv in &prepared.batch.invalidations {
                for row in &mut next_claims_vec {
                    let target_match = if !inv.target_claim_record_ids.is_empty() {
                        inv.target_claim_record_ids.contains(&row.record_id)
                    } else if let Some((pred, subj, obj)) = &inv.target_edge {
                        &row.predicate == pred && &row.subject_key == subj && &row.object_key == obj
                    } else if let Some(ek) = &inv.target_entity_key {
                        &row.subject_key == ek || &row.object_key == ek
                    } else {
                        false
                    };
                    if target_match && row.interval.end().is_none() {
                        let closed = close_claim_at(row, inv.valid_to, inv.valid_to)
                            .map_err(|e| TxnErr::Store(StoreError::Lifecycle(e.to_string())))?;
                        if closed.interval.invalid_at != row.interval.invalid_at {
                            *row = closed;
                            claims_closed += 1;
                        }
                    }
                }
            }

            let mut claims_written = 0usize;
            for (idx, edge) in prepared.batch.edge_upserts.iter().enumerate() {
                if let Some(res) = prepared.batch.claim_resolutions.get(idx) {
                    let row = edge_upsert_to_claim_row(
                        &pot_id.0,
                        res.record_id.clone(),
                        prepared.mutation_id.as_ref(),
                        edge,
                    )
                    .map_err(TxnErr::Store)?;
                    next_claims_vec = apply_claim_to_rows(&next_claims_vec, &row, res);
                } else {
                    let rid = db.alloc_id(wtxn, "clm")?;
                    let row = edge_upsert_to_claim_row(
                        &pot_id.0,
                        rid,
                        prepared.mutation_id.as_ref(),
                        edge,
                    )
                    .map_err(TxnErr::Store)?;
                    next_claims_vec.push(row);
                }
                claims_written += 1;
            }

            validate_incarnation_history(&next_claims_vec, &default_singleton_predicates())
                .map_err(|e| TxnErr::Store(StoreError::Lifecycle(e.to_string())))?;

            let next_claims_map: BTreeMap<String, ClaimRow> = next_claims_vec
                .into_iter()
                .map(|r| (r.record_id.clone(), r))
                .collect();

            // Persist entities, claims, and RoaringBitmap indexes atomically.
            replace_live_graph(&db, wtxn, &next_entities, &next_claims_map)?;

            let next_rev = Revision(current_rev.0 + 1);
            db.write_revision(wtxn, next_rev)?;

            let commit_id = record_commit_in_txn(
                &db,
                wtxn,
                provenance,
                &before_entities,
                &before_claims,
                &next_entities,
                &next_claims_map,
                !prepared.batch.reset_pot,
                prepared.batch_fingerprint.as_str(),
            )?;

            let result = MutationResult {
                entities_written,
                claims_written,
                claims_closed,
                commit_id: Some(commit_id),
            };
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

            let before_entities = load_all_entities(&db, wtxn).map_err(TxnErr::Store)?;
            let before_claims = load_all_claims(&db, wtxn).map_err(TxnErr::Store)?;
            clear_live_graph(&db, wtxn)?;

            let next_rev = Revision(db.read_revision(wtxn).map_err(TxnErr::Store)?.0 + 1);
            db.write_revision(wtxn, next_rev)?;

            let empty_e = BTreeMap::new();
            let empty_c = BTreeMap::new();
            let commit_id = record_commit_in_txn(
                &db,
                wtxn,
                None,
                &before_entities,
                &before_claims,
                &empty_e,
                &empty_c,
                false,
                reset_fp.as_str(),
            )?;

            let result = MutationResult {
                entities_written: 0,
                claims_written: 0,
                claims_closed: 0,
                commit_id: Some(commit_id),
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

    fn entity_labels(
        &self,
        pot_id: &PotId,
        keys: &[EntityKey],
    ) -> Result<BTreeMap<EntityKey, Vec<EntityLabel>>, StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        db.read_txn(|rtxn| {
            let mut out = BTreeMap::new();
            for key in keys {
                if let Some(bytes) = db.entities.get(rtxn, key.as_str()).map_err(map_heed_err)? {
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
                if let Some(bytes) = db.entities.get(rtxn, key.as_str()).map_err(map_heed_err)? {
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

impl GraphInspection for LmdbStore {
    fn neighborhood(
        &self,
        pot_id: &PotId,
        entity_key: &EntityKey,
        depth: u8,
        limit: Option<usize>,
    ) -> Result<GraphSlice, StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        db.read_txn(|rtxn| {
            if db
                .entities
                .get(rtxn, entity_key.as_str())
                .map_err(map_heed_err)?
                .is_none()
            {
                return Ok(GraphSlice::default());
            }

            let excluded = read_bitmap(&db.idx_minority, rtxn, "_invalidated")?
                | read_bitmap(&db.idx_minority, rtxn, "_retired")?;

            let max_depth = depth.min(4);
            let mut visited: BTreeSet<String> = BTreeSet::new();
            let mut frontier: VecDeque<(String, u8)> = VecDeque::new();
            visited.insert(entity_key.0.clone());
            frontier.push_back((entity_key.0.clone(), 0));

            let mut claim_ords = RoaringBitmap::new();
            while let Some((curr, d)) = frontier.pop_front() {
                if d >= max_depth {
                    continue;
                }
                let mut incident = read_bitmap(&db.idx_subject, rtxn, &curr)?
                    | read_bitmap(&db.idx_object, rtxn, &curr)?;
                incident -= &excluded;

                for ord in incident.iter() {
                    if let Some(bytes) = db.claims.get(rtxn, &ord).map_err(map_heed_err)? {
                        let row: ClaimRow = serde_json::from_slice(bytes)
                            .map_err(|e| StoreError::Internal(e.to_string()))?;
                        claim_ords.insert(ord);
                        let next_key = if row.subject_key == curr {
                            &row.object_key
                        } else {
                            &row.subject_key
                        };
                        if visited.insert(next_key.clone()) {
                            frontier.push_back((next_key.clone(), d + 1));
                        }
                    }
                }
            }

            let mut entities = Vec::with_capacity(visited.len());
            for k in &visited {
                if let Some(bytes) = db.entities.get(rtxn, k).map_err(map_heed_err)? {
                    let ent: GraphEntity = serde_json::from_slice(bytes)
                        .map_err(|e| StoreError::Internal(e.to_string()))?;
                    entities.push(ent);
                }
            }
            let mut claims = Vec::with_capacity(claim_ords.len() as usize);
            for ord in claim_ords.iter() {
                if let Some(bytes) = db.claims.get(rtxn, &ord).map_err(map_heed_err)? {
                    let row: ClaimRow = serde_json::from_slice(bytes)
                        .map_err(|e| StoreError::Internal(e.to_string()))?;
                    claims.push(row);
                }
            }
            claims.sort_by(|a, b| a.record_id.cmp(&b.record_id));
            if let Some(lim) = limit {
                entities.truncate(lim);
                claims.truncate(lim);
            }
            Ok(GraphSlice { entities, claims })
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
            Ok(GraphSlice { entities, claims })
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
            let Some(from_bytes) = db.entities.get(rtxn, from.as_str()).map_err(map_heed_err)?
            else {
                return Ok(None);
            };
            if db
                .entities
                .get(rtxn, to.as_str())
                .map_err(map_heed_err)?
                .is_none()
            {
                return Ok(None);
            }
            if from == to {
                let ent: GraphEntity = serde_json::from_slice(from_bytes)
                    .map_err(|e| StoreError::Internal(e.to_string()))?;
                return Ok(Some(GraphSlice {
                    entities: vec![ent],
                    claims: vec![],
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
            }))
        })
    }
}

// ---------------------------------------------------------------------------
// GraphAnalytics (Bitmap cardinality counts)
// ---------------------------------------------------------------------------

impl GraphAnalytics for LmdbStore {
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

            let before_entities = load_all_entities(&db, wtxn).map_err(TxnErr::Store)?;
            let before_claims = load_all_claims(&db, wtxn).map_err(TxnErr::Store)?;
            let (existing_entities, existing_claims) =
                maps_to_snapshot_parts(&before_entities, &before_claims);
            validate_snapshot_merge(&existing_entities, &existing_claims, &normalized)
                .map_err(|e| TxnErr::Store(StoreError::Snapshot(e.to_string())))?;

            let mut next_entities = before_entities.clone();
            let mut next_claims = before_claims.clone();

            let mut entities_written = 0usize;
            for ent in &normalized.entities {
                let mut props = ent.properties.clone();
                let rid = props
                    .remove("record_id")
                    .and_then(|v| v.as_str().map(str::to_string))
                    .unwrap_or(db.alloc_id(wtxn, "ent")?);
                let labels: Vec<EntityLabel> = ent
                    .labels
                    .iter()
                    .filter_map(|name| EntityLabel::from_name(name))
                    .collect();
                next_entities.insert(
                    ent.key.clone(),
                    GraphEntity {
                        key: EntityKey(ent.key.clone()),
                        record_id: rid,
                        labels,
                        properties: props,
                    },
                );
                entities_written += 1;
            }

            let mut claims_written = 0usize;
            for claim in &normalized.claims {
                let mut row = claim
                    .to_claim_row(pot_id.as_str())
                    .map_err(|e| TxnErr::Store(StoreError::Snapshot(e.to_string())))?;
                if row.record_id.is_empty() {
                    row.record_id = db.alloc_id(wtxn, "clm")?;
                }
                next_claims.insert(row.record_id.clone(), row);
                claims_written += 1;
            }

            replace_live_graph(&db, wtxn, &next_entities, &next_claims)?;
            let next_rev = Revision(current_rev.0 + 1);
            db.write_revision(wtxn, next_rev)?;

            let commit_id = record_commit_in_txn(
                &db,
                wtxn,
                None,
                &before_entities,
                &before_claims,
                &next_entities,
                &next_claims,
                true,
                "snapshot-import",
            )?;

            Ok(AppliedMutation {
                disposition: WriteDisposition::Applied,
                revision: next_rev,
                result: MutationResult {
                    entities_written,
                    claims_written,
                    claims_closed: 0,
                    commit_id: Some(commit_id),
                },
            })
        })
    }
}

// ---------------------------------------------------------------------------
// GraphJournal
// ---------------------------------------------------------------------------

fn load_all_commits(db: &PotDb, txn: &RoTxn<'_>) -> Result<Vec<CommitReceipt>, StoreError> {
    let mut out = Vec::new();
    for item in db.commits.iter(txn).map_err(map_heed_err)? {
        let (_, bytes) = item.map_err(map_heed_err)?;
        let c: CommitReceipt = serde_json::from_slice(bytes)
            .map_err(|e| StoreError::Journal(format!("corrupt commit: {e}")))?;
        out.push(c);
    }
    Ok(out)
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
            let commits = load_all_commits(&db, rtxn)?;
            Ok(commits
                .into_iter()
                .rev()
                .take(limit)
                .map(|c| CommitSummary {
                    commit_id: c.commit_id,
                    sequence: c.sequence,
                    parent_commit_id: c.parent_commit_id,
                    committed_at: c.committed_at,
                    actor: c.actor,
                    message: c.message,
                    origin: c.origin,
                    rollback_supported: c.rollback_supported,
                })
                .collect())
        })
    }

    fn get_commit(
        &self,
        pot_id: &PotId,
        commit_id: &str,
    ) -> Result<Option<CommitDetail>, StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        db.read_txn(|rtxn| {
            let commits = load_all_commits(&db, rtxn)?;
            Ok(commits
                .into_iter()
                .find(|c| c.commit_id == commit_id)
                .map(|receipt| CommitDetail { receipt }))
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

            let commits = load_all_commits(&db, wtxn).map_err(TxnErr::Store)?;
            let target_idx = commits
                .iter()
                .position(|c| c.commit_id == target_commit_id)
                .ok_or_else(|| {
                    TxnErr::Store(StoreError::NotFound(format!("commit {target_commit_id}")))
                })?;

            let selected: Vec<&CommitReceipt> = match mode {
                RestoreMode::Revert => vec![&commits[target_idx]],
                RestoreMode::Rollback => commits[target_idx + 1..].iter().collect(),
            };
            for receipt in &selected {
                if !receipt.rollback_supported || !receipt.diff_complete {
                    return Err(TxnErr::Store(StoreError::Journal(format!(
                        "non-revertible barrier: {}",
                        receipt.commit_id
                    ))));
                }
            }

            let restore_state_id = match mode {
                RestoreMode::Rollback => Some(target_commit_id.to_string()),
                RestoreMode::Revert => {
                    if target_commit_id != expected_head {
                        return Err(TxnErr::Store(StoreError::Journal(
                            "revert currently requires HEAD commit; use rollback for ancestors"
                                .into(),
                        )));
                    }
                    commits[target_idx].parent_commit_id.clone()
                }
            };

            let (target_entities, target_claims) = match restore_state_id {
                Some(id) => {
                    let bytes = db
                        .commit_snapshots
                        .get(wtxn, &id)
                        .map_err(TxnErr::from_heed)?
                        .ok_or_else(|| {
                            TxnErr::Store(StoreError::NotFound(format!("snapshot {id}")))
                        })?;
                    let payload: CommitSnapshotPayload = serde_json::from_slice(bytes)
                        .map_err(|e| TxnErr::Store(StoreError::Journal(e.to_string())))?;
                    (payload.entities, payload.claims)
                }
                None => (BTreeMap::new(), BTreeMap::new()),
            };

            let curr_entities = load_all_entities(&db, wtxn).map_err(TxnErr::Store)?;
            let curr_claims = load_all_claims(&db, wtxn).map_err(TxnErr::Store)?;
            let patches = build_diff_patches(
                &pot_id.0,
                &curr_entities,
                &curr_claims,
                &target_entities,
                &target_claims,
            );
            let selected_ids = selected.iter().map(|c| c.commit_id.clone()).collect();
            let plan = RestorePlan::new(
                pot_id.0.clone(),
                jstate.generation.clone(),
                jstate.resource_generation,
                expected_head.clone(),
                patches,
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

            let commits = load_all_commits(&db, wtxn).map_err(TxnErr::Store)?;
            let target_idx = commits
                .iter()
                .position(|c| c.commit_id == meta.target_commit_id)
                .ok_or_else(|| {
                    TxnErr::Store(StoreError::PreviewStale {
                        preview_id: preview_id.to_string(),
                    })
                })?;

            let restore_state_id = match meta.mode {
                RestoreMode::Rollback => Some(meta.target_commit_id.clone()),
                RestoreMode::Revert => commits[target_idx].parent_commit_id.clone(),
            };
            let (target_entities, target_claims) = match restore_state_id {
                Some(id) => {
                    let sbytes = db
                        .commit_snapshots
                        .get(wtxn, &id)
                        .map_err(TxnErr::from_heed)?
                        .ok_or_else(|| {
                            TxnErr::Store(StoreError::PreviewStale {
                                preview_id: preview_id.to_string(),
                            })
                        })?;
                    let payload: CommitSnapshotPayload = serde_json::from_slice(sbytes)
                        .map_err(|e| TxnErr::Store(StoreError::Journal(e.to_string())))?;
                    (payload.entities, payload.claims)
                }
                None => (BTreeMap::new(), BTreeMap::new()),
            };

            let before_entities = load_all_entities(&db, wtxn).map_err(TxnErr::Store)?;
            let before_claims = load_all_claims(&db, wtxn).map_err(TxnErr::Store)?;

            // Recompute inverse_hash from live state -> target state and verify exact match!
            let patches = build_diff_patches(
                &pot_id.0,
                &before_entities,
                &before_claims,
                &target_entities,
                &target_claims,
            );
            let recomputed = RestorePlan::new(
                pot_id.0.clone(),
                jstate.generation.clone(),
                jstate.resource_generation,
                meta.expected_head.clone(),
                patches,
                vec![meta.target_commit_id.clone()],
                AccessLevel::Write,
                meta.mode,
                meta.target_commit_id.clone(),
                jstate.limits,
            )
            .map_err(|e| TxnErr::Store(StoreError::Journal(e.to_string())))?;

            if recomputed.inverse_hash != meta.inverse_hash {
                return Err(TxnErr::Store(StoreError::PreviewStale {
                    preview_id: preview_id.to_string(),
                }));
            }

            replace_live_graph(&db, wtxn, &target_entities, &target_claims)?;
            let next_rev = Revision(db.read_revision(wtxn).map_err(TxnErr::Store)?.0 + 1);
            db.write_revision(wtxn, next_rev)?;

            let commit_id = record_commit_in_txn(
                &db,
                wtxn,
                None,
                &before_entities,
                &before_claims,
                &target_entities,
                &target_claims,
                true,
                &recomputed.inverse_hash,
            )?;

            Ok(AppliedMutation {
                disposition: WriteDisposition::Applied,
                revision: next_rev,
                result: MutationResult {
                    entities_written: target_entities.len(),
                    claims_written: target_claims.len(),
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
        db.read_txn(
            |rtxn| match db.plans.get(rtxn, plan_id.as_str()).map_err(map_heed_err)? {
                Some(bytes) => serde_json::from_slice(bytes)
                    .map(Some)
                    .map_err(|e| StoreError::Internal(format!("corrupt plan: {e}"))),
                None => Ok(None),
            },
        )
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

impl InboxStore for LmdbStore {
    fn add_inbox_item(&self, pot_id: &PotId, item: NewInboxItem) -> Result<InboxItem, StoreError> {
        if item.summary.trim().is_empty() {
            return Err(StoreError::Validation(
                "inbox item summary cannot be empty".into(),
            ));
        }
        let db = self.pool.get_or_open(pot_id)?;
        db.write_txn(|wtxn| {
            let item_id = match &item.item_id {
                Some(id) if !id.trim().is_empty() => {
                    if db
                        .inbox
                        .get(wtxn, id.as_str())
                        .map_err(TxnErr::from_heed)?
                        .is_some()
                    {
                        return Err(TxnErr::Store(StoreError::Validation(format!(
                            "inbox item {id:?} already exists"
                        ))));
                    }
                    id.clone()
                }
                _ => db.alloc_id(wtxn, "inb")?,
            };
            let stored = InboxItem {
                item_id: item_id.clone(),
                pot_id: pot_id.clone(),
                status: InboxStatus::Pending,
                summary: item.summary.clone(),
                details: item.details.clone(),
                evidence: item.evidence.clone(),
                source_refs: item.source_refs.clone(),
                suspected_subgraphs: item.suspected_subgraphs.clone(),
                created_by: item.created_by.clone(),
                created_at: item.created_at,
                claimed_by: None,
                claimed_at: None,
                claim_expires_at: None,
                closed_by: None,
                closed_at: None,
                linked_plan_id: None,
                linked_mutation_id: None,
                rejection_reason: None,
            };
            let bytes = serde_json::to_vec(&stored)
                .map_err(|e| TxnErr::Store(StoreError::Internal(e.to_string())))?;
            db.inbox
                .put(wtxn, item_id.as_str(), &bytes)
                .map_err(TxnErr::from_heed)?;
            Ok(stored)
        })
    }

    fn get_inbox_item(
        &self,
        pot_id: &PotId,
        item_id: &str,
    ) -> Result<Option<InboxItem>, StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        db.read_txn(
            |rtxn| match db.inbox.get(rtxn, item_id).map_err(map_heed_err)? {
                Some(bytes) => serde_json::from_slice(bytes)
                    .map(Some)
                    .map_err(|e| StoreError::Internal(format!("corrupt inbox item: {e}"))),
                None => Ok(None),
            },
        )
    }

    fn list_inbox_items(
        &self,
        pot_id: &PotId,
        status: Option<InboxStatus>,
        limit: usize,
    ) -> Result<Vec<InboxItem>, StoreError> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let db = self.pool.get_or_open(pot_id)?;
        db.read_txn(|rtxn| {
            let mut out = Vec::new();
            for entry in db.inbox.iter(rtxn).map_err(map_heed_err)? {
                let (_, bytes) = entry.map_err(map_heed_err)?;
                let item: InboxItem = serde_json::from_slice(bytes)
                    .map_err(|e| StoreError::Internal(format!("corrupt inbox item: {e}")))?;
                if status.is_none_or(|st| item.status == st) {
                    out.push(item);
                }
            }
            out.sort_by(|a, b| {
                b.created_at
                    .cmp(&a.created_at)
                    .then_with(|| a.item_id.cmp(&b.item_id))
            });
            out.truncate(limit);
            Ok(out)
        })
    }

    fn claim_inbox_item(
        &self,
        pot_id: &PotId,
        item_id: &str,
        actor: &str,
        now: UtcMicros,
        lease_secs: i64,
    ) -> Result<InboxItem, StoreError> {
        if actor.trim().is_empty() {
            return Err(StoreError::Validation("actor cannot be empty".into()));
        }
        let db = self.pool.get_or_open(pot_id)?;
        db.write_txn(|wtxn| {
            let bytes = db
                .inbox
                .get(wtxn, item_id)
                .map_err(TxnErr::from_heed)?
                .ok_or_else(|| {
                    TxnErr::Store(StoreError::NotFound(format!("inbox item {item_id:?}")))
                })?;
            let mut item: InboxItem = serde_json::from_slice(bytes).map_err(|e| {
                TxnErr::Store(StoreError::Internal(format!("corrupt inbox item: {e}")))
            })?;
            if item.status.is_terminal() {
                return Err(TxnErr::Store(StoreError::Validation(format!(
                    "inbox item {item_id:?} is already terminal ({:?})",
                    item.status
                ))));
            }
            if item.status == InboxStatus::Claimed {
                let active_other = item.claimed_by.as_deref() != Some(actor)
                    && item.claim_expires_at.is_none_or(|exp| exp.0 > now.0);
                if active_other {
                    return Err(TxnErr::Store(StoreError::Validation(format!(
                        "inbox item {item_id:?} is actively claimed by {:?}",
                        item.claimed_by
                    ))));
                }
            }
            let lease_us = lease_secs.max(1).saturating_mul(1_000_000);
            item.status = InboxStatus::Claimed;
            item.claimed_by = Some(actor.to_string());
            item.claimed_at = Some(now);
            item.claim_expires_at = Some(UtcMicros(now.0.saturating_add(lease_us)));
            let updated = serde_json::to_vec(&item)
                .map_err(|e| TxnErr::Store(StoreError::Internal(e.to_string())))?;
            db.inbox
                .put(wtxn, item_id, &updated)
                .map_err(TxnErr::from_heed)?;
            Ok(item)
        })
    }

    fn mark_inbox_applied(
        &self,
        pot_id: &PotId,
        item_id: &str,
        actor: &str,
        now: UtcMicros,
        plan_id: Option<String>,
        mutation_id: Option<String>,
    ) -> Result<InboxItem, StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        db.write_txn(|wtxn| {
            let bytes = db
                .inbox
                .get(wtxn, item_id)
                .map_err(TxnErr::from_heed)?
                .ok_or_else(|| {
                    TxnErr::Store(StoreError::NotFound(format!("inbox item {item_id:?}")))
                })?;
            let mut item: InboxItem = serde_json::from_slice(bytes).map_err(|e| {
                TxnErr::Store(StoreError::Internal(format!("corrupt inbox item: {e}")))
            })?;
            if item.status.is_terminal() {
                return Err(TxnErr::Store(StoreError::Validation(format!(
                    "inbox item {item_id:?} is already terminal ({:?})",
                    item.status
                ))));
            }
            item.status = InboxStatus::Applied;
            item.closed_by = Some(actor.to_string());
            item.closed_at = Some(now);
            item.linked_plan_id = plan_id.clone();
            item.linked_mutation_id = mutation_id.clone();
            let updated = serde_json::to_vec(&item)
                .map_err(|e| TxnErr::Store(StoreError::Internal(e.to_string())))?;
            db.inbox
                .put(wtxn, item_id, &updated)
                .map_err(TxnErr::from_heed)?;
            Ok(item)
        })
    }

    fn mark_inbox_rejected(
        &self,
        pot_id: &PotId,
        item_id: &str,
        actor: &str,
        now: UtcMicros,
        reason: String,
    ) -> Result<InboxItem, StoreError> {
        if reason.trim().is_empty() {
            return Err(StoreError::Validation(
                "rejection reason cannot be empty".into(),
            ));
        }
        let db = self.pool.get_or_open(pot_id)?;
        db.write_txn(|wtxn| {
            let bytes = db
                .inbox
                .get(wtxn, item_id)
                .map_err(TxnErr::from_heed)?
                .ok_or_else(|| {
                    TxnErr::Store(StoreError::NotFound(format!("inbox item {item_id:?}")))
                })?;
            let mut item: InboxItem = serde_json::from_slice(bytes).map_err(|e| {
                TxnErr::Store(StoreError::Internal(format!("corrupt inbox item: {e}")))
            })?;
            if item.status.is_terminal() {
                return Err(TxnErr::Store(StoreError::Validation(format!(
                    "inbox item {item_id:?} is already terminal ({:?})",
                    item.status
                ))));
            }
            item.status = InboxStatus::Rejected;
            item.closed_by = Some(actor.to_string());
            item.closed_at = Some(now);
            item.rejection_reason = Some(reason.clone());
            let updated = serde_json::to_vec(&item)
                .map_err(|e| TxnErr::Store(StoreError::Internal(e.to_string())))?;
            db.inbox
                .put(wtxn, item_id, &updated)
                .map_err(TxnErr::from_heed)?;
            Ok(item)
        })
    }

    fn close_inbox_item(
        &self,
        pot_id: &PotId,
        item_id: &str,
        actor: &str,
        now: UtcMicros,
    ) -> Result<InboxItem, StoreError> {
        let db = self.pool.get_or_open(pot_id)?;
        db.write_txn(|wtxn| {
            let bytes = db
                .inbox
                .get(wtxn, item_id)
                .map_err(TxnErr::from_heed)?
                .ok_or_else(|| {
                    TxnErr::Store(StoreError::NotFound(format!("inbox item {item_id:?}")))
                })?;
            let mut item: InboxItem = serde_json::from_slice(bytes).map_err(|e| {
                TxnErr::Store(StoreError::Internal(format!("corrupt inbox item: {e}")))
            })?;
            if item.status.is_terminal() {
                return Err(TxnErr::Store(StoreError::Validation(format!(
                    "inbox item {item_id:?} is already terminal ({:?})",
                    item.status
                ))));
            }
            item.status = InboxStatus::Closed;
            item.closed_by = Some(actor.to_string());
            item.closed_at = Some(now);
            let updated = serde_json::to_vec(&item)
                .map_err(|e| TxnErr::Store(StoreError::Internal(e.to_string())))?;
            db.inbox
                .put(wtxn, item_id, &updated)
                .map_err(TxnErr::from_heed)?;
            Ok(item)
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
    }

    #[test]
    fn lmdb_passes_plan_store_idempotency_v2_conformance() {
        let (_dir, store) = temp_store();
        conformance::verify_plan_store_idempotency_v2(&store);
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
        assert_eq!(item.status, InboxStatus::Applied);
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
            reset_pot: false,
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
                reset_pot: false,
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
                            reset_pot: false,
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
            }
        }
    }
}
