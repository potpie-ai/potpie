//! Interface-first storage traits (`potpie-store-api`) for Potpie.
//!
//! Defines the narrow, swappable backend traits specified in
//! `spec/rust-port/interfaces.md` §5 and the shared backend conformance suite
//! that every storage implementation (`potpie-store-memory`, LMDB, SQLite,
//! redb, FalkorDB) MUST pass.

#![forbid(unsafe_code)]

pub mod conformance;
pub mod delta;

use std::borrow::Cow;
use std::collections::{BTreeMap, HashSet};

use potpie_core::claims::{ClaimInterval, ClaimRow, UtcMicros};
use potpie_core::inbox::refuse_change;
pub use potpie_core::inbox::{InboxRefusal, InboxStatus};
use potpie_core::inspection::{Drawn, Overview, Walk};
use potpie_core::journal::{
    AccessLevel, CommitReceipt, JournalState, ResourceGuard, RestoreMode, RestorePlan,
};
use potpie_core::mutations::{batch_fingerprint, MutationBatch, MutationRisk};
use potpie_core::ontology::EntityLabel;
use potpie_core::snapshot::SnapshotV2;
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct PotId(pub String);

impl PotId {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl From<&str> for PotId {
    fn from(s: &str) -> Self {
        Self(s.to_string())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct MutationId(pub String);

impl MutationId {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl From<&str> for MutationId {
    fn from(s: &str) -> Self {
        Self(s.to_string())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct PlanId(pub String);

impl PlanId {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl From<&str> for PlanId {
    fn from(s: &str) -> Self {
        Self(s.to_string())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct EntityKey(pub String);

impl EntityKey {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl From<&str> for EntityKey {
    fn from(s: &str) -> Self {
        Self(s.to_string())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Fingerprint(pub String);

impl Fingerprint {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl From<String> for Fingerprint {
    fn from(s: String) -> Self {
        Self(s)
    }
}

impl From<&str> for Fingerprint {
    fn from(s: &str) -> Self {
        Self(s.to_string())
    }
}

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[serde(transparent)]
pub struct Revision(pub u64);

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum StoreError {
    #[error("version conflict: expected {expected:?}, actual {actual:?}")]
    VersionConflict {
        expected: Revision,
        actual: Revision,
    },
    #[error("mutation_id {mutation_id:?} was already executed with a different batch fingerprint")]
    MutationExecutionReuse { mutation_id: String },
    #[error("idempotency key {key:?} is already owned by a request with a different fingerprint")]
    IdempotencyConflict { key: String },
    #[error("resource guard {operation_id:?} is active; operation blocked")]
    ResourceGuardActive { operation_id: String },
    #[error("rollback capability is disabled for pot {pot_id:?}")]
    RollbackDisabled { pot_id: String },
    #[error("restore preview {preview_id:?} is stale or tampered")]
    PreviewStale { preview_id: String },
    #[error("not found: {0}")]
    NotFound(String),
    #[error("validation error: {0}")]
    Validation(String),
    #[error("claim lifecycle error: {0}")]
    Lifecycle(String),
    #[error("snapshot error: {0}")]
    Snapshot(String),
    #[error("journal error: {0}")]
    Journal(String),
    #[error("embedder mismatch: index bound to {expected:?}, active embedder is {actual:?}")]
    EmbedderMismatch { expected: String, actual: String },
    #[error("internal store error: {0}")]
    Internal(String),
}

/// Durability policy for persistent local storage engines (informed by C5
/// benchmarks on LMDB vs SQLite WAL).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DurabilityMode {
    /// Full crash-safe fsync on every commit (default for interactive writes).
    #[default]
    Strict,
    /// Defer fsync during bulk import/reindex; callers sync once at batch end.
    Bulk,
}

/// Configuration for bounded per-pot storage handles (e.g. LMDB uses 3 FDs/pot
/// and requires dynamic map_size growth on Windows).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocalStoreOptions {
    pub durability: DurabilityMode,
    /// Maximum simultaneously open per-pot handles in the LRU cache.
    pub max_open_pots: usize,
    /// Initial memory-map size in bytes for LMDB-backed pots (grown dynamically on MapFull).
    pub initial_map_bytes: usize,
    /// Optional soft/hard RAM budget in MiB for vector scans. When `Some(mb)` and
    /// a pot's `vectors.sq8` file exceeds `mb * 1024 * 1024` bytes, `Sq8VectorIndex`
    /// streams fixed 4 MiB chunks via `pread` instead of memory-mapping the file.
    pub memory_budget_mb: Option<usize>,
}

impl Default for LocalStoreOptions {
    fn default() -> Self {
        Self {
            durability: DurabilityMode::Strict,
            max_open_pots: 64,
            initial_map_bytes: 16 * 1024 * 1024,
            memory_budget_mb: None,
        }
    }
}

/// Distinguishes whether a mutation call actually wrote to the graph or replayed
/// an existing durable receipt (`IdempotencyKeyV2.tla` resolution of Finding 1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WriteDisposition {
    Applied,
    Replayed,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct MutationResult {
    pub entities_written: usize,
    pub claims_written: usize,
    pub claims_closed: usize,
    pub commit_id: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppliedMutation {
    pub disposition: WriteDisposition,
    pub revision: Revision,
    pub result: MutationResult,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MutationReceipt {
    pub pot_id: PotId,
    pub mutation_id: MutationId,
    pub batch_fingerprint: Fingerprint,
    pub revision: Revision,
    pub result: MutationResult,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MutationExecutionLookup {
    NotFound,
    Found(MutationReceipt),
    FingerprintMismatch {
        expected: Fingerprint,
        actual: Fingerprint,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PreparedMutation {
    pub mutation_id: Option<MutationId>,
    pub batch: MutationBatch,
    pub batch_fingerprint: Fingerprint,
}

impl PreparedMutation {
    pub fn from_batch(mutation_id: Option<MutationId>, batch: MutationBatch) -> Self {
        let fp = Fingerprint(batch_fingerprint(&batch));
        Self {
            mutation_id,
            batch,
            batch_fingerprint: fp,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProvenanceContext {
    pub source_system: Option<String>,
    pub source_ref: Option<String>,
    pub actor_user_id: Option<String>,
    pub actor_surface: Option<String>,
    pub message: Option<String>,
    pub origin: Option<String>,
    pub required_access: Option<AccessLevel>,
    pub committed_at: Option<UtcMicros>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClaimQueryFilter {
    pub pot_id: String,
    pub subgraph: Option<String>,
    pub predicates: Vec<String>,
    pub subject_keys: Vec<String>,
    pub object_keys: Vec<String>,
    pub environment: Option<String>,
    pub active_at: Option<UtcMicros>,
    pub include_invalidated: bool,
    pub include_retired: bool,
    pub limit: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GraphEntity {
    pub key: EntityKey,
    pub record_id: String,
    pub labels: Vec<EntityLabel>,
    pub properties: BTreeMap<String, serde_json::Value>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct GraphSlice {
    pub entities: Vec<GraphEntity>,
    pub claims: Vec<ClaimRow>,
    /// Whether a bound left something out (`INS-4`).
    #[serde(default)]
    pub truncated: bool,
}

impl GraphSlice {
    /// Keeps only the claims with both their ends among the entities (`INS-3`).
    pub fn new(entities: Vec<GraphEntity>, drawn: Drawn) -> Self {
        let mut claims = drawn.claims;
        let keys: HashSet<&str> = entities.iter().map(|one| one.key.as_str()).collect();
        claims.retain(|claim| {
            keys.contains(claim.subject_key.as_str()) && keys.contains(claim.object_key.as_str())
        });
        Self {
            entities,
            claims,
            truncated: drawn.truncated,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphCounts {
    pub entity_count: usize,
    pub active_claim_count: usize,
    pub total_claim_count: usize,
    pub entities_by_label: BTreeMap<String, usize>,
    pub claims_by_predicate: BTreeMap<String, usize>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphFreshness {
    pub revision: Revision,
    pub oldest_active_claim: Option<UtcMicros>,
    pub newest_active_claim: Option<UtcMicros>,
    pub newest_observed_at: Option<UtcMicros>,
}

/// The claims of one pot, without the retired ones.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ClaimSummary {
    pub claims: u64,
    /// The entities that a claim names.
    pub entities: u64,
    pub predicates: u64,
    /// The claims that something ended, even if the end is still ahead.
    pub invalidated: u64,
    /// The claims with a start.
    pub stamped: u64,
    pub oldest: Option<UtcMicros>,
    pub newest: Option<UtcMicros>,
}

/// The part of a stored claim that [`ClaimSummary`] reads.
#[derive(Debug, Deserialize)]
pub struct ClaimFacts<'a> {
    #[serde(borrow)]
    pub subject_key: Cow<'a, str>,
    #[serde(borrow)]
    pub predicate: Cow<'a, str>,
    #[serde(borrow)]
    pub object_key: Cow<'a, str>,
    pub interval: ClaimInterval,
    pub retired: bool,
}

impl ClaimSummary {
    /// Reads each claim once.
    pub fn of<'a>(
        claims: impl IntoIterator<Item = Result<ClaimFacts<'a>, StoreError>>,
    ) -> Result<Self, StoreError> {
        let mut summary = Self::default();
        let (mut entities, mut predicates) = (HashSet::new(), HashSet::new());
        for claim in claims {
            let claim = claim?;
            if claim.retired {
                continue;
            }
            summary.claims += 1;
            summary.invalidated += u64::from(claim.interval.invalid_at.is_some());
            if let Some(start) = claim.interval.valid_at {
                summary.stamped += 1;
                summary.oldest = Some(summary.oldest.map_or(start, |oldest| oldest.min(start)));
                summary.newest = summary.newest.max(Some(start));
            }
            entities.extend([claim.subject_key, claim.object_key]);
            predicates.insert(claim.predicate);
        }
        summary.entities = entities.len() as u64;
        summary.predicates = predicates.len() as u64;
        Ok(summary)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommitSummary {
    pub commit_id: String,
    pub sequence: u64,
    pub parent_commit_id: Option<String>,
    pub committed_at: UtcMicros,
    pub actor: String,
    pub message: String,
    pub origin: String,
    pub rollback_supported: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CommitDetail {
    pub receipt: CommitReceipt,
}

/// Server-held preview of a restore plan. Does NOT implement `Deserialize`
/// because `RestorePlan` is strictly server-constructed (JRN-1).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct StoredRollbackPreview {
    pub preview_id: String,
    pub plan: RestorePlan,
}

/// Where a stored plan stands (`PLN-2` to `PLN-6`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlanStatus {
    #[default]
    Validated,
    /// Waits for an approval.
    ReviewRequired,
    /// A caller has started to write it.
    Committing,
    Committed,
    Conflict,
    Expired,
}

impl PlanStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Validated => "validated",
            Self::ReviewRequired => "review_required",
            Self::Committing => "committing",
            Self::Committed => "committed",
            Self::Conflict => "conflict",
            Self::Expired => "expired",
        }
    }

    /// Whether the plan ended without a write. Its idempotency key is then free
    /// for a new plan (`IdempotencyKeyV2.tla`).
    pub const fn has_failed(self) -> bool {
        matches!(self, Self::Conflict | Self::Expired)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanApproval {
    pub approved_by: String,
    pub approved_at: UtcMicros,
}

/// A stored plan. Its change is stored apart from it, because the change never
/// changes again ([`PlanStore::change`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanRecord {
    pub plan_id: PlanId,
    pub pot_id: PotId,
    pub mutation_id: MutationId,
    pub idempotency_key: Option<String>,
    /// Whether the plan owns its idempotency key.
    pub reserves_idempotency: bool,
    pub request_fingerprint: Fingerprint,
    pub batch_fingerprint: Fingerprint,
    pub status: PlanStatus,
    pub risk: MutationRisk,
    pub approval: Option<PlanApproval>,
    /// The revision of the pot that the change was settled against.
    pub expected_revision: Revision,
    pub committed_revision: Option<Revision>,
    /// Who asked for the write, and what the journal says about it.
    pub provenance: ProvenanceContext,
    pub created_at: UtcMicros,
    pub expires_at: UtcMicros,
    /// When the plan was started, or else when its status last changed.
    pub updated_at: UtcMicros,
}

// ---------------------------------------------------------------------------
// Storage Traits (C5)
// ---------------------------------------------------------------------------

pub trait GraphMutationDoor: Send + Sync {
    fn current_version(&self, pot_id: &PotId) -> Result<Revision, StoreError>;

    fn lookup_execution(
        &self,
        pot_id: &PotId,
        mutation_id: &MutationId,
        batch_fingerprint: &Fingerprint,
    ) -> Result<MutationExecutionLookup, StoreError>;

    /// Atomic write door governed by `GraphWrite.tla`:
    /// 1. Check receipt for `(pot_id, mutation_id)` FIRST (even if `expected_version` is stale).
    ///    - Same fingerprint => return `AppliedMutation { disposition: Replayed, .. }`
    ///    - Different fingerprint => `Err(StoreError::MutationExecutionReuse)`
    /// 2. Check `current_version == expected_version`.
    ///    - Mismatch => `Err(StoreError::VersionConflict { expected, actual })`
    /// 3. Apply entities, exact frozen claim closures, and new claim incarnations;
    ///    increment revision by 1 (if batch has work); persist durable receipt;
    ///    publish journal entry — all atomically.
    fn compare_and_apply(
        &self,
        pot_id: &PotId,
        expected_version: Revision,
        prepared: &PreparedMutation,
        provenance: Option<&ProvenanceContext>,
    ) -> Result<AppliedMutation, StoreError>;

    /// Refuses if an active resource guard exists (`JournalRestore.tla`).
    /// Otherwise checks receipt first, wipes live entities and claims,
    /// increments revision by 1, and preserves all prior receipts.
    fn reset_pot(
        &self,
        pot_id: &PotId,
        mutation_id: Option<&MutationId>,
    ) -> Result<AppliedMutation, StoreError>;
}

pub trait ClaimQuery: Send + Sync {
    fn find_claims(&self, filter: &ClaimQueryFilter) -> Result<Vec<ClaimRow>, StoreError>;

    /// The claims with these record IDs, also the ended and the retired ones.
    /// An ID that the pot does not have is left out.
    fn claims_by_id(
        &self,
        pot_id: &PotId,
        record_ids: &[String],
    ) -> Result<Vec<ClaimRow>, StoreError>;

    fn entity_labels(
        &self,
        pot_id: &PotId,
        keys: &[EntityKey],
    ) -> Result<BTreeMap<EntityKey, Vec<EntityLabel>>, StoreError>;

    fn entity_properties_many(
        &self,
        pot_id: &PotId,
        keys: &[EntityKey],
    ) -> Result<BTreeMap<EntityKey, BTreeMap<String, serde_json::Value>>, StoreError>;
}

pub trait GraphInspection: Send + Sync {
    /// The entities and claims that a walk reaches. An entity that the pot
    /// does not have gives an empty slice.
    fn neighborhood(&self, pot_id: &PotId, walk: &Walk) -> Result<GraphSlice, StoreError>;

    /// The whole pot, up to the bounds of `INS-2`.
    fn overview(&self, pot_id: &PotId, view: &Overview) -> Result<GraphSlice, StoreError>;

    fn slice(&self, filter: &ClaimQueryFilter) -> Result<GraphSlice, StoreError>;

    fn path(
        &self,
        pot_id: &PotId,
        from: &EntityKey,
        to: &EntityKey,
        max_depth: u8,
    ) -> Result<Option<GraphSlice>, StoreError>;
}

pub trait GraphAnalytics: Send + Sync {
    fn counts(&self, pot_id: &PotId) -> Result<GraphCounts, StoreError>;
    fn freshness(&self, pot_id: &PotId) -> Result<GraphFreshness, StoreError>;
    /// Sums up the claims of a pot where they are stored.
    fn claim_summary(&self, pot_id: &PotId) -> Result<ClaimSummary, StoreError>;
}

pub trait GraphSnapshot: Send + Sync {
    fn export_snapshot(&self, pot_id: &PotId) -> Result<SnapshotV2, StoreError>;
    fn import_snapshot(
        &self,
        pot_id: &PotId,
        snapshot: &SnapshotV2,
        expected_version: Revision,
    ) -> Result<AppliedMutation, StoreError>;
}

pub trait GraphJournal: Send + Sync {
    fn journal_status(&self, pot_id: &PotId) -> Result<JournalState, StoreError>;
    fn set_rollback_enabled(&self, pot_id: &PotId, enabled: bool) -> Result<(), StoreError>;
    fn set_resource_guard(
        &self,
        pot_id: &PotId,
        guard: Option<ResourceGuard>,
    ) -> Result<(), StoreError>;
    fn list_commits(&self, pot_id: &PotId, limit: usize) -> Result<Vec<CommitSummary>, StoreError>;
    fn get_commit(
        &self,
        pot_id: &PotId,
        commit_id: &str,
    ) -> Result<Option<CommitDetail>, StoreError>;
    fn create_restore_preview(
        &self,
        pot_id: &PotId,
        target_commit_id: &str,
        mode: RestoreMode,
    ) -> Result<StoredRollbackPreview, StoreError>;
    fn apply_restore_preview(
        &self,
        pot_id: &PotId,
        preview_id: &str,
    ) -> Result<AppliedMutation, StoreError>;
}

pub trait PlanStore: Send + Sync {
    fn get(&self, pot_id: &PotId, plan_id: &PlanId) -> Result<Option<PlanRecord>, StoreError>;
    fn list(&self, pot_id: &PotId) -> Result<Vec<PlanRecord>, StoreError>;

    /// The frozen change of a plan (`PLN-1`).
    fn change(&self, pot_id: &PotId, plan_id: &PlanId)
        -> Result<Option<MutationBatch>, StoreError>;

    /// Stores a new plan with its change, in one transaction.
    ///
    /// If another plan owns the idempotency key, nothing is stored and the owner
    /// is returned, unless it failed: then the new plan takes the key over
    /// (`IdempotencyKeyV2.tla`). A key that belongs to another request gives
    /// `StoreError::IdempotencyConflict`.
    fn add(
        &self,
        plan: &PlanRecord,
        change: &MutationBatch,
    ) -> Result<Option<PlanRecord>, StoreError>;

    /// The plan that owns an idempotency key.
    fn owner_of(
        &self,
        pot_id: &PotId,
        idempotency_key: &str,
    ) -> Result<Option<PlanRecord>, StoreError>;

    /// Replaces a plan that is still as `expected`.
    fn compare_and_set(
        &self,
        expected: &PlanRecord,
        replacement: &PlanRecord,
    ) -> Result<bool, StoreError>;
}

pub trait VectorIndex: Send + Sync {
    /// Bind this pot's vector index to `(embedder_id, dims)` if unbound, or
    /// verify it matches the existing binding; returns `StoreError::EmbedderMismatch`
    /// if a different embedder tries to read or write incompatible vectors.
    fn check_or_bind_embedder(
        &self,
        pot_id: &PotId,
        embedder_id: &str,
        dims: usize,
    ) -> Result<(), StoreError>;

    /// Return the persisted `(embedder_id, dims)` bound to `pot_id`, if any.
    fn bound_embedder(&self, pot_id: &PotId) -> Result<Option<(String, usize)>, StoreError>;

    fn upsert(&self, pot_id: &PotId, id: u32, vector: &[f32]) -> Result<(), StoreError>;
    fn remove(&self, pot_id: &PotId, id: u32) -> Result<(), StoreError>;
    /// Wipe all vectors and embedder binding for `pot_id` (used before explicit rebuild).
    fn clear_pot(&self, pot_id: &PotId) -> Result<(), StoreError>;
    /// Pre-filtered top-k cosine similarity search over candidate internal IDs.
    fn search_filtered(
        &self,
        pot_id: &PotId,
        query: &[f32],
        candidates: &RoaringBitmap,
        k: usize,
    ) -> Result<Vec<(u32, f32)>, StoreError>;
}

pub trait Embedder: Send + Sync {
    /// Stable model + dimension identifier (e.g. `"hash:v1:384"` or
    /// `"onnx:sentence-transformers/all-MiniLM-L6-v2:384"`). Persisted alongside
    /// vectors so incompatible vector spaces are never silently mixed.
    fn embedder_id(&self) -> &str;
    fn dimensions(&self) -> usize;
    fn embed(&self, text: &str) -> Result<Vec<f32>, StoreError>;
    fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, StoreError> {
        texts.iter().map(|t| self.embed(t)).collect()
    }
}

// ---------------------------------------------------------------------------
// Inbox Store (Graph V2 staging queue)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InboxItem {
    pub item_id: String,
    pub pot_id: PotId,
    pub status: InboxStatus,
    pub summary: String,
    pub details: Option<String>,
    pub evidence: Vec<String>,
    pub source_refs: Vec<String>,
    pub suspected_subgraphs: Vec<String>,
    pub created_by: serde_json::Map<String, serde_json::Value>,
    pub created_at: UtcMicros,
    pub claimed_by: Option<String>,
    pub claimed_at: Option<UtcMicros>,
    pub claim_expires_at: Option<UtcMicros>,
    pub closed_by: Option<String>,
    pub closed_at: Option<UtcMicros>,
    pub linked_plan_id: Option<String>,
    pub linked_mutation_id: Option<String>,
    pub rejection_reason: Option<String>,
}

/// One actor's attempt to move an item on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InboxChange {
    pub actor: String,
    pub now: UtcMicros,
    pub step: InboxStep,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InboxStep {
    /// Takes the item, or renews the actor's own claim, until `lease_end`.
    Claim {
        lease_end: UtcMicros,
    },
    Apply {
        plan_id: Option<String>,
        mutation_id: Option<String>,
    },
    Reject {
        reason: String,
    },
    Close {
        plan_id: Option<String>,
        mutation_id: Option<String>,
        reason: Option<String>,
    },
}

impl InboxItem {
    /// Applies `change`, or leaves the item as it is and says why.
    pub fn apply(&mut self, change: &InboxChange) -> Option<InboxRefusal> {
        let refusal = refuse_change(
            self.status,
            self.claimed_by.as_deref(),
            self.claim_expires_at,
            &change.actor,
            change.now,
        );
        if refusal.is_some() {
            return refusal;
        }
        let actor = Some(change.actor.clone());
        let (status, plan_id, mutation_id, reason) = match change.step.clone() {
            InboxStep::Claim { lease_end } => {
                self.status = InboxStatus::Claimed;
                self.claimed_by = actor;
                self.claimed_at = Some(change.now);
                self.claim_expires_at = Some(lease_end);
                return None;
            }
            InboxStep::Apply {
                plan_id,
                mutation_id,
            } => (InboxStatus::Applied, plan_id, mutation_id, None),
            InboxStep::Reject { reason } => (InboxStatus::Rejected, None, None, Some(reason)),
            InboxStep::Close {
                plan_id,
                mutation_id,
                reason,
            } => (InboxStatus::Closed, plan_id, mutation_id, reason),
        };
        self.status = status;
        self.closed_by = actor;
        self.closed_at = Some(change.now);
        self.linked_plan_id = plan_id;
        self.linked_mutation_id = mutation_id;
        self.rejection_reason = reason;
        None
    }
}

/// Which items a worklist holds. An empty filter matches every item.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct InboxFilter {
    pub statuses: Vec<InboxStatus>,
    pub claimed_by: Option<String>,
    pub suspected_subgraph: Option<String>,
    /// Matches a source reference or a piece of evidence.
    pub source_ref: Option<String>,
    pub since: Option<UtcMicros>,
    pub until: Option<UtcMicros>,
}

impl InboxFilter {
    pub fn matches(&self, item: &InboxItem) -> bool {
        let in_window = |at: UtcMicros| {
            self.since.is_none_or(|since| at >= since) && self.until.is_none_or(|until| at <= until)
        };
        (self.statuses.is_empty() || self.statuses.contains(&item.status))
            && (self.claimed_by.is_none() || self.claimed_by == item.claimed_by)
            && self
                .suspected_subgraph
                .as_ref()
                .is_none_or(|wanted| item.suspected_subgraphs.contains(wanted))
            && self.source_ref.as_ref().is_none_or(|wanted| {
                item.source_refs.contains(wanted) || item.evidence.contains(wanted)
            })
            && [Some(item.created_at), item.claimed_at, item.closed_at]
                .into_iter()
                .flatten()
                .any(in_window)
    }

    /// Keeps the `limit` items that changed last, newest first.
    pub fn newest(mut items: Vec<InboxItem>, limit: usize) -> Vec<InboxItem> {
        items.sort_by(|a, b| {
            let changed = |item: &InboxItem| {
                item.closed_at
                    .or(item.claimed_at)
                    .unwrap_or(item.created_at)
            };
            changed(b)
                .cmp(&changed(a))
                .then_with(|| a.item_id.cmp(&b.item_id))
        });
        items.truncate(limit);
        items
    }
}

pub trait InboxStore: Send + Sync {
    /// Adds an item. Its `item_id` must be new to its pot.
    fn add_inbox_item(&self, item: &InboxItem) -> Result<(), StoreError>;
    fn get_inbox_item(
        &self,
        pot_id: &PotId,
        item_id: &str,
    ) -> Result<Option<InboxItem>, StoreError>;
    /// Up to `limit` matching items, in the order of [`InboxFilter::newest`].
    fn list_inbox_items(
        &self,
        pot_id: &PotId,
        filter: &InboxFilter,
        limit: usize,
    ) -> Result<Vec<InboxItem>, StoreError>;
    /// Runs [`InboxItem::apply`] and stores the item in one transaction
    /// (INB-4). Returns the item as it is stored now, and the refusal if it did
    /// not change, or `None` when the pot has no such item.
    fn change_inbox_item(
        &self,
        pot_id: &PotId,
        item_id: &str,
        change: &InboxChange,
    ) -> Result<Option<(InboxItem, Option<InboxRefusal>)>, StoreError>;
}

// ---------------------------------------------------------------------------
// Resource Store & Hybrid Resource Index (BM25 + SQ8 dense windows)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceChunk {
    pub chunk_id: String,
    pub heading: Option<String>,
    pub body: String,
    pub ordinal: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceDocument {
    pub pot_id: PotId,
    pub slug: String,
    pub title: String,
    pub source_kind: String,
    pub source_ref: Option<String>,
    pub imported_at: UtcMicros,
    pub chunks: Vec<ResourceChunk>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceSummary {
    pub pot_id: PotId,
    pub slug: String,
    pub title: String,
    pub source_kind: String,
    pub source_ref: Option<String>,
    pub imported_at: UtcMicros,
    pub chunk_count: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResourceHit {
    pub pot_id: PotId,
    pub doc_slug: String,
    pub doc_title: String,
    pub chunk_id: String,
    pub heading: Option<String>,
    pub snippet: String,
    pub score: f64,
    pub lexical_rank: Option<usize>,
    pub semantic_rank: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceIndexStatus {
    pub pot_id: PotId,
    pub backend: String,
    pub document_count: usize,
    pub chunk_count: usize,
    pub indexed_windows: usize,
    pub pending_windows: usize,
    pub embedder_id: Option<String>,
}

pub trait ResourceStore: Send + Sync {
    fn import_resource(
        &self,
        doc: ResourceDocument,
        embedder: Option<&dyn Embedder>,
    ) -> Result<ResourceSummary, StoreError>;
    fn get_resource(
        &self,
        pot_id: &PotId,
        slug: &str,
    ) -> Result<Option<ResourceDocument>, StoreError>;
    fn list_resources(&self, pot_id: &PotId) -> Result<Vec<ResourceSummary>, StoreError>;
    fn remove_resource(&self, pot_id: &PotId, slug: &str) -> Result<bool, StoreError>;
}

pub trait ResourceIndex: Send + Sync {
    fn resource_index_status(&self, pot_id: &PotId) -> Result<ResourceIndexStatus, StoreError>;
    fn build_resource_index(
        &self,
        pot_id: &PotId,
        embedder: Option<&dyn Embedder>,
    ) -> Result<ResourceIndexStatus, StoreError>;
    fn rebuild_resource_index(
        &self,
        pot_id: &PotId,
        embedder: Option<&dyn Embedder>,
    ) -> Result<ResourceIndexStatus, StoreError>;
    fn search_resources(
        &self,
        pot_id: &PotId,
        query: &str,
        embedder: Option<&dyn Embedder>,
        limit: usize,
    ) -> Result<Vec<ResourceHit>, StoreError>;
}
