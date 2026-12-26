//! The storage contract that every Potpie store implements.
//!
//! **Owns:** the graph, plan, resource and vector traits, their errors, the
//! shared write (`delta`) and restore rules, and the `Embedder` interface. With
//! the `test-support` feature it also has the memory store, which every other
//! store is compared with, and the conformance suite every store must pass.
//!
//! **May depend on:** `potpie-core`.
//!
//! **Must never touch:** a concrete driver (LMDB, SQLite, Postgres, FalkorDB),
//! the engine or user policy. `spec/rust-port/interfaces.md` §5 is the contract.

#![forbid(unsafe_code)]

#[cfg(any(test, feature = "test-support"))]
pub mod conformance;
pub mod delta;
mod hash;
#[cfg(any(test, feature = "test-support"))]
pub mod memory;
pub mod restore;

pub use hash::HashEmbedder;

use std::borrow::Cow;
use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

use delta::Delta;
use restore::{AppliedRestore, CommitFilter, CommitPage, RestoreRequest};

use potpie_core::claims::{ClaimInterval, ClaimRow, UtcMicros};
use potpie_core::document::{self, DocumentError, Imported, Manifest, ResourceId, Source};
use potpie_core::fts::{split_embedding_windows, EMBED_WINDOW_CHARS, EMBED_WINDOW_OVERLAP_CHARS};
use potpie_core::inbox::refuse_change;
pub use potpie_core::inbox::{InboxRefusal, InboxStatus};
use potpie_core::inspection::{Drawn, Overview, Walk};
use potpie_core::journal::{
    AccessLevel, CommitHeader, JournalError, JournalState, ResourceGuard, RestorePlan,
    RestorePreview,
};
use potpie_core::mutations::{batch_fingerprint, MutationBatch, MutationRisk};
use potpie_core::ontology::EntityLabel;
use potpie_core::search::QueryWords;
use potpie_core::snapshot::SnapshotV2;
use potpie_core::visibility::{Allowed, Origin};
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
    #[error("not found: {0}")]
    NotFound(String),
    #[error("validation error: {0}")]
    Validation(String),
    #[error("claim lifecycle error: {0}")]
    Lifecycle(String),
    #[error("snapshot error: {0}")]
    Snapshot(String),
    #[error(transparent)]
    Journal(#[from] JournalError),
    #[error(transparent)]
    Document(#[from] DocumentError),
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
    /// a pot's `vectors.sq8` file exceeds `mb * 1024 * 1024` bytes, a scan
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
    /// The source that the write comes from (`VIS-1`). Nothing if the host
    /// keeps no sources.
    #[serde(default)]
    pub from: Option<Origin>,
    pub required_access: Option<AccessLevel>,
    pub committed_at: Option<UtcMicros>,
}

/// Whose view of a pot a read takes. Every store applies it to each record
/// that it reads (`VIS-4`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reader {
    pub pot_id: PotId,
    /// The sources that the reader may see, or nothing for everything.
    pub allowed: Option<Arc<Allowed>>,
}

impl Reader {
    /// Whoever sees the whole pot, such as a write that checks its claims.
    pub fn whole(pot_id: &PotId) -> Self {
        Self {
            pot_id: pot_id.clone(),
            allowed: None,
        }
    }

    /// Whether the reader sees the record with these properties (`VIS-2`).
    pub fn sees(&self, properties: &BTreeMap<String, serde_json::Value>) -> bool {
        let allowed = self.allowed.as_ref();
        allowed.is_none_or(|allowed| allowed.shows(properties))
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ClaimQueryFilter {
    pub subgraph: Option<String>,
    pub predicates: Vec<String>,
    pub subject_keys: Vec<String>,
    pub object_keys: Vec<String>,
    pub environment: Option<String>,
    /// Only claims that hold at this moment. Without it, every claim that
    /// nothing retracted or superseded, whenever it holds (`CLM-9`).
    pub active_at: Option<UtcMicros>,
    /// Also claims that `active_at` or its absence would leave out.
    pub include_invalidated: bool,
    pub include_retired: bool,
    pub limit: Option<usize>,
}

impl ClaimQueryFilter {
    /// Whether a claim with these times passes (`CLM-9`).
    pub fn allows(&self, interval: ClaimInterval) -> bool {
        self.include_invalidated
            || match self.active_at {
                Some(at) => interval.is_active_at(at),
                None => interval.invalid_at.is_none(),
            }
    }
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

impl<'a> From<&'a ClaimRow> for ClaimFacts<'a> {
    fn from(claim: &'a ClaimRow) -> Self {
        Self {
            subject_key: (&claim.subject_key).into(),
            predicate: (&claim.predicate).into(),
            object_key: (&claim.object_key).into(),
            interval: claim.interval,
            retired: claim.retired,
        }
    }
}

impl ClaimSummary {
    /// Reads each claim once.
    pub fn of<'a>(
        claims: impl IntoIterator<Item = Result<ClaimFacts<'a>, StoreError>>,
    ) -> Result<Self, StoreError> {
        let mut counts = ClaimCounter::default();
        for claim in claims {
            let claim = claim?;
            if claim.retired {
                continue;
            }
            counts.count(claim.interval);
            counts
                .entities
                .extend([claim.subject_key, claim.object_key]);
            counts.predicates.insert(claim.predicate);
        }
        Ok(counts.finish())
    }
}

/// Counts a stream of claims. Only distinct names outlive a row.
#[derive(Default)]
pub struct ClaimCounter<'a> {
    summary: ClaimSummary,
    entities: HashSet<Cow<'a, str>>,
    predicates: HashSet<Cow<'a, str>>,
}

impl ClaimCounter<'_> {
    fn count(&mut self, interval: ClaimInterval) {
        let summary = &mut self.summary;
        summary.claims += 1;
        summary.invalidated += u64::from(interval.invalid_at.is_some());
        if let Some(start) = interval.valid_at {
            summary.stamped += 1;
            summary.oldest = Some(summary.oldest.map_or(start, |oldest| oldest.min(start)));
            summary.newest = summary.newest.max(Some(start));
        }
    }

    pub fn observe(&mut self, claim: &ClaimRow) {
        if claim.retired {
            return;
        }
        self.count(claim.interval);
        for key in [&claim.subject_key, &claim.object_key] {
            if !self.entities.contains(key.as_str()) {
                self.entities.insert(Cow::Owned(key.clone()));
            }
        }
        if !self.predicates.contains(claim.predicate.as_str()) {
            self.predicates.insert(Cow::Owned(claim.predicate.clone()));
        }
    }

    pub fn finish(self) -> ClaimSummary {
        ClaimSummary {
            entities: self.entities.len() as u64,
            predicates: self.predicates.len() as u64,
            ..self.summary
        }
    }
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
    /// It was committed, and a reset or a restore took the commit back.
    Undone,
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
            Self::Undone => "undone",
        }
    }

    /// Whether the plan ended and the pot has nothing of it. Its idempotency
    /// key is then free for a new plan (`IdempotencyKeyV2.tla`).
    pub const fn has_failed(self) -> bool {
        matches!(self, Self::Conflict | Self::Expired | Self::Undone)
    }

    /// Whether the plan was written, also if that was undone since.
    pub const fn has_landed(self) -> bool {
        matches!(self, Self::Committed | Self::Undone)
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
// Storage Traits
// ---------------------------------------------------------------------------

/// Everything that one graph store does.
pub trait GraphStore:
    GraphMutationDoor
    + ClaimQuery
    + ClaimIndex
    + GraphInspection
    + GraphAnalytics
    + GraphSnapshot
    + GraphJournal
{
}

impl<T> GraphStore for T where
    T: GraphMutationDoor
        + ClaimQuery
        + ClaimIndex
        + GraphInspection
        + GraphAnalytics
        + GraphSnapshot
        + GraphJournal
{
}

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
        provenance: Option<&ProvenanceContext>,
    ) -> Result<AppliedMutation, StoreError>;
}

/// Hints for an anchored read. Unlike an inspection this has no per-hop
/// limit. The caller applies the exact path and citation rules afterwards.
pub struct ClaimPaths {
    pub roots: Vec<String>,
    pub steps: usize,
    pub outward: bool,
    pub inward: bool,
    /// A required environment, trimmed and lowercased, if any.
    pub environment: Option<String>,
}

pub trait ClaimQuery: Send + Sync {
    fn find_claims(
        &self,
        reader: &Reader,
        filter: &ClaimQueryFilter,
    ) -> Result<Vec<ClaimRow>, StoreError>;

    /// May omit claims that no path can reach. Never split a read into
    /// separate transactions for its hops (RET-6).
    fn path_candidates(
        &self,
        reader: &Reader,
        filter: &ClaimQueryFilter,
        _paths: &ClaimPaths,
    ) -> Result<Vec<ClaimRow>, StoreError> {
        self.find_claims(reader, filter)
    }

    /// Visits the same rows in unspecified order, in one read. The visitor
    /// runs inside the read and must not call a store or wait for a lock.
    fn visit_claims(
        &self,
        reader: &Reader,
        filter: &ClaimQueryFilter,
        visit: &mut dyn FnMut(ClaimRow),
    ) -> Result<(), StoreError> {
        self.find_claims(reader, filter)?
            .into_iter()
            .for_each(visit);
        Ok(())
    }

    /// The claims with these record IDs, also the ended and the retired ones.
    /// An ID that the pot does not have is left out.
    fn claims_by_id(
        &self,
        reader: &Reader,
        record_ids: &[String],
    ) -> Result<Vec<ClaimRow>, StoreError>;

    fn entity_labels(
        &self,
        reader: &Reader,
        keys: &[EntityKey],
    ) -> Result<BTreeMap<EntityKey, Vec<EntityLabel>>, StoreError>;

    fn entity_properties_many(
        &self,
        reader: &Reader,
        keys: &[EntityKey],
    ) -> Result<BTreeMap<EntityKey, BTreeMap<String, serde_json::Value>>, StoreError>;
}

pub trait GraphInspection: Send + Sync {
    /// The entities and claims that a walk reaches. An entity that the pot
    /// does not have gives an empty slice.
    fn neighborhood(&self, reader: &Reader, walk: &Walk) -> Result<GraphSlice, StoreError>;

    /// The whole pot, up to the bounds of `INS-2`.
    fn overview(&self, reader: &Reader, view: &Overview) -> Result<GraphSlice, StoreError>;
}

pub trait GraphAnalytics: Send + Sync {
    /// What the reader sees in the pot. A claim is active until its end has
    /// come at `at` (`CLM-9`), also if it has not begun.
    fn counts(&self, reader: &Reader, at: UtcMicros) -> Result<GraphCounts, StoreError>;
    /// Just the visible entities and active claims, without grouping them.
    fn totals(&self, reader: &Reader, at: UtcMicros) -> Result<(usize, usize), StoreError> {
        let counts = self.counts(reader, at)?;
        Ok((counts.entity_count, counts.active_claim_count))
    }
    /// The labels of every entity, for a repair (`FIX-2`).
    fn all_labels(&self, pot_id: &PotId) -> Result<Vec<(EntityKey, Vec<EntityLabel>)>, StoreError>;
    /// Compares every index with the claims, in one transaction, and returns
    /// how many of its keys differ. With `repair` it also makes those again
    /// (`FIX-1`).
    fn check_indexes(
        &self,
        pot_id: &PotId,
        repair: bool,
    ) -> Result<BTreeMap<String, usize>, StoreError>;
    /// Sums up the claims of a pot where they are stored.
    fn claim_summary(&self, reader: &Reader) -> Result<ClaimSummary, StoreError>;
}

pub trait GraphSnapshot: Send + Sync {
    fn export_snapshot(&self, pot_id: &PotId) -> Result<SnapshotV2, StoreError>;

    /// Writes the same JSON and returns the entity and claim counts. A store
    /// can stream in snapshot order instead of materializing the graph. The
    /// caller publishes the file only after the write and flush both succeed.
    fn write_snapshot(
        &self,
        pot_id: &PotId,
        out: &mut dyn std::io::Write,
    ) -> Result<(usize, usize), StoreError> {
        let graph = self.export_snapshot(pot_id)?;
        serde_json::to_writer(out, &graph).map_err(|e| StoreError::Snapshot(e.to_string()))?;
        Ok((graph.entities.len(), graph.claims.len()))
    }

    /// Merges a snapshot. With `execution`, a repeated call finds its receipt
    /// before anything else is checked, and writes nothing.
    fn import_snapshot(
        &self,
        pot_id: &PotId,
        snapshot: &SnapshotV2,
        expected_version: Revision,
        execution: Option<(&MutationId, &Fingerprint)>,
        provenance: Option<&ProvenanceContext>,
    ) -> Result<AppliedMutation, StoreError>;
}

pub trait GraphJournal: Send + Sync {
    fn journal_status(&self, pot_id: &PotId) -> Result<JournalState, StoreError>;
    /// Whether commits outlive the process.
    fn is_durable(&self) -> bool;
    /// There is no way back (JRN-7).
    fn disable_rollback(&self, pot_id: &PotId) -> Result<JournalState, StoreError>;
    fn set_resource_guard(
        &self,
        pot_id: &PotId,
        guard: Option<ResourceGuard>,
    ) -> Result<(), StoreError>;
    /// Commits, newest first (JRN-8).
    fn list_commits(
        &self,
        pot_id: &PotId,
        filter: &CommitFilter<'_>,
    ) -> Result<CommitPage, StoreError>;
    /// A commit and what it changed.
    fn get_commit(
        &self,
        pot_id: &PotId,
        commit_id: &str,
    ) -> Result<Option<(CommitHeader, Delta)>, StoreError>;
    /// Shows a restore without writing it (JRN-5).
    fn create_restore_preview(
        &self,
        pot_id: &PotId,
        request: &RestoreRequest<'_>,
    ) -> Result<(RestorePreview, RestorePlan), StoreError>;
    /// Writes the restore that a preview showed, once (JRN-6).
    fn apply_restore_preview(
        &self,
        pot_id: &PotId,
        preview_id: &str,
        actor: &str,
        host: &str,
        now: UtcMicros,
    ) -> Result<AppliedRestore, StoreError>;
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

/// How far the vectors of a pot's claims are.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ClaimIndexStatus {
    /// The changed claims whose vectors are not up to date.
    pub pending: usize,
    /// The ID and the size of the embedder that the vectors are from.
    pub embedder: Option<(String, usize)>,
}

/// What claims are compared with.
#[derive(Debug, Clone, Copy)]
pub struct Near<'a> {
    pub embedder_id: &'a str,
    pub vector: &'a [f32],
    /// How many of the closest claims get a similarity.
    pub limit: usize,
}

/// What a question looks for among the claims that its filter allows (`RET-4`).
#[derive(Debug, Clone, Copy)]
pub struct Lookup<'a> {
    pub words: &'a QueryWords,
    pub near: Option<Near<'a>>,
    /// Up to this many allowed claims, all of them are candidates.
    pub whole: usize,
    /// How many candidates the words may add.
    pub by_words: usize,
    /// How many of the newest claims are candidates.
    pub newest: usize,
}

#[derive(Debug, Clone, Default)]
pub struct Candidates {
    pub claims: Vec<(ClaimRow, Option<f32>)>,
    /// How many claims the filter allows.
    pub allowed: usize,
}

impl Candidates {
    /// Whether every allowed claim is a candidate.
    pub fn is_whole(&self) -> bool {
        self.claims.len() >= self.allowed
    }
}

/// The vectors of a pot's claims (`IDX-1` to `IDX-8`).
///
/// A write marks what it changes as pending in its own transaction, so a store
/// needs no call here to stay correct.
pub trait ClaimIndex: Send + Sync {
    fn claim_index_status(&self, pot_id: &PotId) -> Result<ClaimIndexStatus, StoreError>;

    /// A search needs the backlog, not the identity of the stored embedder.
    fn pending_claim_count(&self, pot_id: &PotId) -> Result<usize, StoreError> {
        Ok(self.claim_index_status(pot_id)?.pending)
    }

    /// Brings up to `budget` pending claims up to date, and returns how many it
    /// did and how many are left.
    fn embed_claims(
        &self,
        pot_id: &PotId,
        embedder: &dyn Embedder,
        budget: usize,
    ) -> Result<(usize, usize), StoreError>;

    /// Marks every claim as pending and forgets the vectors and their embedder.
    fn rebuild_claim_index(&self, pot_id: &PotId) -> Result<(), StoreError>;

    /// The claims that [`ClaimQuery::find_claims`] finds, and how close each is
    /// to `near`. A pending claim has no similarity, and neither has one that is
    /// not among the closest.
    fn find_similar_claims(
        &self,
        reader: &Reader,
        filter: &ClaimQueryFilter,
        near: &Near<'_>,
    ) -> Result<Vec<(ClaimRow, Option<f32>)>, StoreError>;

    /// As `find_similar_claims`, keeping only the rows that `wants` accepts.
    /// Entity search scores every row (FND-4), so it can discard unwanted
    /// claims before reading their vectors. A top-k search must filter later.
    /// `environment` is a required, folded name implied by `wants`.
    fn score_matching(
        &self,
        reader: &Reader,
        filter: &ClaimQueryFilter,
        near: &Near<'_>,
        _environment: Option<&str>,
        wants: &dyn Fn(&ClaimRow) -> bool,
    ) -> Result<Vec<(ClaimRow, Option<f32>)>, StoreError> {
        let mut found = self.find_similar_claims(reader, filter, near)?;
        found.retain(|(row, _)| wants(row));
        Ok(found)
    }

    /// The claims that should compete for an answer (`RET-4` to `RET-6`).
    fn find_candidates(
        &self,
        reader: &Reader,
        filter: &ClaimQueryFilter,
        lookup: &Lookup<'_>,
    ) -> Result<Candidates, StoreError>;
}

/// The text that the vector of a claim is made from.
pub fn claim_text(claim: &ClaimRow) -> String {
    let parts = [
        Some(claim.subject_key.as_str()),
        Some(claim.predicate.as_str()),
        Some(claim.object_key.as_str()),
        claim.fact.as_deref(),
        claim.description.as_deref(),
        claim.environment.as_deref(),
    ];
    let parts: Vec<_> = parts.into_iter().flatten().collect();
    parts.join(" ")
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
// Documents and their hybrid index (BM25 + SQ8 windows)
// ---------------------------------------------------------------------------

/// What the index holds of one document after a write.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Indexed {
    pub chunks: usize,
    pub windows: usize,
    /// The windows that have no vector yet.
    pub pending: usize,
    /// The chunks that left the index, also the ones that changed.
    pub removed_chunks: usize,
}

/// One chunk that a search found.
#[derive(Debug, Clone, PartialEq)]
pub struct ResourceHit {
    pub id: ResourceId,
    pub section_title: String,
    pub label: String,
    pub source_ref: Option<String>,
    pub snippet: String,
    pub chars: usize,
    pub score: f64,
    pub lexical_rank: Option<usize>,
    pub semantic_rank: Option<usize>,
    /// The cosine of the best window, if the vectors found the chunk.
    pub similarity: Option<f64>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ResourceIndexStatus {
    pub documents: usize,
    pub chunks: usize,
    pub windows: usize,
    pub pending: usize,
    /// The embedder that made the vectors, and their size.
    pub embedder: Option<(String, usize)>,
}

/// The texts of a pot's documents (`DOC-1` to `DOC-8`).
///
/// `at` is the revision of the graph when a document changes.
pub trait ResourceStore: Send + Sync {
    /// Where the texts are, if they outlive the process.
    fn location(&self) -> Option<String>;

    fn documents(&self, pot_id: &PotId) -> Result<Vec<String>, StoreError>;

    /// One revision of a document, or the current one.
    fn manifest(
        &self,
        pot_id: &PotId,
        doc: &str,
        revision: Option<u32>,
    ) -> Result<Option<Manifest>, StoreError>;

    /// The texts of chunks that a manifest of their revision names. An ID
    /// without a revision means the current one.
    fn texts(&self, pot_id: &PotId, ids: &[ResourceId]) -> Result<Vec<Option<String>>, StoreError>;

    /// Stores and indexes the revision that [`document::import`] makes.
    fn import(
        &self,
        pot_id: &PotId,
        doc: &str,
        source: Source,
        at: Revision,
    ) -> Result<(Imported, Indexed), StoreError>;

    /// Says that the claims about `revision` are marked (`DOC-5`).
    fn reviewed(&self, pot_id: &PotId, doc: &str, revision: u32) -> Result<(), StoreError>;

    fn remove(&self, pot_id: &PotId, doc: &str, at: Revision) -> Result<bool, StoreError>;

    /// Removes the documents that last changed before the reset that landed at
    /// `landed`, and returns how many (`DOC-8`).
    fn purge(&self, pot_id: &PotId, landed: Revision) -> Result<usize, StoreError>;

    /// Every revision of every document, oldest first.
    fn export(&self, pot_id: &PotId) -> Result<Documents, StoreError>;

    /// Refuses documents that differ from the stored ones (`DOC-6`).
    fn check_publish(&self, pot_id: &PotId, documents: &Documents) -> Result<(), StoreError>;

    /// Stores the documents of a snapshot that landed at `landed` (`DOC-8`).
    fn publish(
        &self,
        pot_id: &PotId,
        documents: &Documents,
        landed: Revision,
    ) -> Result<(), StoreError>;
}

/// Every revision of some documents, by their slug.
pub type Documents = BTreeMap<String, Vec<document::Revision>>;

pub trait ResourceIndex: Send + Sync {
    fn resource_index_status(&self, pot_id: &PotId) -> Result<ResourceIndexStatus, StoreError>;

    /// Embeds up to `budget` pending windows, and returns how many it embedded
    /// and how many are left.
    fn embed_pending(
        &self,
        pot_id: &PotId,
        embedder: &dyn Embedder,
        budget: usize,
    ) -> Result<(usize, usize), StoreError>;

    /// Makes the index of one document, or of all, from the texts again. The
    /// vectors are pending after it.
    fn rebuild_resource_index(
        &self,
        pot_id: &PotId,
        doc: Option<&str>,
    ) -> Result<Vec<(String, Indexed)>, StoreError>;

    /// The passages closest to `query`, in all documents or in `docs`.
    fn search_resources(
        &self,
        pot_id: &PotId,
        query: &str,
        docs: Option<&[String]>,
        embedder: Option<&dyn Embedder>,
        limit: usize,
    ) -> Result<Vec<ResourceHit>, StoreError>;
}

/// The text that a chunk's vectors are made from, in windows.
pub fn embedding_windows(title: &str, label: &str, body: &str) -> Vec<String> {
    let whole = format!("{title}\n{label}\n{body}");
    split_embedding_windows(&whole, EMBED_WINDOW_CHARS, EMBED_WINDOW_OVERLAP_CHARS)
}
