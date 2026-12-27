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
//!
//! # Check the vector width before indexing
//!
//! Store the [`Embedder::embedder_id`] with the vectors. A query must use the
//! same model, even when two models produce vectors of the same length.
//!
//! ```
//! use potpie_store::{Embedder, HashEmbedder};
//!
//! let model = HashEmbedder::new(64);
//! let vectors = model.embed_batch(&["retry budget", "queue depth"])?;
//! assert_eq!(vectors.len(), 2);
//! assert_eq!(vectors[0], model.embed("retry budget")?);
//! assert_eq!(vectors[1].len(), model.dimensions());
//! # Ok::<(), potpie_store::StoreError>(())
//! ```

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
use potpie_core::include::Include;
use potpie_core::inspection::{Drawn, Overview, Walk};
use potpie_core::journal::{
    AccessLevel, CommitHeader, JournalError, JournalState, ResourceGuard, RestorePlan,
    RestorePreview,
};
use potpie_core::mutations::{batch_fingerprint, MutationBatch, MutationRisk};
use potpie_core::ontology::EntityLabel;
use potpie_core::ranking::{FreshnessPreference, ScoreBreakdown};
use potpie_core::search::QueryWords;
use potpie_core::snapshot::SnapshotV2;
use potpie_core::visibility::{Allowed, Origin};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Stable identity of a pot across renames.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct PotId(pub String);

impl PotId {
    /// Borrows the pot ID.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl From<&str> for PotId {
    fn from(s: &str) -> Self {
        Self(s.to_string())
    }
}

/// Identity of a write used to look up its receipt.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct MutationId(pub String);

impl MutationId {
    /// Borrows the mutation ID.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl From<&str> for MutationId {
    fn from(s: &str) -> Self {
        Self(s.to_string())
    }
}

/// Identity of a proposal in the plan store.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct PlanId(pub String);

impl PlanId {
    /// Borrows the plan ID.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl From<&str> for PlanId {
    fn from(s: &str) -> Self {
        Self(s.to_string())
    }
}

/// Canonical identity of an entity within the graph.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct EntityKey(pub String);

impl EntityKey {
    /// Borrows the canonical key.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl From<&str> for EntityKey {
    fn from(s: &str) -> Self {
        Self(s.to_string())
    }
}

/// Digest for comparing requests or prepared batches.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Fingerprint(pub String);

impl Fingerprint {
    /// Borrows the digest text.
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
/// Graph version used for conditional writes.
#[serde(transparent)]
pub struct Revision(pub u64);

/// Reason a backend refused or could not complete an operation.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum StoreError {
    /// The pot changed since the caller read it.
    #[error("version conflict: expected {expected:?}, actual {actual:?}")]
    VersionConflict {
        /// Revision the caller based the write on.
        expected: Revision,
        /// Revision found by the transaction.
        actual: Revision,
    },
    /// An existing receipt describes another batch.
    #[error("mutation_id {mutation_id:?} was already executed with a different batch fingerprint")]
    MutationExecutionReuse {
        /// ID already used by a different write.
        mutation_id: String,
    },
    /// A different request owns this retry key.
    #[error("idempotency key {key:?} is already owned by a request with a different fingerprint")]
    IdempotencyConflict {
        /// Reserved key supplied by the caller.
        key: String,
    },
    /// A resource operation blocks the requested change.
    #[error("resource guard {operation_id:?} is active; operation blocked")]
    ResourceGuardActive {
        /// Operation holding the guard.
        operation_id: String,
    },
    /// The requested record does not exist.
    #[error("not found: {0}")]
    NotFound(String),
    /// The input violates a store precondition.
    #[error("validation error: {0}")]
    Validation(String),
    /// The proposed claim history is invalid.
    #[error("claim lifecycle error: {0}")]
    Lifecycle(String),
    /// An export or import violates snapshot rules.
    #[error("snapshot error: {0}")]
    Snapshot(String),
    /// The journal rejected the change.
    #[error(transparent)]
    Journal(#[from] JournalError),
    /// Resource validation or lookup failed.
    #[error(transparent)]
    Document(#[from] DocumentError),
    /// Query and index vectors come from incompatible embedders.
    #[error("embedder mismatch: index bound to {expected:?}, active embedder is {actual:?}")]
    EmbedderMismatch {
        /// Identity bound to the index.
        expected: String,
        /// Identity supplied by the active embedder.
        actual: String,
    },
    /// Unexpected backend failure.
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
    /// Defer synchronization for imports. SQLite documents can lose recent
    /// commits on power failure even after the graph store synchronizes.
    Bulk,
}

/// Configuration for bounded per-pot storage handles (e.g. LMDB uses 3 FDs/pot
/// and requires dynamic map_size growth on Windows).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocalStoreOptions {
    /// When the local backend must flush writes to disk.
    pub durability: DurabilityMode,
    /// Target number of cached handles per store. Busy handles can push the cache above it.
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
    /// This transaction made the change.
    Applied,
    /// An earlier transaction made the same change.
    Replayed,
}

/// Counts saved with a successful graph write.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct MutationResult {
    /// Entity rows written.
    pub entities_written: usize,
    /// Claim rows written.
    pub claims_written: usize,
    /// Claim intervals ended by this write.
    pub claims_closed: usize,
    /// Associated journal entry, if recorded.
    pub commit_id: Option<String>,
}

/// Outcome of an atomic write or its replay.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppliedMutation {
    /// Whether this call wrote or reused a receipt.
    pub disposition: WriteDisposition,
    /// Graph version produced by the original write.
    pub revision: Revision,
    /// Counts and journal identity of the original write.
    pub result: MutationResult,
}

/// Persisted proof that a batch ran in a pot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MutationReceipt {
    /// Pot in which the change landed.
    pub pot_id: PotId,
    /// Write identity used for retry lookup.
    pub mutation_id: MutationId,
    /// Digest of the applied batch.
    pub batch_fingerprint: Fingerprint,
    /// Version immediately after the write.
    pub revision: Revision,
    /// Original change counts and commit identity.
    pub result: MutationResult,
}

/// Result of checking a write identity before a retry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MutationExecutionLookup {
    /// No receipt exists for this mutation.
    NotFound,
    /// Matching receipt for a completed write.
    Found(MutationReceipt),
    /// The mutation ID belongs to different content.
    FingerprintMismatch {
        /// Digest stored in the receipt.
        expected: Fingerprint,
        /// Digest supplied by the caller.
        actual: Fingerprint,
    },
}

/// Batch and identity supplied to the atomic write.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PreparedMutation {
    /// Optional identifier for replay protection.
    pub mutation_id: Option<MutationId>,
    /// Changes ready to persist.
    pub batch: MutationBatch,
    /// Digest of these exact changes.
    pub batch_fingerprint: Fingerprint,
}

impl PreparedMutation {
    /// Computes the batch fingerprint together with the prepared write.
    pub fn from_batch(mutation_id: Option<MutationId>, batch: MutationBatch) -> Self {
        let fp = Fingerprint(batch_fingerprint(&batch));
        Self {
            mutation_id,
            batch,
            batch_fingerprint: fp,
        }
    }
}

/// Attribution and journal policy supplied by the host.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProvenanceContext {
    /// System responsible for the change.
    pub source_system: Option<String>,
    /// Identifier within the originating system.
    pub source_ref: Option<String>,
    /// User to credit for the write.
    pub actor_user_id: Option<String>,
    /// Interface used to submit the change.
    pub actor_surface: Option<String>,
    /// Human explanation for the journal.
    pub message: Option<String>,
    /// Kind of operation that caused the write.
    pub origin: Option<String>,
    /// The source that the write comes from (`VIS-1`). Nothing if the host
    /// keeps no sources.
    #[serde(default)]
    pub from: Option<Origin>,
    /// Minimum access needed to undo the change.
    pub required_access: Option<AccessLevel>,
    /// Instant to record for the commit.
    pub committed_at: Option<UtcMicros>,
}

/// Whose view of a pot a read takes. Every store applies it to each record
/// that it reads (`VIS-4`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reader {
    /// Pot whose records this reader can access.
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

/// Constraints on a claim lookup within a reader's scope.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ClaimQueryFilter {
    /// Restrict to one partition.
    pub subgraph: Option<String>,
    /// Allowed relations, or an empty list for all.
    pub predicates: Vec<String>,
    /// Allowed subjects, or an empty list for all.
    pub subject_keys: Vec<String>,
    /// Allowed objects, or an empty list for all.
    pub object_keys: Vec<String>,
    /// Restrict to one deployment context.
    pub environment: Option<String>,
    /// Only claims that hold at this moment. Without it, every claim that
    /// nothing retracted or superseded, whenever it holds (`CLM-9`).
    pub active_at: Option<UtcMicros>,
    /// Also claims that `active_at` or its absence would leave out.
    pub include_invalidated: bool,
    /// Also return rows marked retired.
    pub include_retired: bool,
    /// Maximum rows to return, if specified.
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

/// Stored entity with its identity and attributes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GraphEntity {
    /// Canonical lookup key.
    pub key: EntityKey,
    /// Store identity of this row.
    pub record_id: String,
    /// Ontology types assigned to the entity.
    pub labels: Vec<EntityLabel>,
    /// Stored attributes including provenance.
    pub properties: BTreeMap<String, serde_json::Value>,
}

/// Entities and assertions returned together.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct GraphSlice {
    /// Entity rows included in the slice.
    pub entities: Vec<GraphEntity>,
    /// Claim rows included in the slice.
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

/// Graph statistics for a reader at a given instant.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphCounts {
    /// Number of visible entities.
    pub entity_count: usize,
    /// Number of claims valid at the requested instant.
    pub active_claim_count: usize,
    /// Number of claims across the selected history.
    pub total_claim_count: usize,
    /// Counts grouped by entity type.
    pub entities_by_label: BTreeMap<String, usize>,
    /// Counts grouped by relation.
    pub claims_by_predicate: BTreeMap<String, usize>,
}

/// The claims of one pot, without the retired ones.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ClaimSummary {
    /// Number of non-retired claims.
    pub claims: u64,
    /// The entities that a claim names.
    pub entities: u64,
    /// Number of distinct relations.
    pub predicates: u64,
    /// The claims that something ended, even if the end is still ahead.
    pub invalidated: u64,
    /// The claims with a start.
    pub stamped: u64,
    /// Earliest known validity start.
    pub oldest: Option<UtcMicros>,
    /// Latest known validity start.
    pub newest: Option<UtcMicros>,
}

/// The part of a stored claim that [`ClaimSummary`] reads.
#[derive(Debug, Deserialize)]
pub struct ClaimFacts<'a> {
    /// Originating entity to count.
    #[serde(borrow)]
    pub subject_key: Cow<'a, str>,
    /// Relationship to count.
    #[serde(borrow)]
    pub predicate: Cow<'a, str>,
    /// Target entity to count.
    #[serde(borrow)]
    pub object_key: Cow<'a, str>,
    /// Times used for history statistics.
    pub interval: ClaimInterval,
    /// Whether to exclude the row from the summary.
    pub retired: bool,
}

/// Sees the facts of a claim, and can read the whole row.
pub type FactVisitor<'a> = dyn FnMut(&ClaimFacts<'_>, &dyn Fn() -> Result<ClaimRow, StoreError>) -> Result<(), StoreError>
    + 'a;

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

    /// Adds one non-retired claim to the running totals.
    pub fn observe(&mut self, claim: &ClaimFacts<'_>) {
        if claim.retired {
            return;
        }
        self.count(claim.interval);
        for key in [&claim.subject_key, &claim.object_key] {
            if !self.entities.contains(key.as_ref()) {
                self.entities.insert(Cow::Owned(key.to_string()));
            }
        }
        if !self.predicates.contains(claim.predicate.as_ref()) {
            let predicate = claim.predicate.to_string();
            self.predicates.insert(Cow::Owned(predicate));
        }
    }

    /// Returns totals with distinct entity and predicate counts.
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
    /// The proposal passed validation.
    #[default]
    Validated,
    /// Waits for an approval.
    ReviewRequired,
    /// A caller has started to write it.
    Committing,
    /// The mutation has a successful receipt.
    Committed,
    /// The plan no longer agrees with graph state.
    Conflict,
    /// The commit deadline passed.
    Expired,
    /// It was committed, and a reset or a restore took the commit back.
    Undone,
}

impl PlanStatus {
    /// Returns the persisted plan state name.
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

/// Identity and time of an explicit sign-off.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanApproval {
    /// Actor who authorized the change.
    pub approved_by: String,
    /// Instant the actor approved it.
    pub approved_at: UtcMicros,
}

/// A stored plan. Its change is stored apart from it, because the change never
/// changes again ([`PlanStore::change`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanRecord {
    /// Identifier used to inspect and commit this proposal.
    pub plan_id: PlanId,
    /// Destination pot.
    pub pot_id: PotId,
    /// Execution identity to use when committing.
    pub mutation_id: MutationId,
    /// Caller key for repeated proposals.
    pub idempotency_key: Option<String>,
    /// Whether the plan owns its idempotency key.
    pub reserves_idempotency: bool,
    /// Digest of the semantic request before resolution.
    pub request_fingerprint: Fingerprint,
    /// Digest of the exact changes to commit.
    pub batch_fingerprint: Fingerprint,
    /// Current stage of the proposal.
    pub status: PlanStatus,
    /// Review level assigned during validation.
    pub risk: MutationRisk,
    /// Sign-off, if recorded.
    pub approval: Option<PlanApproval>,
    /// The revision of the pot that the change was settled against.
    pub expected_revision: Revision,
    /// Revision produced by a successful commit.
    pub committed_revision: Option<Revision>,
    /// Who asked for the write, and what the journal says about it.
    pub provenance: ProvenanceContext,
    /// Instant the proposal was created.
    pub created_at: UtcMicros,
    /// Deadline for committing the proposal.
    pub expires_at: UtcMicros,
    /// When the plan was started, or else when its status last changed.
    pub updated_at: UtcMicros,
}

impl PlanRecord {
    /// What the journal says about the write of the plan. Its time is the start
    /// of the plan, also for a caller that takes it over.
    pub fn write_provenance(&self) -> ProvenanceContext {
        ProvenanceContext {
            committed_at: Some(self.updated_at),
            ..self.provenance.clone()
        }
    }

    /// The plan after its change landed.
    pub fn landed_at(&self, revision: Revision) -> Self {
        Self {
            status: PlanStatus::Committed,
            committed_revision: Some(revision),
            ..self.clone()
        }
    }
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

/// Atomic graph writes and recovery by mutation receipt.
pub trait GraphMutationDoor: Send + Sync {
    /// Reads the current revision for a conditional write.
    fn current_version(&self, pot_id: &PotId) -> Result<Revision, StoreError>;

    /// Distinguishes a matching receipt from an unused ID or different batch.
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
    /// Starting entity keys for the traversal.
    pub roots: Vec<String>,
    /// Maximum number of hops.
    pub steps: usize,
    /// Follow edges from subject to object.
    pub outward: bool,
    /// Follow edges from object to subject.
    pub inward: bool,
    /// A required environment, trimmed and lowercased, if any.
    pub environment: Option<String>,
}

/// Claim and entity reads constrained by the reader's permissions.
pub trait ClaimQuery: Send + Sync {
    /// Returns visible claims that satisfy the filter.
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

    /// Visits the facts of the same rows, as [`ClaimQuery::visit_claims`] does.
    /// The second argument of the visitor reads the whole row, which costs much
    /// more than its facts.
    fn visit_facts(
        &self,
        reader: &Reader,
        filter: &ClaimQueryFilter,
        visit: &mut FactVisitor<'_>,
    ) -> Result<(), StoreError> {
        for claim in self.find_claims(reader, filter)? {
            visit(&(&claim).into(), &|| Ok(claim.clone()))?;
        }
        Ok(())
    }

    /// The claims with these record IDs, also the ended and the retired ones.
    /// An ID that the pot does not have is left out.
    fn claims_by_id(
        &self,
        reader: &Reader,
        record_ids: &[String],
    ) -> Result<Vec<ClaimRow>, StoreError>;

    /// Fetches labels for the requested visible entities.
    fn entity_labels(
        &self,
        reader: &Reader,
        keys: &[EntityKey],
    ) -> Result<BTreeMap<EntityKey, Vec<EntityLabel>>, StoreError>;

    /// Fetches attributes for the requested visible entities.
    fn entity_properties_many(
        &self,
        reader: &Reader,
        keys: &[EntityKey],
    ) -> Result<BTreeMap<EntityKey, BTreeMap<String, serde_json::Value>>, StoreError>;
}

/// Bounded views of graph neighborhoods and whole pots.
pub trait GraphInspection: Send + Sync {
    /// The entities and claims that a walk reaches. An entity that the pot
    /// does not have gives an empty slice.
    fn neighborhood(&self, reader: &Reader, walk: &Walk) -> Result<GraphSlice, StoreError>;

    /// The whole pot, up to the bounds of `INS-2`.
    fn overview(&self, reader: &Reader, view: &Overview) -> Result<GraphSlice, StoreError>;
}

/// Graph statistics and consistency checks.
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

/// Portable graph export and import operations.
pub trait GraphSnapshot: Send + Sync {
    /// Exports the requested graph as a versioned snapshot.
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

/// Journal metadata, commit history, and restore operations.
pub trait GraphJournal: Send + Sync {
    /// Reads the current head, generations, and restore limits.
    fn journal_status(&self, pot_id: &PotId) -> Result<JournalState, StoreError>;
    /// Whether commits outlive the process.
    fn is_durable(&self) -> bool;
    /// There is no way back (JRN-7).
    fn disable_rollback(&self, pot_id: &PotId) -> Result<JournalState, StoreError>;
    /// Sets the active resource operation or clears it with `None`.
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

/// Durable proposals and ownership of retry keys.
pub trait PlanStore: Send + Sync {
    /// Looks up a proposal by pot and plan ID.
    fn get(&self, pot_id: &PotId, plan_id: &PlanId) -> Result<Option<PlanRecord>, StoreError>;
    /// Returns the proposals for one pot.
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

    /// Adds a new plan, writes its change to `graph` and marks the plan as
    /// committed, all in one transaction (`PLN-12`). It returns the plan as it
    /// landed, or the owner of its key as [`PlanStore::add`] does.
    ///
    /// `None` means that this store does not keep `graph` too, and nothing is
    /// stored. The errors are those of [`PlanStore::add`] and of
    /// [`GraphMutationDoor::compare_and_apply`]. A refusal stores nothing either.
    fn add_and_apply(
        &self,
        _graph: &dyn GraphStore,
        _plan: &PlanRecord,
        _mutation: &PreparedMutation,
    ) -> Result<Option<PlanRecord>, StoreError> {
        Ok(None)
    }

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
    /// Model identity that must match the indexed vectors.
    pub embedder_id: &'a str,
    /// Query vector in the index's embedding space.
    pub vector: &'a [f32],
    /// How many of the closest claims get a similarity.
    pub limit: usize,
}

/// What a question looks for among the claims that its filter allows (`RET-4`).
#[derive(Debug, Clone, Copy)]
pub struct Lookup<'a> {
    /// Distinct query terms for lexical matches.
    pub words: &'a QueryWords,
    /// Optional vector search and its result bound.
    pub near: Option<Near<'a>>,
    /// Up to this many allowed claims, all of them are candidates.
    pub whole: usize,
    /// How many candidates the words may add.
    pub by_words: usize,
    /// How many of the newest claims are candidates.
    pub newest: usize,
}

/// Pool of claims to rank after applying visibility and lookup limits.
#[derive(Debug, Clone, Default)]
pub struct Candidates {
    /// Selected rows with similarity when measured.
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

/// An exact read of active claims (RET-5). A service scope has both canonical
/// names for code and literal starting keys for the topology walk.
pub struct ExactLookup<'a> {
    pub families: &'a [Include],
    pub open: bool,
    pub services: Vec<String>,
    pub topology: Option<ClaimPaths>,
    pub query: &'a str,
    pub near: Option<Near<'a>>,
    pub freshness: FreshnessPreference,
    pub limit: usize,
}

/// Before applying the shared page budget or merging overlapping families.
pub struct ClaimPage {
    pub matches: usize,
    pub distinct: usize,
    pub best: Vec<RankedClaim>,
}

pub struct RankedClaim {
    pub claim: ClaimRow,
    pub score: f64,
    pub breakdown: ScoreBreakdown,
    pub has_words: bool,
}

/// The vectors of a pot's claims (`IDX-1` to `IDX-8`).
///
/// A write marks what it changes as pending in its own transaction, so a store
/// needs no call here to stay correct.
pub trait ClaimIndex: Send + Sync {
    /// Reports vector coverage and the model bound to the pot.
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

    /// Return an exact page per claim family, or `None` to rank full rows in
    /// the engine. The vector cutoff applies to the filter, before the scope.
    fn exact_pages(
        &self,
        _reader: &Reader,
        _filter: &ClaimQueryFilter,
        _lookup: &ExactLookup<'_>,
    ) -> Result<Option<BTreeMap<Include, ClaimPage>>, StoreError> {
        Ok(None)
    }
}

fn claim_texts(claim: &ClaimRow) -> impl Iterator<Item = &str> {
    let parts = [
        Some(claim.subject_key.as_str()),
        Some(claim.predicate.as_str()),
        Some(claim.object_key.as_str()),
        claim.fact.as_deref(),
        claim.description.as_deref(),
        claim.environment.as_deref(),
    ];
    parts.into_iter().flatten()
}

/// The text that the vector of a claim is made from.
pub fn claim_text(claim: &ClaimRow) -> String {
    let parts: Vec<_> = claim_texts(claim).collect();
    parts.join(" ")
}

/// Puts [`claim_text`] in lowercase into `text`, whose memory a caller can use
/// for one claim after another.
pub fn claim_text_lowercase(claim: &ClaimRow, text: &mut String) {
    text.clear();
    for (at, part) in claim_texts(claim).enumerate() {
        if at > 0 {
            text.push(' ');
        }
        if part.is_ascii() {
            let start = text.len();
            text.push_str(part);
            text[start..].make_ascii_lowercase();
        } else {
            // Not letter by letter, because a sigma at the end of a word has a
            // form of its own. The space between two parts ends a word.
            text.push_str(&part.to_lowercase());
        }
    }
}

/// Converts text into vectors of a fixed width for one model identity.
pub trait Embedder: Send + Sync {
    /// Stable model + dimension identifier (e.g. `"hash:v1:384"` or
    /// `"onnx:sentence-transformers/all-MiniLM-L6-v2:384"`). Persisted alongside
    /// vectors so incompatible vector spaces are never silently mixed.
    fn embedder_id(&self) -> &str;
    /// Number of components in each vector.
    fn dimensions(&self) -> usize;
    /// Encodes one text or returns a model error.
    fn embed(&self, text: &str) -> Result<Vec<f32>, StoreError>;
    /// Encodes inputs in order. The default calls `embed` for each input.
    fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, StoreError> {
        texts.iter().map(|t| self.embed(t)).collect()
    }
}

// ---------------------------------------------------------------------------
// Inbox Store (Graph V2 staging queue)
// ---------------------------------------------------------------------------

/// Review item and its lease and resolution history.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InboxItem {
    /// Identity used to claim or resolve the item.
    pub item_id: String,
    /// Pot that owns the queue.
    pub pot_id: PotId,
    /// Current review stage.
    pub status: InboxStatus,
    /// Short explanation for the reviewer.
    pub summary: String,
    /// Additional context for the decision.
    pub details: Option<String>,
    /// Material supporting the report.
    pub evidence: Vec<String>,
    /// Locations cited by the reporter.
    pub source_refs: Vec<String>,
    /// Partitions likely to need correction.
    pub suspected_subgraphs: Vec<String>,
    /// Actor who submitted the report.
    pub created_by: serde_json::Map<String, serde_json::Value>,
    /// Time the report entered the queue.
    pub created_at: UtcMicros,
    /// Actor who last took the lease.
    pub claimed_by: Option<String>,
    /// Time the lease began.
    pub claimed_at: Option<UtcMicros>,
    /// Deadline after which another actor may claim the item.
    pub claim_expires_at: Option<UtcMicros>,
    /// Actor who resolved the item.
    pub closed_by: Option<String>,
    /// Time of the final decision.
    pub closed_at: Option<UtcMicros>,
    /// Proposal associated with the decision.
    pub linked_plan_id: Option<String>,
    /// Execution associated with the decision.
    pub linked_mutation_id: Option<String>,
    /// Explanation for declining the report.
    pub rejection_reason: Option<String>,
}

/// One actor's attempt to move an item on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InboxChange {
    /// Principal attempting the transition.
    pub actor: String,
    /// Reference time for lease checks.
    pub now: UtcMicros,
    /// Transition the actor requests.
    pub step: InboxStep,
}

/// Action to perform on an open inbox item.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InboxStep {
    /// Takes the item, or renews the actor's own claim, until `lease_end`.
    Claim {
        /// Exclusive end of the review lease.
        lease_end: UtcMicros,
    },
    /// Mark the report as applied.
    Apply {
        /// Proposal that addressed the report.
        plan_id: Option<String>,
        /// Write that addressed the report.
        mutation_id: Option<String>,
    },
    /// Decline the report with an explanation.
    Reject {
        /// Explanation to retain with the decision.
        reason: String,
    },
    /// Finish review without marking the item applied.
    Close {
        /// Related proposal, if any.
        plan_id: Option<String>,
        /// Related write, if any.
        mutation_id: Option<String>,
        /// Optional explanation for closure.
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
    /// Review stages to include.
    pub statuses: Vec<InboxStatus>,
    /// Restrict to items claimed by this actor.
    pub claimed_by: Option<String>,
    /// Restrict to reports naming this partition.
    pub suspected_subgraph: Option<String>,
    /// Matches a source reference or a piece of evidence.
    pub source_ref: Option<String>,
    /// Inclusive start of the window for creation, claim, or closure.
    pub since: Option<UtcMicros>,
    /// Inclusive end of the window for creation, claim, or closure.
    pub until: Option<UtcMicros>,
}

impl InboxFilter {
    /// Checks all supplied filters. At least one recorded timestamp must fall
    /// within the window, even when the item was created before it began.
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

/// Review queue with conditional lease and resolution changes.
pub trait InboxStore: Send + Sync {
    /// Adds an item. Its `item_id` must be new to its pot.
    fn add_inbox_item(&self, item: &InboxItem) -> Result<(), StoreError>;
    /// Reads a single report by pot and item ID.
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
    /// Number of searchable passages.
    pub chunks: usize,
    /// Number of text windows for vector search.
    pub windows: usize,
    /// The windows that have no vector yet.
    pub pending: usize,
    /// The chunks that left the index, also the ones that changed.
    pub removed_chunks: usize,
}

/// One chunk that a search found.
#[derive(Debug, Clone, PartialEq)]
pub struct ResourceHit {
    /// Passage URI for fetching the full text.
    pub id: ResourceId,
    /// Heading that contains this passage.
    pub section_title: String,
    /// Display label of the passage.
    pub label: String,
    /// Origin of the imported text.
    pub source_ref: Option<String>,
    /// Excerpt for display.
    pub snippet: String,
    /// Character count of the passage.
    pub chars: usize,
    /// Combined retrieval score.
    pub score: f64,
    /// Position in the text results, if found.
    pub lexical_rank: Option<usize>,
    /// Position in the vector results, if found.
    pub semantic_rank: Option<usize>,
    /// The cosine of the best window, if the vectors found the chunk.
    pub similarity: Option<f64>,
}

/// Coverage of a pot's document retrieval index.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ResourceIndexStatus {
    /// Number of indexed documents.
    pub documents: usize,
    /// Number of indexed passages.
    pub chunks: usize,
    /// Number of windows for vector retrieval.
    pub windows: usize,
    /// Windows still awaiting vectors.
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

    /// Lists current document identifiers in the pot.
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

    /// Removes a document at the supplied graph revision and reports whether it existed.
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

/// Lexical and vector retrieval over indexed document passages.
pub trait ResourceIndex: Send + Sync {
    /// Reports indexed document counts and outstanding vector work.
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
