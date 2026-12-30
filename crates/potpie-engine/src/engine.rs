//! The engine and the operations on one pot.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use potpie_core::claims::{ClaimRow, UtcMicros};
use potpie_core::include::Include;
use potpie_core::inspection::{Overview, Walk};
use potpie_core::journal::RestoreMode;
use potpie_core::mutations::request_fingerprint;
use potpie_core::ontology::{GRAPH_CONTRACT_VERSION, ONTOLOGY_VERSION};
use potpie_core::protocol::requests::{
    DataPlaneStatusRequest, NeighborhoodRequest, ReadRequest, RecordRequest, ResolveRequest,
    SearchEntitiesRequest, SearchRequest,
};
use potpie_core::protocol::results::{
    AgentEnvelope, DataPlaneStatus, GraphEntitySearchResult, GraphReadResult, RecordReceipt,
};
use potpie_core::protocol::{
    BoundaryError, ErrorCategory, JsonMap, LifecycleState, Operation, OperationResult, Payload,
    RetryPosture, Safety,
};
use potpie_core::ranking::claim_similarity;
use potpie_core::search::{word_similarity, QueryWords};
use potpie_core::visibility::{Allowed, Origin};
use potpie_store::{
    claim_text_lowercase, Candidates, ClaimQueryFilter, Embedder, GraphCounts, GraphSlice,
    GraphStore, InboxStore, Lookup, Near, PlanStore, PotId, Reader, ResourceHit, ResourceIndex,
    ResourceStore, StoreError,
};
use serde_json::json;
use tokio::sync::Semaphore;

use crate::coordinator::{conflict_requirements, OperationCoordinator};
use crate::graph::ScopedGraph;
use crate::nudge::Told;
use crate::plans::{self, Ask, Commit, Plans, Written};
use crate::read::Question;
use crate::record::Prepared;
use crate::{
    entities, history, inbox, inspection, journal, quality, read, record, view, workbench,
};

const MAX_SIMILAR_CLAIMS: usize = 500;
/// Up to how many claims a question reads all of them (RET-4).
const READ_WHOLE: usize = 1_000;
/// How many claims the words of a question may bring in, and how many its
/// meaning. A long page takes twice its length of each.
const CANDIDATES: usize = 128;
const NEWEST_CANDIDATES: usize = 64;
/// The most that the items of one answer hold, as JSON (RET-7).
pub(crate) const MAX_ANSWER_BYTES: usize = 1_000_000;
/// How many pending claims a write embeds. It can find more than its own if an
/// earlier embedding failed, and leaves the rest to the next write.
const EMBED_ON_WRITE: usize = 256;

/// Combined trait object supertrait for local/remote resource stores + indexes.
pub trait ResourceBackend: ResourceStore + ResourceIndex + Send + Sync {}
impl<T: ResourceStore + ResourceIndex + Send + Sync> ResourceBackend for T {}

/// Returns the system time in microseconds since the Unix epoch.
pub fn now_utc_micros() -> UtcMicros {
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    UtcMicros((dur.as_secs() as i64) * 1_000_000 + (dur.subsec_micros() as i64))
}

/// The stores of an engine, and what it needs to compare texts.
pub struct Stores {
    /// Authoritative graph, mutation receipts, and journal.
    pub graph: Arc<dyn GraphStore>,
    /// Durable proposals and idempotency reservations for the same pots.
    pub plans: Arc<dyn PlanStore>,
    /// Without one, a query is compared by its words.
    pub embedder: Option<Arc<dyn Embedder>>,
    /// Optional queue for work that requires review.
    pub inbox: Option<Arc<dyn InboxStore>>,
    /// Optional document store and its retrieval index.
    pub resources: Option<Arc<dyn ResourceBackend>>,
    /// The name of the storage in a status.
    pub profile: &'static str,
}

/// An engine that a whole process shares. A clone shares everything.
///
/// It knows no current user and no active pot. [`Engine::pot`] opens a pot for
/// one caller.
#[derive(Clone)]
pub struct Engine {
    shared: Arc<Shared>,
    wake_embedder: Option<Arc<dyn Fn(PotId) + Send + Sync>>,
}

struct Shared {
    stores: Stores,
    coordinator: OperationCoordinator,
    /// One permit for each operation that runs on a blocking thread.
    slots: Semaphore,
    told: Told,
}

impl Engine {
    /// An engine that is ready.
    pub fn new(stores: Stores) -> Self {
        Self::starting(stores, LifecycleState::Ready)
    }

    /// An engine for a host that opens it for requests later.
    pub fn starting(stores: Stores, state: LifecycleState) -> Self {
        let cores = std::thread::available_parallelism().map_or(4, usize::from);
        Self {
            shared: Arc::new(Shared {
                stores,
                coordinator: OperationCoordinator::new(state),
                slots: Semaphore::new(cores * 2),
                told: Told::default(),
            }),
            wake_embedder: None,
        }
    }

    /// Notify the host after a commit instead of embedding inline. The host
    /// drains the pot's durable marks, including any left at restart (IDX-9).
    #[must_use]
    pub fn defer_embeddings(mut self, wake: impl Fn(PotId) + Send + Sync + 'static) -> Self {
        self.wake_embedder = Some(Arc::new(wake));
        self
    }

    /// Borrows the backends shared by all clones.
    pub fn stores(&self) -> &Stores {
        &self.shared.stores
    }

    /// Returns the coordinator used for admission and shutdown.
    pub fn coordinator(&self) -> &OperationCoordinator {
        &self.shared.coordinator
    }

    /// Opens the whole of a pot. The host has authorized `actor` for it.
    pub fn pot(&self, pot_id: PotId, actor: impl Into<Actor>) -> ScopedPot {
        ScopedPot {
            engine: self.clone(),
            reader: Reader {
                pot_id,
                allowed: None,
            },
            actor: actor.into(),
            admission: None,
        }
    }
}

/// Says whether a pot still takes an operation. It is asked in the turn of the
/// operation, when nothing that excludes it can run.
pub type Admission = Arc<dyn Fn(Operation) -> Result<(), BoundaryError> + Send + Sync>;

/// Who asks, and which source they write from.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Actor {
    /// Identity supplied by the authenticating host for attribution.
    pub id: String,
    /// Nothing if the host keeps no sources (`VIS-1`).
    pub origin: Option<Origin>,
}

impl From<&str> for Actor {
    fn from(id: &str) -> Self {
        Self {
            id: id.to_owned(),
            origin: None,
        }
    }
}

/// One caller's view of one pot.
#[derive(Clone)]
pub struct ScopedPot {
    engine: Engine,
    reader: Reader,
    actor: Actor,
    admission: Option<Admission>,
}

impl ScopedPot {
    /// Asks `admission` before each operation, because a host can retire a pot
    /// while an operation waits for its turn.
    #[must_use]
    pub fn admitted_by(mut self, admission: Admission) -> Self {
        self.admission = Some(admission);
        self
    }

    /// Restricts the view to `allowed`. A second call can only take more away
    /// (`VIS-3`).
    #[must_use]
    pub fn only(mut self, allowed: Allowed) -> Self {
        let both = match self.reader.allowed.take() {
            Some(before) => Arc::unwrap_or_clone(before).and(allowed),
            None => allowed,
        };
        self.reader.allowed = Some(Arc::new(both));
        self
    }

    /// Returns the fixed target of this handle.
    pub fn pot_id(&self) -> &PotId {
        &self.reader.pot_id
    }

    /// Gathers what is known about a task.
    pub async fn resolve(&self, request: ResolveRequest) -> Result<AgentEnvelope, BoundaryError> {
        match self.call(Payload::Resolve(request)).await? {
            OperationResult::Resolve(answer) => Ok(answer),
            _ => unreachable!("an operation has its own result"),
        }
    }

    /// Follows one lead.
    pub async fn search(&self, request: SearchRequest) -> Result<AgentEnvelope, BoundaryError> {
        match self.call(Payload::Search(request)).await? {
            OperationResult::Search(answer) => Ok(answer),
            _ => unreachable!("an operation has its own result"),
        }
    }

    /// Saves one thing that was learned.
    pub async fn record(&self, request: RecordRequest) -> Result<RecordReceipt, BoundaryError> {
        match self.call(Payload::Record(request)).await? {
            OperationResult::Record(receipt) => Ok(receipt),
            _ => unreachable!("an operation has its own result"),
        }
    }

    /// Reports backend readiness and graph statistics for this pot.
    pub async fn status(&self) -> Result<DataPlaneStatus, BoundaryError> {
        let request = DataPlaneStatusRequest::default();
        match self.call(Payload::DataPlaneStatus(request)).await? {
            OperationResult::DataPlaneStatus(status) => Ok(status),
            _ => unreachable!("an operation has its own result"),
        }
    }

    /// Runs one operation in its turn, off the async workers.
    ///
    /// An operation that has started runs to its end, also if its caller stops
    /// waiting. It keeps its locks until then.
    pub async fn call(&self, payload: Payload) -> Result<OperationResult, BoundaryError> {
        let operation = payload.operation();
        self.turn(operation, move |pot| pot.execute(payload)).await
    }

    /// The whole graph, up to the bounds of `INS-2`.
    pub async fn overview(&self, view: Overview) -> Result<GraphSlice, BoundaryError> {
        let read = move |pot: &Self| pot.seen().overview(&view);
        self.turn(Operation::GraphSlice, read).await
    }

    /// What a walk reaches.
    pub async fn neighborhood(&self, walk: Walk) -> Result<GraphSlice, BoundaryError> {
        let read = move |pot: &Self| pot.seen().neighborhood(&walk);
        self.turn(Operation::Neighborhood, read).await
    }

    /// Counts graph records visible to this reader.
    pub async fn counts(&self) -> Result<GraphCounts, BoundaryError> {
        let read = |pot: &Self| {
            let counts = pot.graph().counts(&pot.reader, now_utc_micros());
            counts.map_err(store_to_proto)
        };
        self.turn(Operation::DataPlaneStatus, read).await
    }

    /// The two counts in the explorer's pot list: entities and active claims.
    pub async fn totals(&self) -> Result<(usize, usize), BoundaryError> {
        self.turn(Operation::DataPlaneStatus, |pot| {
            pot.graph()
                .totals(&pot.reader, now_utc_micros())
                .map_err(store_to_proto)
        })
        .await
    }

    /// Runs `work` with the locks of `operation`.
    async fn turn<T: Send + 'static>(
        &self,
        operation: Operation,
        work: impl FnOnce(&Self) -> Result<T, BoundaryError> + Send + 'static,
    ) -> Result<T, BoundaryError> {
        let locks = conflict_requirements(operation, self.pot_id().as_str());
        let pot = self.clone();
        let running = tokio::spawn(async move {
            let shared = Arc::clone(&pot.engine.shared);
            let _turn = shared.coordinator.acquire(&locks).await.map_err(|_| {
                BoundaryError::new(
                    ErrorCategory::ProtocolTransport,
                    "daemon_draining",
                    "the engine is not accepting new operations",
                )
                .retry(RetryPosture::Safe)
            })?;
            // Taken after the locks, so whoever has a slot never waits for a
            // lock of someone who waits for a slot.
            let _slot = shared.slots.acquire().await.map_err(|_| stopped())?;
            let run = tokio::task::spawn_blocking(move || {
                if let Some(admission) = &pot.admission {
                    admission(operation)?;
                }
                work(&pot)
            });
            run.await.map_err(|_| stopped())?
        });
        running.await.map_err(|_| stopped())?
    }

    pub(crate) fn stores(&self) -> &Stores {
        self.engine.stores()
    }

    /// The store itself. It hides nothing, so only a write reads it.
    pub(crate) fn graph(&self) -> &dyn GraphStore {
        &*self.stores().graph
    }

    /// The graph as the reader sees it.
    pub(crate) fn seen(&self) -> ScopedGraph<'_> {
        ScopedGraph {
            store: self.graph(),
            reader: &self.reader,
        }
    }

    /// Who was nudged about what.
    pub(crate) fn told(&self) -> &Told {
        &self.engine.shared.told
    }

    pub(crate) fn actor(&self) -> &str {
        &self.actor.id
    }

    pub(crate) fn embedder(&self) -> Option<&dyn Embedder> {
        self.stores().embedder.as_deref()
    }

    /// Refuses what acts on the records of every source (`VIS-7`).
    fn check_scope(&self, operation: Operation) -> Result<(), BoundaryError> {
        let whole_pot = matches!(
            operation,
            Operation::ExportSnapshot
                | Operation::ImportSnapshot
                | Operation::ResetContext
                | Operation::RevertPreview
                | Operation::RollbackPreview
                | Operation::ApplyPreview
                | Operation::DisableRollback
                | Operation::RebuildCommits
                | Operation::Repair
                | Operation::ResourceIndexStatus
                | Operation::ResourceIndexBuild
                | Operation::ResourceIndexRebuild
                | Operation::InboxList
                | Operation::InboxShow
                | Operation::InboxClaim
                | Operation::InboxMarkApplied
                | Operation::InboxMarkRejected
                | Operation::InboxClose
        );
        if !self.is_restricted() || !whole_pot {
            return Ok(());
        }
        let error = scope_restricted("this operation needs access to every source of the pot");
        Err(error.detail("operation", operation.as_str()))
    }

    pub(crate) fn is_restricted(&self) -> bool {
        self.reader.allowed.is_some()
    }
}

pub(crate) const SCOPE_RESTRICTED: &str = "scope_restricted";

pub(crate) fn scope_restricted(message: &str) -> BoundaryError {
    BoundaryError::new(ErrorCategory::Authorization, SCOPE_RESTRICTED, message)
}

fn stopped() -> BoundaryError {
    BoundaryError::new(
        ErrorCategory::DaemonInternal,
        "daemon_internal_failure",
        "the operation stopped before its end",
    )
}

impl ScopedPot {
    /// Runs one operation on this thread, without waiting for its turn. The
    /// stores keep each write whole.
    pub fn execute(&self, payload: Payload) -> Result<OperationResult, BoundaryError> {
        let operation = payload.operation();
        self.check_scope(operation)?;
        self.answer(payload).map_err(|error| {
            // `PLN-8`. The store can have written before it failed.
            let is_write = operation.spec().safety != Safety::ContextRead;
            match is_write && error.code == INTERNAL_ERROR {
                true => outcome_unknown(error),
                false => error,
            }
        })
    }

    fn answer(&self, payload: Payload) -> Result<OperationResult, BoundaryError> {
        match payload {
            Payload::InboxAdd(request) => inbox::add(self.require_inbox()?, self.pot_id(), request)
                .map(OperationResult::InboxAdd),
            Payload::InboxList(request) => {
                inbox::list(self.require_inbox()?, self.pot_id(), &request)
                    .map(OperationResult::InboxList)
            }
            Payload::InboxShow(request) => {
                inbox::show(self.require_inbox()?, self.pot_id(), &request)
                    .map(OperationResult::InboxShow)
            }
            Payload::InboxClaim(request) => {
                inbox::claim(self.require_inbox()?, self.pot_id(), &request)
                    .map(OperationResult::InboxClaim)
            }
            Payload::InboxMarkApplied(request) => {
                inbox::mark_applied(self.require_inbox()?, self.pot_id(), &request)
                    .map(OperationResult::InboxMarkApplied)
            }
            Payload::InboxMarkRejected(request) => {
                inbox::mark_rejected(self.require_inbox()?, self.pot_id(), &request)
                    .map(OperationResult::InboxMarkRejected)
            }
            Payload::InboxClose(request) => {
                inbox::close(self.require_inbox()?, self.pot_id(), &request)
                    .map(OperationResult::InboxClose)
            }
            Payload::DataPlaneStatus(_) => self
                .data_plane_status()
                .map(OperationResult::DataPlaneStatus),
            Payload::Search(request) => self
                .read(Question::search(request)?)
                .map(OperationResult::Search),
            Payload::Resolve(request) => self
                .read(Question::resolve(request))
                .map(OperationResult::Resolve),
            Payload::Read(request) => self.read_view(request).map(OperationResult::Read),
            Payload::Record(request) => {
                let prepared = self.prepare_record(&request)?;
                let ask = Ask {
                    request: prepared.request.clone(),
                    ttl_seconds: None,
                    actor: self.actor(),
                    message: "record",
                    settle: None,
                };
                let written = self.write(&ask)?;
                let receipt = record::receipt(self.pot_id(), &prepared, written);
                Ok(OperationResult::Record(receipt))
            }
            Payload::Mutate(request) => {
                let ask = |request| Ask {
                    request,
                    ttl_seconds: None,
                    actor: self.actor(),
                    message: "mutate",
                    settle: None,
                };
                let answer = match plans::parse(self.pot_id(), &request.mutation, None) {
                    Ok(request) => {
                        let ask = ask(request);
                        let written = self.write(&ask)?;
                        self.writes().mutated(&ask.request.operations, written)
                    }
                    Err(refusal) => {
                        let written = plans::Written::Refused(refusal);
                        self.writes().mutated(&[], written)
                    }
                };
                Ok(OperationResult::Mutate(answer))
            }
            Payload::Propose(request) => {
                let writes = self.writes();
                let approved_by = request.approved_by.as_deref();
                let prepared = match plans::parse(self.pot_id(), &request.mutation, approved_by) {
                    Ok(parsed) => {
                        let ask = Ask {
                            request: parsed,
                            ttl_seconds: request.ttl_seconds,
                            actor: self.actor(),
                            message: "commit",
                            settle: None,
                        };
                        writes.prepare(&ask, false)?
                    }
                    Err(refusal) => Err(refusal),
                };
                writes.proposal(prepared).map(OperationResult::Propose)
            }
            Payload::Commit(request) => {
                let writes = self.writes();
                let Some(plan) = writes.find(&request.plan_id)? else {
                    let answer = plans::unknown_plan(self.pot_id(), request.plan_id);
                    return Ok(OperationResult::Commit(answer));
                };
                let approved_by = request.approved_by.as_deref();
                let commit = writes.commit(plan, approved_by, request.recover_stale)?;
                self.embed_written(&commit);
                let verify = request.verify;
                writes
                    .committed(commit, verify)
                    .map(OperationResult::Commit)
            }
            Payload::CommitStatus(request) => {
                let writes = self.writes();
                let Some(plan) = writes.find(&request.plan_id)? else {
                    let answer = plans::unknown_plan(self.pot_id(), request.plan_id);
                    return Ok(OperationResult::CommitStatus(answer));
                };
                let status = writes.status(plan)?;
                writes
                    .committed(status, false)
                    .map(OperationResult::CommitStatus)
            }
            Payload::Catalog(request) => {
                workbench::catalog(&request, self.match_mode()).map(OperationResult::Catalog)
            }
            Payload::Describe(request) => {
                workbench::describe(&request).map(OperationResult::Describe)
            }
            Payload::Neighborhood(request) => {
                inspection::neighborhood(&self.seen(), &request).map(OperationResult::Neighborhood)
            }
            Payload::History(request) => {
                history::history(&self.seen(), &*self.stores().plans, &request)
                    .map(OperationResult::History)
            }
            Payload::Quality(request) => {
                // Nobody can check the part of an index that they do not see.
                let broken = || match self.is_restricted() {
                    true => Ok(None),
                    false => self.broken_indexes().map(Some),
                };
                quality::quality(&self.seen(), &request, broken).map(OperationResult::Quality)
            }
            Payload::SearchEntities(request) => self
                .search_entities(&request)
                .map(OperationResult::SearchEntities),
            // The reference keeps two names for one read.
            Payload::Inspect(request) => {
                let request = NeighborhoodRequest {
                    entity_key: request.entity_key,
                    depth: request.depth,
                    direction: request.direction,
                    predicates: request.predicates,
                    limit: request.limit,
                };
                inspection::neighborhood(&self.seen(), &request).map(OperationResult::Inspect)
            }
            Payload::GraphSlice(request) => {
                inspection::whole(&self.seen(), &request).map(OperationResult::GraphSlice)
            }
            Payload::JournalStatus(_) => {
                journal::status(self.graph(), self.pot_id()).map(OperationResult::JournalStatus)
            }
            Payload::Commits(request) => {
                journal::commits(&self.seen(), &request).map(OperationResult::Commits)
            }
            Payload::CommitShow(request) => {
                journal::commit_show(&self.seen(), &request).map(OperationResult::CommitShow)
            }
            Payload::RevertPreview(request) => journal::preview(
                self.graph(),
                self.pot_id(),
                self.actor(),
                now_utc_micros(),
                RestoreMode::Revert,
                &request.commit_id,
                &request.expected_head,
            )
            .map(OperationResult::RevertPreview),
            Payload::RollbackPreview(request) => journal::preview(
                self.graph(),
                self.pot_id(),
                self.actor(),
                now_utc_micros(),
                RestoreMode::Rollback,
                &request.target_commit_id,
                &request.expected_head,
            )
            .map(OperationResult::RollbackPreview),
            Payload::ApplyPreview(request) => {
                let now = now_utc_micros();
                let applied = journal::apply(
                    self.graph(),
                    self.pot_id(),
                    self.actor(),
                    now,
                    &request.preview_id,
                );
                if applied.is_ok() {
                    // The restore has landed. What fails here stays pending.
                    let _ = self.embed_claims(usize::MAX);
                }
                journal::applied(applied).map(OperationResult::ApplyPreview)
            }
            Payload::DisableRollback(_) => journal::disable_rollback(self.graph(), self.pot_id())
                .map(OperationResult::DisableRollback),
            Payload::ExportSnapshot(request) => self
                .export_snapshot(&request)
                .map(OperationResult::ExportSnapshot),
            Payload::ImportSnapshot(request) => self
                .import_snapshot(request, self.actor())
                .map(OperationResult::ImportSnapshot),
            Payload::ResetContext(request) => self
                .reset_context(request.mutation_id, self.actor())
                .map(OperationResult::ResetContext),
            Payload::ResourceImport(request) => self
                .import_document(request, self.actor())
                .map(OperationResult::ResourceImport),
            Payload::ResourceGet(request) => {
                self.get_chunks(&request).map(OperationResult::ResourceGet)
            }
            Payload::ResourceList(request) => self
                .list_sections(&request)
                .map(OperationResult::ResourceList),
            Payload::ResourceRm(request) => self
                .delete_document(&request.doc, self.actor())
                .map(OperationResult::ResourceRm),
            Payload::ResourceStatus(_) => self.store_status().map(OperationResult::ResourceStatus),
            Payload::ResourceIndexStatus(_) => self
                .index_status()
                .map(OperationResult::ResourceIndexStatus),
            Payload::ResourceIndexBuild(request) => self
                .build_index(&request)
                .map(OperationResult::ResourceIndexBuild),
            Payload::ResourceIndexRebuild(request) => self
                .rebuild_index(request.doc.as_deref())
                .map(OperationResult::ResourceIndexRebuild),
            Payload::VerifyCommit(request) => self
                .writes()
                .verify(&request.plan_id)
                .map(OperationResult::VerifyCommit),
            Payload::RebuildCommits(_) => {
                journal::rebuild(self.graph(), self.pot_id()).map(OperationResult::RebuildCommits)
            }
            Payload::Repair(request) => self.repair(request.targets).map(OperationResult::Repair),
            Payload::Nudge(request) => self.nudge(request).map(OperationResult::Nudge),
            Payload::SubmitEvent(_) | Payload::SubmitArtifact(_) | Payload::ProcessingStatus(_) => {
                Err(not_ingesting())
            }
            other => Err(unregistered(other.operation().as_str())),
        }
    }

    /// A record that was saved before 2.1.0 keeps the ID that it had then
    /// (`REC-1`).
    fn prepare_record(&self, request: &RecordRequest) -> Result<Prepared, BoundaryError> {
        let prepared = record::prepare(self.pot_id(), request)?;
        let Some(earlier) = &prepared.earlier_id else {
            return Ok(prepared);
        };
        let owner = self.stores().plans.owner_of(self.pot_id(), earlier);
        let Some(owner) = owner.map_err(store_to_proto)? else {
            return Ok(prepared);
        };
        let before = RecordRequest {
            idempotency_key: Some(earlier.clone()),
            ..request.clone()
        };
        let before = record::prepare(self.pot_id(), &before)?;
        let is_same = owner.request_fingerprint.as_str() == request_fingerprint(&before.request);
        Ok(if is_same { before } else { prepared })
    }

    /// Brings up to `budget` pending claims up to date.
    pub(crate) fn embed_claims(&self, budget: usize) -> Result<(), StoreError> {
        let Some(embedder) = self.embedder() else {
            return Ok(());
        };
        let done = self.graph().embed_claims(self.pot_id(), embedder, budget);
        done.map(drop)
    }

    /// Forgets the vectors that another embedder made, and marks what needs new
    /// ones (`IDX-9`). It embeds nothing.
    pub fn take_over_vectors(&self) -> Result<(), StoreError> {
        let Some(embedder) = self.embedder() else {
            return Ok(());
        };
        let own = (embedder.embedder_id(), embedder.dimensions());
        let is_other = |bound: Option<(String, usize)>| {
            bound.is_some_and(|(id, size)| (id.as_str(), size) != own)
        };
        let pot_id = self.pot_id();
        if is_other(self.graph().claim_index_status(pot_id)?.embedder) {
            self.graph().rebuild_claim_index(pot_id)?;
        }
        if let Some(documents) = self.stores().resources.as_deref() {
            if is_other(documents.resource_index_status(pot_id)?.embedder) {
                documents.rebuild_resource_index(pot_id, None)?;
            }
        }
        Ok(())
    }

    /// Embeds up to `budget` claims and as many passages that wait for a
    /// vector. Says whether another call can do more.
    pub fn catch_up(&self, budget: usize) -> Result<bool, StoreError> {
        let Some(embedder) = self.embedder() else {
            return Ok(false);
        };
        let pot_id = self.pot_id();
        let claims = self.graph().embed_claims(pot_id, embedder, budget)?;
        let passages = match self.stores().resources.as_deref() {
            Some(documents) => documents.embed_pending(pot_id, embedder, budget)?,
            None => (0, 0),
        };
        Ok([claims, passages]
            .iter()
            .any(|(done, left)| *done > 0 && *left > 0))
    }

    /// Embeds what a commit wrote. The commit has landed, so a failure does not
    /// change its answer: the claims stay pending (`IDX-2`).
    fn embed_written(&self, commit: &Commit) {
        if !commit.landed() || self.embedder().is_none() {
            return;
        }
        if let Some(wake) = &self.engine.wake_embedder {
            wake(self.pot_id().clone());
        } else {
            let _ = self.embed_claims(EMBED_ON_WRITE);
        }
    }

    pub(crate) fn writes(&self) -> Plans<'_> {
        Plans {
            seen: self.seen(),
            graph: self.graph(),
            plans: &*self.stores().plans,
            pot_id: self.pot_id(),
            origin: self.actor.origin.as_ref(),
        }
    }

    /// Plans and commits in one call.
    pub(crate) fn write(&self, ask: &Ask<'_>) -> Result<Written, BoundaryError> {
        let written = self.writes().write(ask)?;
        if let Written::Ended(commit) = &written {
            self.embed_written(commit);
        }
        Ok(written)
    }

    /// How this runtime compares a query with a claim.
    fn match_mode(&self) -> &'static str {
        match self.embedder() {
            Some(_) => "vector",
            None => "lexical",
        }
    }

    /// Says how many claims a query finds only by their words until embedded.
    fn pending_claims(&self) -> Result<Option<String>, BoundaryError> {
        if self.embedder().is_none() || self.is_restricted() {
            return Ok(None);
        }
        let pending = self
            .graph()
            .pending_claim_count(self.pot_id())
            .map_err(store_to_proto)?;
        Ok((pending > 0).then(|| format!("{pending} claims wait for their vectors")))
    }

    /// Matches `DefaultGraphService.data_plane_status`.
    fn data_plane_status(&self) -> Result<DataPlaneStatus, BoundaryError> {
        let summary = self.seen().claim_summary()?;
        let stamp = |time: Option<UtcMicros>| time.map(UtcMicros::to_iso8601);
        let counts = [
            ("claims", summary.claims),
            ("entities", summary.entities),
            ("predicates", summary.predicates),
            ("invalidated", summary.invalidated),
        ];
        Ok(DataPlaneStatus {
            pot_id: self.pot_id().as_str().to_owned(),
            backend_profile: self.stores().profile.to_owned(),
            backend_ready: true,
            reader_backed_includes: Include::ALL.map(|one| one.as_str().to_owned()).into(),
            counts: counts.map(|(name, n)| (name.to_owned(), n as i64)).into(),
            freshness: JsonMap::from_iter([
                ("oldest".to_owned(), json!(stamp(summary.oldest))),
                ("newest".to_owned(), json!(stamp(summary.newest))),
                ("stamped_claims".to_owned(), json!(summary.stamped)),
            ]),
            quality: JsonMap::from_iter([
                (
                    "status".to_owned(),
                    json!(if summary.claims == 0 { "empty" } else { "ok" }),
                ),
                ("claim_count".to_owned(), json!(summary.claims)),
            ]),
            match_mode: self.match_mode().to_owned(),
            detail: self.pending_claims()?,
        })
    }

    /// Answers a `search` or a `resolve`. It reads the claims and embeds the
    /// query once for all families.
    fn read(&self, question: Question) -> Result<AgentEnvelope, BoundaryError> {
        let query = question.query.trim();
        let mut pool = read::Pool::default();
        // A drain may finish during scoring. Report what waited at the start
        // rather than hiding a gap that affected this answer (IDX-3).
        if self.embedder().is_some() && !query.is_empty() && !self.is_restricted() {
            pool.pending = self
                .graph()
                .pending_claim_count(self.pot_id())
                .map_err(store_to_proto)?;
        }
        let (mut claims, similar) = match question.claims() {
            Some(filter) if question.needs_exact_read() => {
                self.exact_claims(&filter, &question, &mut pool)?
            }
            Some(filter) => {
                let (found, similar) = self.candidates(&filter, query, question.max_items)?;
                pool.unread = found.allowed.saturating_sub(found.claims.len());
                (found.claims.into_iter().map(|one| one.0).collect(), similar)
            }
            None => Default::default(),
        };
        if let Some(least) = question.min_similarity {
            claims.retain(|claim| {
                let measured = similar.get(&claim.record_id);
                measured.is_some_and(|&measured| measured >= least)
            });
        }
        let passages = match question.passages() {
            Some(limit) => self.passages(query, question.document(), limit),
            None => Ok(Vec::new()),
        };
        let passages = passages.map_err(store_to_proto)?;
        let words = query.to_lowercase();
        let mut text = String::new();
        let similarity = |claim: &ClaimRow| {
            let measured = similar.get(&claim.record_id).copied();
            let quoted = !words.is_empty() && {
                claim_text_lowercase(claim, &mut text);
                text.contains(&words)
            };
            claim_similarity(measured, quoted)
        };
        Ok(read::answer(
            self.pot_id(),
            question,
            &claims,
            pool,
            similarity,
            &passages,
        ))
    }

    /// The claims that compete for an answer of `max_items`, and how close they
    /// are to the query, by record ID (RET-4).
    fn candidates(
        &self,
        filter: &ClaimQueryFilter,
        query: &str,
        max_items: usize,
    ) -> Result<(Candidates, BTreeMap<String, f64>), BoundaryError> {
        let budget = CANDIDATES.max(max_items.saturating_mul(2));
        let vector = self.embedder().map(|embedder| embedder.embed(query));
        let vector = vector.transpose().map_err(store_to_proto)?;
        let near = self.embedder().zip(vector.as_deref());
        let lookup = Lookup {
            words: &QueryWords::new(query),
            near: near.map(|(embedder, vector)| Near {
                embedder_id: embedder.embedder_id(),
                vector,
                limit: budget,
            }),
            whole: READ_WHOLE,
            by_words: budget,
            newest: NEWEST_CANDIDATES,
        };
        let found = self.seen().find_candidates(filter, &lookup)?;
        let similar = found.claims.iter().filter_map(|(claim, score)| {
            let score = f64::from((*score)?).clamp(0.0, 1.0);
            Some((claim.record_id.clone(), score))
        });
        let similar = similar.collect();
        Ok((found, similar))
    }

    /// The passages closest to a query, in the documents that the reader sees.
    fn passages(
        &self,
        query: &str,
        doc: Option<&str>,
        limit: usize,
    ) -> Result<Vec<ResourceHit>, StoreError> {
        let Some(store) = self.stores().resources.as_deref() else {
            return Ok(Vec::new());
        };
        let docs = match doc {
            Some(doc) => Some(vec![doc.to_owned()]),
            None if self.is_restricted() => Some(store.documents(self.pot_id())?),
            None => None,
        };
        let docs = docs.map(|docs| self.seen().seen_documents(docs));
        let docs = docs.transpose()?;
        let found = store.search_resources(
            self.pot_id(),
            query,
            docs.as_deref(),
            self.embedder(),
            limit,
        );
        let mut found = found?;
        // A document can be hidden while its passages are read (RET-6).
        let read = found.iter().map(|hit| hit.id.doc.as_str()).collect();
        let hidden = self.seen().hidden_documents(&read)?;
        found.retain(|hit| !hidden.contains(&hit.id.doc));
        Ok(found)
    }

    pub(crate) fn read_view(&self, request: ReadRequest) -> Result<GraphReadResult, BoundaryError> {
        let reading = match view::plan(request, self.match_mode())? {
            view::Plan::Read(reading) => reading,
            view::Plan::Refused(refused) => {
                return Ok(GraphReadResult {
                    match_mode: self.match_mode().to_owned(),
                    subgraph_versions: self.versions()?,
                    ..refused
                });
            }
        };
        let question = Question::view(reading.family(), &reading.request);
        let found = self.read(question)?;
        let versions = self.versions()?;
        reading.answer(&self.seen(), found, self.match_mode(), versions)
    }

    /// The revision that a write has to expect.
    fn versions(&self) -> Result<BTreeMap<String, i64>, BoundaryError> {
        let revision = self.seen().revision()?;
        Ok(BTreeMap::from([("_global".to_owned(), revision.0 as i64)]))
    }

    fn search_entities(
        &self,
        request: &SearchEntitiesRequest,
    ) -> Result<GraphEntitySearchResult, BoundaryError> {
        let search = entities::Search::new(request);
        let likeness = search.similarity_query();
        let mut pool = Vec::new();
        for filter in search.claims(now_utc_micros()) {
            if let (Some(query), Some(embedder)) = (likeness, self.embedder()) {
                let near = Near {
                    embedder_id: embedder.embedder_id(),
                    vector: &embedder.embed(query).map_err(store_to_proto)?,
                    limit: usize::MAX,
                };
                let found = if self.is_restricted() {
                    // A citation or scope can match only after redaction.
                    let mut found = self.seen().find_similar_claims(&filter, &near)?;
                    found.retain(|(claim, _)| search.wants(claim));
                    found
                } else {
                    self.graph()
                        .score_matching(
                            &self.reader,
                            &filter,
                            &near,
                            search.environment.as_deref(),
                            &|claim| search.wants(claim),
                        )
                        .map_err(store_to_proto)?
                };
                pool.extend(found.into_iter().map(|(claim, score)| entities::Scored {
                    claim,
                    score: f64::from(score.unwrap_or_default()).clamp(0.0, 1.0),
                }));
            } else {
                let mut add = |claim: ClaimRow| {
                    if search.wants(&claim) {
                        let score = likeness.map_or(0.0, |query| {
                            word_similarity(query, claim.fact.as_deref().unwrap_or_default())
                        });
                        pool.push(entities::Scored { claim, score });
                    }
                };
                if self.is_restricted() {
                    self.seen().find_claims(&filter)?.into_iter().for_each(add);
                } else {
                    self.graph()
                        .visit_claims(&self.reader, &filter, &mut add)
                        .map_err(store_to_proto)?;
                }
            }
        }
        let pool = search.pool(pool);
        let keys = search.keys(&pool);
        let labels = self.seen().entity_labels(&keys)?;
        let properties = self.seen().entity_properties(&keys)?;
        Ok(GraphEntitySearchResult {
            match_mode: self.match_mode().to_owned(),
            graph_contract_version: GRAPH_CONTRACT_VERSION.to_owned(),
            ontology_version: ONTOLOGY_VERSION.to_owned(),
            subgraph_versions: self.versions()?,
            ..search.answer(&pool, &labels, &properties)
        })
    }

    /// Rank in the store if its indexes cover the question. Otherwise read
    /// the claims and the similarities of the 500 nearest, by record ID.
    fn exact_claims(
        &self,
        filter: &ClaimQueryFilter,
        question: &Question,
        pool: &mut read::Pool,
    ) -> Result<(Vec<ClaimRow>, BTreeMap<String, f64>), BoundaryError> {
        // A walk can use the existing endpoint indexes without building
        // ranking records for every claim in an older pot.
        if let Some(paths) = question.walk_only() {
            let rows = self.graph().path_candidates(&self.reader, filter, &paths);
            let claims = self.seen().clean(rows).map_err(store_to_proto)?;
            return Ok((claims, BTreeMap::new()));
        }
        let query = question.query.trim();
        let embedder = self.embedder().filter(|_| !query.is_empty());
        let vector = embedder
            .map(|e| e.embed(query))
            .transpose()
            .map_err(store_to_proto)?;
        let near = embedder
            .zip(vector.as_deref())
            .map(|(embedder, vector)| Near {
                embedder_id: embedder.embedder_id(),
                vector,
                limit: MAX_SIMILAR_CLAIMS,
            });
        if !self.is_restricted() {
            if let Some(lookup) = question.exact_lookup(near) {
                let pages = self.graph().exact_pages(&self.reader, filter, &lookup);
                if let Some(pages) = pages.map_err(store_to_proto)? {
                    pool.pages = pages;
                    return Ok(Default::default());
                }
            }
        }
        let Some(near) = near else {
            return Ok((self.seen().find_claims(filter)?, BTreeMap::new()));
        };
        let mut similar = BTreeMap::new();
        let found = self.seen().find_similar_claims(filter, &near)?;
        let claims = found.into_iter().map(|(claim, score)| {
            let score = score.map(|score| f64::from(score).clamp(0.0, 1.0));
            similar.extend(score.map(|score| (claim.record_id.clone(), score)));
            claim
        });
        Ok((claims.collect(), similar))
    }

    fn require_inbox(&self) -> Result<&dyn InboxStore, BoundaryError> {
        self.stores().inbox.as_deref().ok_or_else(|| {
            BoundaryError::domain(
                "not_implemented",
                "Capability not implemented: graph.inbox.store — \
                 graph inbox persistence is not configured",
            )
            .detail("detail", "graph inbox persistence is not configured")
            .next_action("Use a host profile that wires GraphInboxStorePort.")
        })
    }
}

const INTERNAL_ERROR: &str = "internal_error";

/// A write that failed inside a store, and may have landed (`PLN-8`).
pub(crate) fn outcome_unknown(error: BoundaryError) -> BoundaryError {
    BoundaryError::new(
        ErrorCategory::Dependency,
        "write_outcome_unknown",
        format!("the write may have landed: {}", error.message),
    )
    .detail("outcome_unknown", true)
    .next_action("Look whether the change is there before you ask for it again.")
    .retry(RetryPosture::Unknown)
}

/// Maps a store failure to a protocol error with the corresponding retry guidance.
pub fn store_to_proto(err: StoreError) -> BoundaryError {
    match err {
        StoreError::VersionConflict { expected, actual } => BoundaryError::domain(
            "version_conflict",
            format!("expected revision {}, actual {}", expected.0, actual.0),
        ),
        StoreError::MutationExecutionReuse { mutation_id } => BoundaryError::domain(
            "mutation_execution_reuse",
            format!("mutation_id '{mutation_id}' already used with a different batch"),
        ),
        StoreError::IdempotencyConflict { key } => BoundaryError::domain(
            "idempotency_conflict",
            format!("idempotency key '{key}' is already owned by a different request"),
        ),
        StoreError::ResourceGuardActive { operation_id } => BoundaryError::domain(
            "resource_guard_active",
            format!("operation blocked by active resource guard '{operation_id}'"),
        ),
        StoreError::NotFound(msg) => BoundaryError::domain("not_found", msg),
        StoreError::Validation(msg) | StoreError::Lifecycle(msg) | StoreError::Snapshot(msg) => {
            BoundaryError::domain("validation_error", msg)
        }
        StoreError::Journal(refusal) => BoundaryError::domain(refusal.code, refusal.message),
        StoreError::Document(refusal) => {
            let error = BoundaryError::domain(refusal.code, refusal.message);
            let error = match refusal.detail {
                Some(detail) => error.detail("detail", detail),
                None => error,
            };
            match refusal.next_action {
                Some(action) => error.next_action(action),
                None => error,
            }
        }
        StoreError::EmbedderMismatch { expected, actual } => BoundaryError::domain(
            "embedder_mismatch",
            format!(
                "vector index is bound to embedder '{expected}', but active embedder is '{actual}'"
            ),
        )
        .detail("expected", expected)
        .detail("actual", actual)
        .next_action("Run `potpie resource index rebuild` (or reindex) after switching embedders")
        .retry(RetryPosture::Unsafe),
        StoreError::Internal(msg) => unavailable(INTERNAL_ERROR, msg),
    }
}

/// A host that turns events into claims answers these itself.
fn not_ingesting() -> BoundaryError {
    BoundaryError::new(
        ErrorCategory::Dependency,
        "unavailable",
        "this host does not process events",
    )
    .next_action("Record what the event says with `potpie record`, or use a managed host.")
}

fn unregistered(operation: &str) -> BoundaryError {
    BoundaryError::protocol(
        "operation_unknown",
        "the requested operation is not registered",
    )
    .detail("operation", operation)
}

/// The engine cannot answer now, and the same request may be sent again.
fn unavailable(code: &str, message: impl Into<String>) -> BoundaryError {
    BoundaryError::new(ErrorCategory::EngineLifecycle, code, message).retry(RetryPosture::Safe)
}

/// A pot in memory, for the tests of this crate.
#[cfg(test)]
pub(crate) fn memory_pot() -> ScopedPot {
    use potpie_store::memory::{
        MemoryGraphStore, MemoryInboxStore, MemoryPlanStore, MemoryResourceStore,
    };
    use potpie_store::HashEmbedder;
    let engine = Engine::new(Stores {
        graph: Arc::new(MemoryGraphStore::new()),
        plans: Arc::new(MemoryPlanStore::new()),
        embedder: Some(Arc::new(HashEmbedder::default())),
        inbox: Some(Arc::new(MemoryInboxStore::new())),
        resources: Some(Arc::new(MemoryResourceStore::new())),
        profile: "memory",
    });
    engine.pot("pot".into(), "test")
}
