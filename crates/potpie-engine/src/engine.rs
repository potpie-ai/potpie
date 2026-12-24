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
use potpie_core::search::word_similarity;
use potpie_core::visibility::{Allowed, Origin};
use potpie_protocol::requests::{
    DataPlaneStatusRequest, NeighborhoodRequest, ReadRequest, RecordRequest, ResolveRequest,
    SearchEntitiesRequest, SearchRequest,
};
use potpie_protocol::results::{
    AgentEnvelope, DataPlaneStatus, GraphEntitySearchResult, GraphReadResult, RecordReceipt,
};
use potpie_protocol::{
    BoundaryError, ErrorCategory, JsonMap, LifecycleState, Operation, OperationResult,
    OperationSet, Payload, RetryPosture, Safety,
};
use potpie_store_api::delta::Change;
use potpie_store_api::{
    ClaimQueryFilter, Embedder, GraphCounts, GraphSlice, GraphStore, InboxStore, PlanStore, PotId,
    Reader, ResourceHit, ResourceIndex, ResourceStore, StoreError, VectorIndex,
};
use roaring::RoaringBitmap;
use serde_json::json;
use sha2::{Digest, Sha256};
use tokio::sync::Semaphore;

use crate::coordinator::{conflict_requirements, OperationCoordinator};
use crate::graph::ScopedGraph;
use crate::plans::{self, Ask, Commit, Plans, Written};
use crate::read::Question;
use crate::record::Prepared;
use crate::{
    entities, history, inbox, inspection, journal, quality, read, record, view, workbench,
};

/// The least similarity of a claim that contains the query word for word.
const QUOTED_SIMILARITY: f64 = 0.85;
const MAX_SIMILAR_CLAIMS: usize = 500;

/// Combined trait object supertrait for local/remote resource stores + indexes.
pub trait ResourceBackend: ResourceStore + ResourceIndex + Send + Sync {}
impl<T: ResourceStore + ResourceIndex + Send + Sync> ResourceBackend for T {}

/// Stable 32-bit vector slot ID for a claim row (`claim_key` + `record_id`).
pub fn claim_vector_id(claim: &ClaimRow) -> u32 {
    let mut hasher = Sha256::new();
    hasher.update(claim.claim_key.as_bytes());
    hasher.update(b"\0");
    hasher.update(claim.record_id.as_bytes());
    let d = hasher.finalize();
    u32::from_le_bytes([d[0], d[1], d[2], d[3]])
}

fn claim_embedding_text(claim: &ClaimRow) -> String {
    let mut out = String::with_capacity(128);
    out.push_str(&claim.subject_key);
    out.push(' ');
    out.push_str(&claim.predicate);
    out.push(' ');
    out.push_str(&claim.object_key);
    if let Some(ref fact) = claim.fact {
        out.push(' ');
        out.push_str(fact);
    }
    if let Some(ref desc) = claim.description {
        out.push(' ');
        out.push_str(desc);
    }
    if let Some(ref env) = claim.environment {
        out.push(' ');
        out.push_str(env);
    }
    out
}

pub fn now_utc_micros() -> UtcMicros {
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    UtcMicros((dur.as_secs() as i64) * 1_000_000 + (dur.subsec_micros() as i64))
}

/// The stores of an engine, and what it needs to compare texts.
pub struct Stores {
    pub graph: Arc<dyn GraphStore>,
    pub plans: Arc<dyn PlanStore>,
    pub vectors: Arc<dyn VectorIndex>,
    /// Without one, a query is compared by its words.
    pub embedder: Option<Arc<dyn Embedder>>,
    pub inbox: Option<Arc<dyn InboxStore>>,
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
}

struct Shared {
    stores: Stores,
    coordinator: OperationCoordinator,
    /// One permit for each operation that runs on a blocking thread.
    slots: Semaphore,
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
            }),
        }
    }

    pub fn stores(&self) -> &Stores {
        &self.shared.stores
    }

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
        }
    }
}

/// Who asks, and which source they write from.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Actor {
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
}

impl ScopedPot {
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

    pub async fn counts(&self) -> Result<GraphCounts, BoundaryError> {
        let read = |pot: &Self| {
            let counts = pot.graph().counts(&pot.reader);
            counts.map_err(store_to_proto)
        };
        self.turn(Operation::DataPlaneStatus, read).await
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
            let run = tokio::task::spawn_blocking(move || work(&pot));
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
                self.index_written(&commit)?;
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
                quality::quality(&self.seen(), &request).map(OperationResult::Quality)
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
                if let Ok(applied) = &applied {
                    self.index_restored(&applied.claims)?;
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

    fn index_pot_claims(&self) -> Result<(), StoreError> {
        if self.embedder().is_none() {
            return Ok(());
        }
        let every = ClaimQueryFilter {
            include_invalidated: true,
            ..Default::default()
        };
        let claims = self
            .graph()
            .find_claims(&Reader::whole(self.pot_id()), &every)?;
        self.index_claims(&claims)
    }

    pub(crate) fn index_claims(&self, claims: &[ClaimRow]) -> Result<(), StoreError> {
        let Some(embedder) = self.embedder() else {
            return Ok(());
        };
        self.stores().vectors.check_or_bind_embedder(
            self.pot_id(),
            embedder.embedder_id(),
            embedder.dimensions(),
        )?;
        for claim in claims {
            let text = claim_embedding_text(claim);
            let vec = embedder.embed(&text)?;
            self.stores()
                .vectors
                .upsert(self.pot_id(), claim_vector_id(claim), &vec)?;
        }
        Ok(())
    }

    /// Embeds the claims that a commit wrote. The text of a claim that it only
    /// ended stays the same.
    fn index_written(&self, commit: &Commit) -> Result<(), BoundaryError> {
        let made = &commit.change.claim_resolutions;
        if self.embedder().is_none() || !commit.landed() || made.is_empty() {
            return Ok(());
        }
        let ids: Vec<_> = made.iter().map(|one| one.record_id.clone()).collect();
        let claims = self
            .graph()
            .claims_by_id(&Reader::whole(self.pot_id()), &ids);
        self.index_claims(&claims.map_err(store_to_proto)?)
            .map_err(store_to_proto)
    }

    /// Embeds the claims that a restore brought back or gave another text.
    fn index_restored(&self, changes: &[Change<ClaimRow>]) -> Result<(), BoundaryError> {
        let text = |claim: &Option<ClaimRow>| claim.as_ref().map(claim_embedding_text);
        let changed = changes
            .iter()
            .filter(|change| text(&change.before) != text(&change.after));
        let claims: Vec<_> = changed.filter_map(|change| change.after.clone()).collect();
        if claims.is_empty() {
            return Ok(());
        }
        self.index_claims(&claims).map_err(store_to_proto)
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
            self.index_written(commit)?;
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
            detail: None,
        })
    }

    /// Answers a `search` or a `resolve`. It reads the claims and embeds the
    /// query once for all families.
    fn read(&self, question: Question) -> Result<AgentEnvelope, BoundaryError> {
        let mut claims = match question.claims() {
            Some(filter) => self.seen().find_claims(&filter)?,
            None => Vec::new(),
        };
        let query = question.query.trim();
        let similar = self.similar_claims(query, &claims, MAX_SIMILAR_CLAIMS)?;
        if let Some(least) = question.min_similarity {
            claims.retain(|claim| {
                let measured = similar.get(&claim_vector_id(claim));
                measured.is_some_and(|&measured| measured >= least)
            });
        }
        let passages = match question.passages() {
            Some(limit) => self.passages(query, question.document(), limit),
            None => Ok(Vec::new()),
        };
        let passages = passages.map_err(store_to_proto)?;
        let words = query.to_lowercase();
        let similarity = |claim: &ClaimRow| {
            let measured = similar.get(&claim_vector_id(claim)).copied();
            let quoted =
                !words.is_empty() && claim_embedding_text(claim).to_lowercase().contains(&words);
            if quoted {
                return Some(measured.unwrap_or_default().max(QUOTED_SIMILARITY));
            }
            measured
        };
        Ok(read::answer(
            self.pot_id(),
            question,
            &claims,
            similarity,
            &passages,
        ))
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
        store.search_resources(
            self.pot_id(),
            query,
            docs.as_deref(),
            self.embedder(),
            limit,
        )
    }

    fn read_view(&self, request: ReadRequest) -> Result<GraphReadResult, BoundaryError> {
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
        let mut claims = Vec::new();
        for filter in search.claims(now_utc_micros()) {
            claims.extend(self.seen().find_claims(&filter)?);
        }
        claims.retain(|claim| search.wants(claim));
        let pool = match search.similarity_query() {
            Some(query) if self.embedder().is_some() => {
                let near = self.similar_claims(query, &claims, search.pool_size())?;
                search.pool(claims, |claim| {
                    near.get(&claim_vector_id(claim)).copied().unwrap_or(0.0)
                })
            }
            Some(query) => search.pool(claims, |claim| {
                word_similarity(query, claim.fact.as_deref().unwrap_or_default())
            }),
            None => search.pool(claims, |_| 0.0),
        };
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

    /// How close the `limit` nearest claims are to the query, by vector ID.
    fn similar_claims(
        &self,
        query: &str,
        claims: &[ClaimRow],
        limit: usize,
    ) -> Result<BTreeMap<u32, f64>, BoundaryError> {
        let Some(embedder) = self.embedder().filter(|_| !query.is_empty()) else {
            return Ok(BTreeMap::new());
        };
        if claims.is_empty() {
            return Ok(BTreeMap::new());
        }
        self.stores()
            .vectors
            .check_or_bind_embedder(self.pot_id(), embedder.embedder_id(), embedder.dimensions())
            .map_err(store_to_proto)?;
        let ids: RoaringBitmap = claims.iter().map(claim_vector_id).collect();
        let vector = embedder.embed(query).map_err(store_to_proto)?;
        let search = || {
            self.stores()
                .vectors
                .search_filtered(self.pot_id(), &vector, &ids, claims.len().min(limit))
                .map_err(store_to_proto)
        };
        let mut hits = search()?;
        // An imported or restored claim has no vector yet.
        if hits.is_empty() {
            self.index_pot_claims().map_err(store_to_proto)?;
            hits = search()?;
        }
        Ok(hits
            .into_iter()
            .map(|(id, score)| (id, f64::from(score).clamp(0.0, 1.0)))
            .collect())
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

const NOT_IMPLEMENTED: OperationSet = OperationSet::EMPTY
    .with(Operation::Repair)
    .with(Operation::VerifyCommit)
    .with(Operation::RebuildCommits)
    .with(Operation::Nudge)
    .with(Operation::SubmitEvent)
    .with(Operation::SubmitArtifact)
    .with(Operation::ProcessingStatus);

/// The operations that [`ScopedPot::execute`] answers.
pub fn implemented() -> impl Iterator<Item = Operation> {
    OperationSet::ENGINE
        .iter()
        .filter(|operation| !NOT_IMPLEMENTED.contains(*operation))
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
    use potpie_store_memory::{
        HashEmbedder, MemoryGraphStore, MemoryInboxStore, MemoryPlanStore, MemoryResourceStore,
        MemoryVectorIndex,
    };
    let engine = Engine::new(Stores {
        graph: Arc::new(MemoryGraphStore::new()),
        plans: Arc::new(MemoryPlanStore::new()),
        vectors: Arc::new(MemoryVectorIndex::new()),
        embedder: Some(Arc::new(HashEmbedder::default())),
        inbox: Some(Arc::new(MemoryInboxStore::new())),
        resources: Some(Arc::new(MemoryResourceStore::new())),
        profile: "memory",
    });
    engine.pot("pot".into(), "test")
}
