//! High-level `EngineRuntime` implementing agent-door and graph-workbench
//! operations over the `potpie-store-api` traits.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use potpie_core::claims::{ClaimRow, UtcMicros};
use potpie_core::include::Include;
use potpie_core::journal::RestoreMode;
use potpie_core::ontology::{GRAPH_CONTRACT_VERSION, ONTOLOGY_VERSION};
use potpie_core::search::word_similarity;
use potpie_embed_onnx::{ConfigurableEmbedder, EmbedderMode};
use potpie_protocol::requests::{NeighborhoodRequest, ReadRequest, SearchEntitiesRequest};
use potpie_protocol::results::{
    AgentEnvelope, DataPlaneStatus, GraphEntitySearchResult, GraphReadResult,
};
use potpie_protocol::{
    BoundaryError, Call, ErrorCategory, JsonMap, OperationResult, Payload, ResponseValue,
    RetryPosture,
};
use potpie_store_api::delta::Change;
use potpie_store_api::{
    ClaimQuery, ClaimQueryFilter, Embedder, GraphAnalytics, GraphInspection, GraphJournal,
    GraphMutationDoor, GraphSnapshot, InboxStore, LocalStoreOptions, PlanStore, PotId,
    ResourceIndex, ResourceStore, StoreError, VectorIndex,
};
use roaring::RoaringBitmap;
use serde_json::json;
use sha2::{Digest, Sha256};

use crate::config::ConfigStore;
use crate::plans::{self, Ask, Commit, Plans, Written};
use crate::read::Question;
use crate::{
    entities, history, inbox, inspection, journal, quality, read, record, view, workbench,
};

/// The least similarity of a claim that contains the query word for word.
const QUOTED_SIMILARITY: f64 = 0.85;
const MAX_SIMILAR_CLAIMS: usize = 500;

/// Resolve the active `ConfigurableEmbedder` from `ConfigStore` (`embedder`,
/// `embedding_model`, `embedding_cache`).
pub fn build_embedder_from_config(
    config: &ConfigStore,
) -> Result<Option<ConfigurableEmbedder>, StoreError> {
    let mode_raw = config
        .resolve("embedder", None, None)
        .ok()
        .and_then(|r| r.value)
        .unwrap_or_else(|| "auto".to_string());
    let mode = EmbedderMode::parse(&mode_raw).ok_or_else(|| {
        StoreError::Validation(format!(
            "invalid embedder setting '{mode_raw}'; expected auto, onnx, local, or none"
        ))
    })?;
    let model = config
        .resolve("embedding_model", None, None)
        .ok()
        .and_then(|r| r.value);
    let cache = config
        .resolve("embedding_cache", None, None)
        .ok()
        .and_then(|r| r.value)
        .map(std::path::PathBuf::from);
    ConfigurableEmbedder::resolve(mode, model.as_deref(), cache.as_deref())
}

/// Resolve `LocalStoreOptions` from `ConfigStore` (including optional
/// `storage.memory_budget_mb` for bounded 4 MiB streaming vector scans).
pub fn local_store_options_from_config(config: &ConfigStore) -> LocalStoreOptions {
    let mut opts = LocalStoreOptions::default();
    if let Some(raw) = config
        .resolve("storage.memory_budget_mb", None, None)
        .ok()
        .and_then(|r| r.value)
    {
        if let Ok(mb) = raw.trim().parse::<usize>() {
            opts.memory_budget_mb = Some(mb);
        }
    }
    opts
}

/// Combined trait object supertrait for local/remote resource stores + indexes.
pub trait ResourceBackend: ResourceStore + ResourceIndex + Send + Sync {}
impl<T: ResourceStore + ResourceIndex + Send + Sync> ResourceBackend for T {}

/// Lightweight, deterministic, zero-dependency 384-D hash embedder (C6 default).
/// Produces normalized unit vectors using signed SHA-256 token + character 3-gram
/// feature hashing so cosine similarity captures lexical overlap without loading
/// an ML runtime.
#[derive(Debug, Clone)]
pub struct DeterministicHashEmbedder {
    dims: usize,
    embedder_id: String,
}

impl Default for DeterministicHashEmbedder {
    fn default() -> Self {
        Self::new(384)
    }
}

impl DeterministicHashEmbedder {
    pub fn new(dims: usize) -> Self {
        Self {
            dims,
            embedder_id: format!("hash:v1:{dims}"),
        }
    }
}

impl Embedder for DeterministicHashEmbedder {
    fn embedder_id(&self) -> &str {
        &self.embedder_id
    }

    fn dimensions(&self) -> usize {
        self.dims
    }

    fn embed(&self, text: &str) -> Result<Vec<f32>, StoreError> {
        let mut vec = vec![0.0_f32; self.dims];
        let lower = text.to_ascii_lowercase();
        let tokens: Vec<&str> = lower
            .split(|c: char| !c.is_ascii_alphanumeric())
            .filter(|t| !t.is_empty())
            .collect();

        if tokens.is_empty() {
            return Ok(vec);
        }

        let mut add_feature = |feature: &str, weight: f32| {
            let digest = Sha256::digest(feature.as_bytes());
            let idx = u32::from_le_bytes([digest[0], digest[1], digest[2], digest[3]]) as usize
                % self.dims;
            let sign = if digest[4] & 1 == 0 {
                1.0_f32
            } else {
                -1.0_f32
            };
            vec[idx] += sign * weight;
        };

        for token in &tokens {
            add_feature(token, 1.0);
            let bytes = token.as_bytes();
            if bytes.len() >= 4 {
                for window in bytes.windows(3) {
                    if let Ok(gram) = std::str::from_utf8(window) {
                        add_feature(&format!("g:{gram}"), 0.35);
                    }
                }
            }
        }
        for pair in tokens.windows(2) {
            add_feature(&format!("{}_{}", pair[0], pair[1]), 0.6);
        }

        let norm = vec
            .iter()
            .map(|v| (*v as f64) * (*v as f64))
            .sum::<f64>()
            .sqrt();
        if norm > 0.0 {
            let inv = (1.0 / norm) as f32;
            for v in &mut vec {
                *v *= inv;
            }
        }
        Ok(vec)
    }
}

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

/// Core typed operation engine generic over the C5 storage traits.
pub struct EngineRuntime<G, P, V, E = DeterministicHashEmbedder> {
    graph: Arc<G>,
    plans: Arc<P>,
    vectors: Arc<V>,
    embedder: Option<Arc<E>>,
    inbox: Option<Arc<dyn InboxStore>>,
    resources: Option<Arc<dyn ResourceBackend>>,
    backend_profile: String,
}

impl<G, P, V, E> EngineRuntime<G, P, V, E>
where
    G: GraphMutationDoor
        + ClaimQuery
        + GraphInspection
        + GraphAnalytics
        + GraphSnapshot
        + GraphJournal
        + 'static,
    P: PlanStore + 'static,
    V: VectorIndex + 'static,
    E: Embedder + 'static,
{
    pub fn new(
        graph: Arc<G>,
        plans: Arc<P>,
        vectors: Arc<V>,
        embedder: Arc<E>,
        backend_profile: impl Into<String>,
    ) -> Self {
        Self {
            graph,
            plans,
            vectors,
            embedder: Some(embedder),
            inbox: None,
            resources: None,
            backend_profile: backend_profile.into(),
        }
    }

    /// Construct a runtime with an optional embedder (supporting `embedder=none`).
    pub fn with_optional_embedder(
        graph: Arc<G>,
        plans: Arc<P>,
        vectors: Arc<V>,
        embedder: Option<Arc<E>>,
        backend_profile: impl Into<String>,
    ) -> Self {
        Self {
            graph,
            plans,
            vectors,
            embedder,
            inbox: None,
            resources: None,
            backend_profile: backend_profile.into(),
        }
    }

    pub fn with_inbox(mut self, inbox: Arc<dyn InboxStore>) -> Self {
        self.inbox = Some(inbox);
        self
    }

    pub fn with_resources(mut self, resources: Arc<dyn ResourceBackend>) -> Self {
        self.resources = Some(resources);
        self
    }

    pub fn graph(&self) -> &Arc<G> {
        &self.graph
    }

    pub fn plans(&self) -> &Arc<P> {
        &self.plans
    }

    pub fn vectors(&self) -> &Arc<V> {
        &self.vectors
    }

    pub fn embedder(&self) -> Option<&Arc<E>> {
        self.embedder.as_ref()
    }

    pub fn inbox(&self) -> Option<&Arc<dyn InboxStore>> {
        self.inbox.as_ref()
    }

    pub fn resources(&self) -> Option<&Arc<dyn ResourceBackend>> {
        self.resources.as_ref()
    }

    pub fn backend_profile(&self) -> &str {
        &self.backend_profile
    }

    pub(crate) fn embedder_dyn(&self) -> Option<&dyn Embedder> {
        self.embedder.as_deref().map(|e| e as &dyn Embedder)
    }

    /// Runs one decoded call against `pot_id`.
    pub fn call(
        &self,
        pot_id: &PotId,
        call: Call,
        actor_id: &str,
    ) -> Result<ResponseValue, BoundaryError> {
        match call {
            Call::Catalog(payload) => self
                .execute(pot_id, payload, actor_id)
                .map(ResponseValue::Operation),
            Call::Extension { name, .. } => Err(unregistered(&name)),
        }
    }

    /// Runs one operation of the catalog.
    pub fn execute(
        &self,
        pot_id: &PotId,
        payload: Payload,
        actor_id: &str,
    ) -> Result<OperationResult, BoundaryError> {
        match payload {
            Payload::InboxAdd(request) => {
                inbox::add(self.require_inbox()?, pot_id, request).map(OperationResult::InboxAdd)
            }
            Payload::InboxList(request) => {
                inbox::list(self.require_inbox()?, pot_id, &request).map(OperationResult::InboxList)
            }
            Payload::InboxShow(request) => {
                inbox::show(self.require_inbox()?, pot_id, &request).map(OperationResult::InboxShow)
            }
            Payload::InboxClaim(request) => inbox::claim(self.require_inbox()?, pot_id, &request)
                .map(OperationResult::InboxClaim),
            Payload::InboxMarkApplied(request) => {
                inbox::mark_applied(self.require_inbox()?, pot_id, &request)
                    .map(OperationResult::InboxMarkApplied)
            }
            Payload::InboxMarkRejected(request) => {
                inbox::mark_rejected(self.require_inbox()?, pot_id, &request)
                    .map(OperationResult::InboxMarkRejected)
            }
            Payload::InboxClose(request) => inbox::close(self.require_inbox()?, pot_id, &request)
                .map(OperationResult::InboxClose),
            Payload::DataPlaneStatus(_) => self
                .data_plane_status(pot_id)
                .map(OperationResult::DataPlaneStatus),
            Payload::Search(request) => self
                .read(pot_id, Question::search(request)?)
                .map(OperationResult::Search),
            Payload::Resolve(request) => self
                .read(pot_id, Question::resolve(request))
                .map(OperationResult::Resolve),
            Payload::Read(request) => self.read_view(pot_id, request).map(OperationResult::Read),
            Payload::Record(request) => {
                let prepared = record::prepare(pot_id, &request)?;
                let ask = Ask {
                    request: prepared.request.clone(),
                    ttl_seconds: None,
                    actor: actor_id,
                    message: "record",
                    settle: None,
                };
                let written = self.write(pot_id, &ask)?;
                let receipt = record::receipt(pot_id, &prepared, written);
                Ok(OperationResult::Record(receipt))
            }
            Payload::Mutate(request) => {
                let ask = |request| Ask {
                    request,
                    ttl_seconds: None,
                    actor: actor_id,
                    message: "mutate",
                    settle: None,
                };
                let answer = match plans::parse(pot_id, &request.mutation, None) {
                    Ok(request) => {
                        let ask = ask(request);
                        let written = self.write(pot_id, &ask)?;
                        self.writes(pot_id)
                            .mutated(&ask.request.operations, written)
                    }
                    Err(refusal) => {
                        let written = plans::Written::Refused(refusal);
                        self.writes(pot_id).mutated(&[], written)
                    }
                };
                Ok(OperationResult::Mutate(answer))
            }
            Payload::Propose(request) => {
                let writes = self.writes(pot_id);
                let approved_by = request.approved_by.as_deref();
                let prepared = match plans::parse(pot_id, &request.mutation, approved_by) {
                    Ok(parsed) => {
                        let ask = Ask {
                            request: parsed,
                            ttl_seconds: request.ttl_seconds,
                            actor: actor_id,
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
                let writes = self.writes(pot_id);
                let Some(plan) = writes.find(&request.plan_id)? else {
                    let answer = plans::unknown_plan(pot_id, request.plan_id);
                    return Ok(OperationResult::Commit(answer));
                };
                let approved_by = request.approved_by.as_deref();
                let commit = writes.commit(plan, approved_by, request.recover_stale)?;
                self.index_written(pot_id, &commit)?;
                let verify = request.verify;
                writes
                    .committed(commit, verify)
                    .map(OperationResult::Commit)
            }
            Payload::CommitStatus(request) => {
                let writes = self.writes(pot_id);
                let Some(plan) = writes.find(&request.plan_id)? else {
                    let answer = plans::unknown_plan(pot_id, request.plan_id);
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
                inspection::neighborhood(&*self.graph, pot_id, &request)
                    .map(OperationResult::Neighborhood)
            }
            Payload::History(request) => {
                history::history(&*self.graph, &*self.plans, pot_id, &request)
                    .map(OperationResult::History)
            }
            Payload::Quality(request) => {
                quality::quality(&*self.graph, pot_id, &request).map(OperationResult::Quality)
            }
            Payload::SearchEntities(request) => self
                .search_entities(pot_id, &request)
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
                inspection::neighborhood(&*self.graph, pot_id, &request)
                    .map(OperationResult::Inspect)
            }
            Payload::GraphSlice(request) => {
                inspection::whole(&*self.graph, pot_id, &request).map(OperationResult::GraphSlice)
            }
            Payload::JournalStatus(_) => {
                journal::status(&*self.graph, pot_id).map(OperationResult::JournalStatus)
            }
            Payload::Commits(request) => {
                journal::commits(&*self.graph, pot_id, &request).map(OperationResult::Commits)
            }
            Payload::CommitShow(request) => journal::commit_show(&*self.graph, pot_id, &request)
                .map(OperationResult::CommitShow),
            Payload::RevertPreview(request) => journal::preview(
                &*self.graph,
                pot_id,
                actor_id,
                now_utc_micros(),
                RestoreMode::Revert,
                &request.commit_id,
                &request.expected_head,
            )
            .map(OperationResult::RevertPreview),
            Payload::RollbackPreview(request) => journal::preview(
                &*self.graph,
                pot_id,
                actor_id,
                now_utc_micros(),
                RestoreMode::Rollback,
                &request.target_commit_id,
                &request.expected_head,
            )
            .map(OperationResult::RollbackPreview),
            Payload::ApplyPreview(request) => {
                let now = now_utc_micros();
                let applied =
                    journal::apply(&*self.graph, pot_id, actor_id, now, &request.preview_id);
                if let Ok(applied) = &applied {
                    self.index_restored(pot_id, &applied.claims)?;
                }
                journal::applied(applied).map(OperationResult::ApplyPreview)
            }
            Payload::DisableRollback(_) => journal::disable_rollback(&*self.graph, pot_id)
                .map(OperationResult::DisableRollback),
            Payload::ExportSnapshot(request) => self
                .export_snapshot(pot_id, &request)
                .map(OperationResult::ExportSnapshot),
            Payload::ImportSnapshot(request) => self
                .import_snapshot(pot_id, request, actor_id)
                .map(OperationResult::ImportSnapshot),
            Payload::ResetContext(request) => self
                .reset_context(pot_id, request.mutation_id, actor_id)
                .map(OperationResult::ResetContext),
            Payload::ResourceImport(request) => self
                .import_document(pot_id, request, actor_id)
                .map(OperationResult::ResourceImport),
            Payload::ResourceGet(request) => self
                .get_chunks(pot_id, &request)
                .map(OperationResult::ResourceGet),
            Payload::ResourceList(request) => self
                .list_sections(pot_id, &request)
                .map(OperationResult::ResourceList),
            Payload::ResourceRm(request) => self
                .delete_document(pot_id, &request.doc, actor_id)
                .map(OperationResult::ResourceRm),
            Payload::ResourceStatus(_) => self
                .store_status(pot_id)
                .map(OperationResult::ResourceStatus),
            Payload::ResourceIndexStatus(_) => self
                .index_status(pot_id)
                .map(OperationResult::ResourceIndexStatus),
            Payload::ResourceIndexBuild(request) => self
                .build_index(pot_id, &request)
                .map(OperationResult::ResourceIndexBuild),
            Payload::ResourceIndexRebuild(request) => self
                .rebuild_index(pot_id, request.doc.as_deref())
                .map(OperationResult::ResourceIndexRebuild),
            other => Err(unregistered(other.operation().as_str())),
        }
    }

    fn index_pot_claims(&self, pot_id: &PotId) -> Result<(), StoreError> {
        if self.embedder.is_none() {
            return Ok(());
        }
        let claims = self.graph.find_claims(&ClaimQueryFilter {
            pot_id: pot_id.as_str().to_string(),
            include_invalidated: true,
            include_retired: false,
            ..Default::default()
        })?;
        self.index_claims(pot_id, &claims)
    }

    pub(crate) fn index_claims(
        &self,
        pot_id: &PotId,
        claims: &[ClaimRow],
    ) -> Result<(), StoreError> {
        let Some(embedder) = &self.embedder else {
            return Ok(());
        };
        self.vectors.check_or_bind_embedder(
            pot_id,
            embedder.embedder_id(),
            embedder.dimensions(),
        )?;
        for claim in claims {
            let text = claim_embedding_text(claim);
            let vec = embedder.embed(&text)?;
            self.vectors.upsert(pot_id, claim_vector_id(claim), &vec)?;
        }
        Ok(())
    }

    /// Embeds the claims that a commit wrote. The text of a claim that it only
    /// ended stays the same.
    fn index_written(&self, pot_id: &PotId, commit: &Commit) -> Result<(), BoundaryError> {
        let made = &commit.change.claim_resolutions;
        if self.embedder.is_none() || !commit.landed() || made.is_empty() {
            return Ok(());
        }
        let ids: Vec<_> = made.iter().map(|one| one.record_id.clone()).collect();
        let claims = self.graph.claims_by_id(pot_id, &ids);
        self.index_claims(pot_id, &claims.map_err(store_to_proto)?)
            .map_err(store_to_proto)
    }

    /// Embeds the claims that a restore brought back or gave another text.
    fn index_restored(
        &self,
        pot_id: &PotId,
        changes: &[Change<ClaimRow>],
    ) -> Result<(), BoundaryError> {
        let text = |claim: &Option<ClaimRow>| claim.as_ref().map(claim_embedding_text);
        let changed = changes
            .iter()
            .filter(|change| text(&change.before) != text(&change.after));
        let claims: Vec<_> = changed.filter_map(|change| change.after.clone()).collect();
        if claims.is_empty() {
            return Ok(());
        }
        self.index_claims(pot_id, &claims).map_err(store_to_proto)
    }

    pub(crate) fn writes<'a>(&'a self, pot_id: &'a PotId) -> Plans<'a, G, P> {
        Plans {
            graph: &self.graph,
            plans: &self.plans,
            pot_id,
        }
    }

    /// Plans and commits in one call.
    pub(crate) fn write(&self, pot_id: &PotId, ask: &Ask<'_>) -> Result<Written, BoundaryError> {
        let written = self.writes(pot_id).write(ask)?;
        if let Written::Ended(commit) = &written {
            self.index_written(pot_id, commit)?;
        }
        Ok(written)
    }

    /// How this runtime compares a query with a claim.
    fn match_mode(&self) -> &'static str {
        match self.embedder {
            Some(_) => "vector",
            None => "lexical",
        }
    }

    /// Matches `DefaultGraphService.data_plane_status`.
    fn data_plane_status(&self, pot_id: &PotId) -> Result<DataPlaneStatus, BoundaryError> {
        let summary = self.graph.claim_summary(pot_id).map_err(store_to_proto)?;
        let stamp = |time: Option<UtcMicros>| time.map(UtcMicros::to_iso8601);
        let counts = [
            ("claims", summary.claims),
            ("entities", summary.entities),
            ("predicates", summary.predicates),
            ("invalidated", summary.invalidated),
        ];
        Ok(DataPlaneStatus {
            pot_id: pot_id.as_str().to_owned(),
            backend_profile: self.backend_profile.clone(),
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
    fn read(&self, pot_id: &PotId, question: Question) -> Result<AgentEnvelope, BoundaryError> {
        let mut claims = match question.claims(pot_id) {
            Some(filter) => self.graph.find_claims(&filter).map_err(store_to_proto)?,
            None => Vec::new(),
        };
        let query = question.query.trim();
        let similar = self.similar_claims(pot_id, query, &claims, MAX_SIMILAR_CLAIMS)?;
        if let Some(least) = question.min_similarity {
            claims.retain(|claim| {
                let measured = similar.get(&claim_vector_id(claim));
                measured.is_some_and(|&measured| measured >= least)
            });
        }
        let passages = match (&self.resources, question.passages()) {
            (Some(resources), Some(limit)) => resources
                .search_resources(
                    pot_id,
                    query,
                    question.document(),
                    self.embedder_dyn(),
                    limit,
                )
                .map_err(store_to_proto)?,
            _ => Vec::new(),
        };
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
            pot_id, question, &claims, similarity, &passages,
        ))
    }

    fn read_view(
        &self,
        pot_id: &PotId,
        request: ReadRequest,
    ) -> Result<GraphReadResult, BoundaryError> {
        let reading = match view::plan(request, self.match_mode())? {
            view::Plan::Read(reading) => reading,
            view::Plan::Refused(refused) => {
                return Ok(GraphReadResult {
                    match_mode: self.match_mode().to_owned(),
                    subgraph_versions: self.versions(pot_id)?,
                    ..refused
                });
            }
        };
        let question = Question::view(reading.family(), &reading.request);
        let found = self.read(pot_id, question)?;
        let versions = self.versions(pot_id)?;
        reading.answer(&*self.graph, pot_id, found, self.match_mode(), versions)
    }

    /// The revision that a write has to expect.
    fn versions(&self, pot_id: &PotId) -> Result<BTreeMap<String, i64>, BoundaryError> {
        let revision = self.graph.current_version(pot_id).map_err(store_to_proto)?;
        Ok(BTreeMap::from([("_global".to_owned(), revision.0 as i64)]))
    }

    fn search_entities(
        &self,
        pot_id: &PotId,
        request: &SearchEntitiesRequest,
    ) -> Result<GraphEntitySearchResult, BoundaryError> {
        let search = entities::Search::new(request);
        let mut claims = Vec::new();
        for filter in search.claims(pot_id, now_utc_micros()) {
            claims.extend(self.graph.find_claims(&filter).map_err(store_to_proto)?);
        }
        claims.retain(|claim| search.wants(claim));
        let pool = match search.similarity_query() {
            Some(query) if self.embedder.is_some() => {
                let near = self.similar_claims(pot_id, query, &claims, search.pool_size())?;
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
        let labels = self
            .graph
            .entity_labels(pot_id, &keys)
            .map_err(store_to_proto)?;
        let properties = self
            .graph
            .entity_properties_many(pot_id, &keys)
            .map_err(store_to_proto)?;
        Ok(GraphEntitySearchResult {
            match_mode: self.match_mode().to_owned(),
            graph_contract_version: GRAPH_CONTRACT_VERSION.to_owned(),
            ontology_version: ONTOLOGY_VERSION.to_owned(),
            subgraph_versions: self.versions(pot_id)?,
            ..search.answer(&pool, &labels, &properties)
        })
    }

    /// How close the `limit` nearest claims are to the query, by vector ID.
    fn similar_claims(
        &self,
        pot_id: &PotId,
        query: &str,
        claims: &[ClaimRow],
        limit: usize,
    ) -> Result<BTreeMap<u32, f64>, BoundaryError> {
        let Some(embedder) = self.embedder.as_ref().filter(|_| !query.is_empty()) else {
            return Ok(BTreeMap::new());
        };
        if claims.is_empty() {
            return Ok(BTreeMap::new());
        }
        self.vectors
            .check_or_bind_embedder(pot_id, embedder.embedder_id(), embedder.dimensions())
            .map_err(store_to_proto)?;
        let ids: RoaringBitmap = claims.iter().map(claim_vector_id).collect();
        let vector = embedder.embed(query).map_err(store_to_proto)?;
        let search = || {
            self.vectors
                .search_filtered(pot_id, &vector, &ids, claims.len().min(limit))
                .map_err(store_to_proto)
        };
        let mut hits = search()?;
        // An imported or restored claim has no vector yet.
        if hits.is_empty() {
            self.index_pot_claims(pot_id).map_err(store_to_proto)?;
            hits = search()?;
        }
        Ok(hits
            .into_iter()
            .map(|(id, score)| (id, f64::from(score).clamp(0.0, 1.0)))
            .collect())
    }

    fn require_inbox(&self) -> Result<&dyn InboxStore, BoundaryError> {
        self.inbox.as_deref().ok_or_else(|| {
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
        StoreError::Internal(msg) => unavailable("internal_error", msg),
    }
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
