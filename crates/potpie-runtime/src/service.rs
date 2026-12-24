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
use potpie_core::snapshot::{normalize_snapshot_v2, validate_snapshot_merge};
use potpie_embed_onnx::{ConfigurableEmbedder, EmbedderMode};
use potpie_protocol::requests::{NeighborhoodRequest, ReadRequest, SearchEntitiesRequest};
use potpie_protocol::results::{
    AgentEnvelope, DataPlaneStatus, GraphEntitySearchResult, GraphReadResult,
};
use potpie_protocol::{
    BoundaryError, Call, ErrorCategory, JsonMap, Operation, OperationResult, Payload,
    ResponseValue, RetryPosture,
};
use potpie_store_api::{
    ClaimQuery, ClaimQueryFilter, Embedder, GraphAnalytics, GraphInspection, GraphJournal,
    GraphMutationDoor, GraphSnapshot, InboxStore, LocalStoreOptions, MutationId, PlanStore, PotId,
    ResourceChunk, ResourceDocument, ResourceIndex, ResourceStore, StoreError, VectorIndex,
};
use roaring::RoaringBitmap;
use serde_json::json;
use sha2::{Digest, Sha256};

use crate::config::ConfigStore;
use crate::plans::{self, Ask, Commit, Plans, Written};
use crate::read::Question;
use crate::{entities, history, inbox, inspection, quality, read, record, view, workbench};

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

    fn embedder_dyn(&self) -> Option<&dyn Embedder> {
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
            Call::Extension { name, payload } => {
                let operation = Operation::from_name(&name).ok_or_else(|| unregistered(&name))?;
                self.dispatch(pot_id, operation, &payload.into())
                    .map(ResponseValue::Extension)
            }
        }
    }

    /// Runs an operation that uses its typed payload and result.
    ///
    /// `crate::protocol::typed` names them.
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
            other => Err(unregistered(other.operation().as_str())),
        }
    }

    /// Runs an operation that still reads and writes the draft's own shapes.
    pub fn dispatch(
        &self,
        pot_id: &PotId,
        operation: Operation,
        payload: &serde_json::Value,
    ) -> Result<serde_json::Value, BoundaryError> {
        match operation {
            Operation::ExportSnapshot => self.op_export_snapshot(pot_id),
            Operation::ImportSnapshot => self.op_import_snapshot(pot_id, payload),
            Operation::ResetContext => self.op_reset_context(pot_id, payload),
            Operation::JournalStatus => self.op_journal_status(pot_id),
            Operation::Commits => self.op_commits(pot_id, payload),
            Operation::CommitShow => self.op_commit_show(pot_id, payload),
            Operation::RevertPreview => {
                self.op_restore_preview(pot_id, payload, RestoreMode::Revert)
            }
            Operation::RollbackPreview => {
                self.op_restore_preview(pot_id, payload, RestoreMode::Rollback)
            }
            Operation::ApplyPreview => self.op_apply_preview(pot_id, payload),
            Operation::DisableRollback => self.op_disable_rollback(pot_id),
            Operation::ResourceImport => self.op_resource_import(pot_id, payload),
            Operation::ResourceGet => self.op_resource_get(pot_id, payload),
            Operation::ResourceList => self.op_resource_list(pot_id),
            Operation::ResourceRm => self.op_resource_rm(pot_id, payload),
            Operation::ResourceStatus => self.op_resource_status(pot_id),
            Operation::ResourceIndexStatus => self.op_resource_index_status(pot_id),
            Operation::ResourceIndexBuild => self.op_resource_index_build(pot_id),
            Operation::ResourceIndexRebuild => self.op_resource_index_rebuild(pot_id),
            other => Err(unregistered(other.as_str())),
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

    fn index_claims(&self, pot_id: &PotId, claims: &[ClaimRow]) -> Result<(), StoreError> {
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

    fn writes<'a>(&'a self, pot_id: &'a PotId) -> Plans<'a, G, P> {
        Plans {
            graph: &self.graph,
            plans: &self.plans,
            pot_id,
        }
    }

    /// Plans and commits in one call.
    fn write(&self, pot_id: &PotId, ask: &Ask<'_>) -> Result<Written, BoundaryError> {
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
        let mut passages = match (&self.resources, question.passages()) {
            (Some(resources), Some(limit)) => resources
                .search_resources(pot_id, query, self.embedder_dyn(), limit)
                .map_err(store_to_proto)?,
            _ => Vec::new(),
        };
        if let Some(document) = question.document() {
            passages.retain(|hit| hit.doc_slug == document);
        }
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

    fn op_export_snapshot(&self, pot_id: &PotId) -> Result<serde_json::Value, BoundaryError> {
        let snap = self.graph.export_snapshot(pot_id).map_err(store_to_proto)?;
        serde_json::to_value(snap)
            .map_err(|e| BoundaryError::domain("snapshot_error", e.to_string()))
    }

    fn op_import_snapshot(
        &self,
        pot_id: &PotId,
        payload: &serde_json::Value,
    ) -> Result<serde_json::Value, BoundaryError> {
        let raw_snap = payload.get("snapshot").unwrap_or(payload);
        let normalized = normalize_snapshot_v2(raw_snap, pot_id.as_str())
            .map_err(|e| BoundaryError::domain("validation_error", e.to_string()))?;

        let existing = self.graph.export_snapshot(pot_id).map_err(store_to_proto)?;
        if !existing.entities.is_empty() || !existing.claims.is_empty() {
            validate_snapshot_merge(&existing.entities, &existing.claims, &normalized)
                .map_err(|e| BoundaryError::domain("snapshot_merge_conflict", e.to_string()))?;
        }

        let expected = self.graph.current_version(pot_id).map_err(store_to_proto)?;
        let applied = self
            .graph
            .import_snapshot(pot_id, &normalized, expected)
            .map_err(store_to_proto)?;

        self.index_pot_claims(pot_id).map_err(store_to_proto)?;

        Ok(serde_json::json!({
            "ok": true,
            "disposition": applied.disposition,
            "revision": applied.revision.0,
            "entities_written": applied.result.entities_written,
            "claims_written": applied.result.claims_written,
            "commit_id": applied.result.commit_id,
        }))
    }

    fn op_reset_context(
        &self,
        pot_id: &PotId,
        payload: &serde_json::Value,
    ) -> Result<serde_json::Value, BoundaryError> {
        let mid = payload
            .get("mutation_id")
            .and_then(serde_json::Value::as_str)
            .map(|s| MutationId(s.to_string()));
        let applied = self
            .graph
            .reset_pot(pot_id, mid.as_ref())
            .map_err(store_to_proto)?;
        let _ = self.vectors.clear_pot(pot_id);
        Ok(serde_json::json!({
            "ok": true,
            "disposition": applied.disposition,
            "revision": applied.revision.0,
        }))
    }

    fn op_journal_status(&self, pot_id: &PotId) -> Result<serde_json::Value, BoundaryError> {
        let status = self.graph.journal_status(pot_id).map_err(store_to_proto)?;
        serde_json::to_value(status)
            .map_err(|e| BoundaryError::domain("journal_error", e.to_string()))
    }

    fn op_commits(
        &self,
        pot_id: &PotId,
        payload: &serde_json::Value,
    ) -> Result<serde_json::Value, BoundaryError> {
        let limit = payload
            .get("limit")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(50)
            .clamp(1, 200) as usize;
        let commits = self
            .graph
            .list_commits(pot_id, limit)
            .map_err(store_to_proto)?;
        Ok(serde_json::json!({
            "ok": true,
            "pot_id": pot_id.as_str(),
            "commits": commits,
        }))
    }

    fn op_commit_show(
        &self,
        pot_id: &PotId,
        payload: &serde_json::Value,
    ) -> Result<serde_json::Value, BoundaryError> {
        let commit_id = payload
            .get("commit_id")
            .and_then(serde_json::Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| BoundaryError::domain("validation_error", "commit_id is required"))?;
        let detail = self
            .graph
            .get_commit(pot_id, commit_id)
            .map_err(store_to_proto)?
            .ok_or_else(|| {
                BoundaryError::domain("commit_not_found", format!("no commit '{commit_id}'"))
            })?;
        Ok(serde_json::json!({
            "ok": true,
            "pot_id": pot_id.as_str(),
            "commit": detail,
        }))
    }

    fn op_restore_preview(
        &self,
        pot_id: &PotId,
        payload: &serde_json::Value,
        mode: RestoreMode,
    ) -> Result<serde_json::Value, BoundaryError> {
        let target_commit_id = payload
            .get("target_commit_id")
            .or_else(|| payload.get("commit_id"))
            .and_then(serde_json::Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| {
                BoundaryError::domain("validation_error", "target_commit_id is required")
            })?;
        let preview = self
            .graph
            .create_restore_preview(pot_id, target_commit_id, mode)
            .map_err(store_to_proto)?;
        Ok(serde_json::json!({
            "ok": true,
            "pot_id": pot_id.as_str(),
            "preview_id": preview.preview_id,
            "mode": mode,
            "plan": preview.plan,
        }))
    }

    fn op_apply_preview(
        &self,
        pot_id: &PotId,
        payload: &serde_json::Value,
    ) -> Result<serde_json::Value, BoundaryError> {
        let preview_id = payload
            .get("preview_id")
            .and_then(serde_json::Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| BoundaryError::domain("validation_error", "preview_id is required"))?;
        let applied = self
            .graph
            .apply_restore_preview(pot_id, preview_id)
            .map_err(store_to_proto)?;
        Ok(serde_json::json!({
            "ok": true,
            "disposition": applied.disposition,
            "revision": applied.revision.0,
            "entities_written": applied.result.entities_written,
            "claims_written": applied.result.claims_written,
            "commit_id": applied.result.commit_id,
        }))
    }

    fn op_disable_rollback(&self, pot_id: &PotId) -> Result<serde_json::Value, BoundaryError> {
        self.graph
            .set_rollback_enabled(pot_id, false)
            .map_err(store_to_proto)?;
        let status = self.graph.journal_status(pot_id).map_err(store_to_proto)?;
        Ok(serde_json::json!({
            "ok": true,
            "journal": status,
        }))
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

    // -----------------------------------------------------------------------
    // Resource store & hybrid FTS5+SQ8 index operations (8 ops)
    // -----------------------------------------------------------------------

    fn require_resources(&self) -> Result<&Arc<dyn ResourceBackend>, BoundaryError> {
        self.resources.as_ref().ok_or_else(|| {
            unavailable(
                "resource_store_unavailable",
                "no resource store configured on runtime",
            )
        })
    }

    fn op_resource_import(
        &self,
        pot_id: &PotId,
        payload: &serde_json::Value,
    ) -> Result<serde_json::Value, BoundaryError> {
        let resources = self.require_resources()?;
        let slug = payload
            .get("slug")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| BoundaryError::domain("validation_error", "slug is required"))?
            .to_string();
        let title = payload
            .get("title")
            .and_then(serde_json::Value::as_str)
            .unwrap_or(&slug)
            .to_string();
        let source_kind = payload
            .get("source_kind")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("markdown")
            .to_string();
        let source_ref = payload
            .get("source_ref")
            .and_then(serde_json::Value::as_str)
            .map(str::to_string);

        let chunks: Vec<ResourceChunk> = if let Some(arr) = payload.get("chunks") {
            serde_json::from_value(arr.clone()).map_err(|e| {
                BoundaryError::domain("validation_error", format!("invalid chunks: {e}"))
            })?
        } else {
            let body = payload
                .get("body")
                .or_else(|| payload.get("content"))
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| {
                    BoundaryError::domain("validation_error", "chunks or body/content is required")
                })?;
            chunk_markdown_document(body)
        };

        let doc = ResourceDocument {
            pot_id: pot_id.clone(),
            slug,
            title,
            source_kind,
            source_ref,
            imported_at: now_utc_micros(),
            chunks,
        };
        let summary = resources
            .import_resource(doc, self.embedder_dyn())
            .map_err(store_to_proto)?;
        serde_json::to_value(summary)
            .map_err(|e| BoundaryError::domain("internal_error", e.to_string()))
    }

    fn op_resource_get(
        &self,
        pot_id: &PotId,
        payload: &serde_json::Value,
    ) -> Result<serde_json::Value, BoundaryError> {
        let resources = self.require_resources()?;
        let slug = payload
            .get("slug")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| BoundaryError::domain("validation_error", "slug is required"))?;
        let doc = resources
            .get_resource(pot_id, slug)
            .map_err(store_to_proto)?
            .ok_or_else(|| {
                BoundaryError::domain("not_found", format!("resource '{slug}' not found"))
            })?;
        serde_json::to_value(doc)
            .map_err(|e| BoundaryError::domain("internal_error", e.to_string()))
    }

    fn op_resource_list(&self, pot_id: &PotId) -> Result<serde_json::Value, BoundaryError> {
        let resources = self.require_resources()?;
        let items = resources.list_resources(pot_id).map_err(store_to_proto)?;
        Ok(serde_json::json!({
            "pot_id": pot_id.as_str(),
            "count": items.len(),
            "resources": items,
        }))
    }

    fn op_resource_rm(
        &self,
        pot_id: &PotId,
        payload: &serde_json::Value,
    ) -> Result<serde_json::Value, BoundaryError> {
        let resources = self.require_resources()?;
        let slug = payload
            .get("slug")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| BoundaryError::domain("validation_error", "slug is required"))?;
        let removed = resources
            .remove_resource(pot_id, slug)
            .map_err(store_to_proto)?;
        Ok(serde_json::json!({
            "pot_id": pot_id.as_str(),
            "slug": slug,
            "removed": removed,
        }))
    }

    fn op_resource_status(&self, pot_id: &PotId) -> Result<serde_json::Value, BoundaryError> {
        let resources = self.require_resources()?;
        let status = resources
            .resource_index_status(pot_id)
            .map_err(store_to_proto)?;
        let docs = resources.list_resources(pot_id).map_err(store_to_proto)?;
        Ok(serde_json::json!({
            "pot_id": pot_id.as_str(),
            "index": status,
            "resources": docs,
        }))
    }

    fn op_resource_index_status(&self, pot_id: &PotId) -> Result<serde_json::Value, BoundaryError> {
        let resources = self.require_resources()?;
        let status = resources
            .resource_index_status(pot_id)
            .map_err(store_to_proto)?;
        serde_json::to_value(status)
            .map_err(|e| BoundaryError::domain("internal_error", e.to_string()))
    }

    fn op_resource_index_build(&self, pot_id: &PotId) -> Result<serde_json::Value, BoundaryError> {
        let resources = self.require_resources()?;
        let status = resources
            .build_resource_index(pot_id, self.embedder_dyn())
            .map_err(store_to_proto)?;
        serde_json::to_value(status)
            .map_err(|e| BoundaryError::domain("internal_error", e.to_string()))
    }

    fn op_resource_index_rebuild(
        &self,
        pot_id: &PotId,
    ) -> Result<serde_json::Value, BoundaryError> {
        let resources = self.require_resources()?;
        let status = resources
            .rebuild_resource_index(pot_id, self.embedder_dyn())
            .map_err(store_to_proto)?;
        serde_json::to_value(status)
            .map_err(|e| BoundaryError::domain("internal_error", e.to_string()))
    }
}

/// Split raw markdown/text into heading-scoped `ResourceChunk`s when the caller
/// passes `body`/`content` rather than pre-split `chunks`.
fn chunk_markdown_document(body: &str) -> Vec<ResourceChunk> {
    let mut chunks = Vec::new();
    let mut current_heading: Option<String> = None;
    let mut current_lines: Vec<&str> = Vec::new();

    let flush =
        |chunks: &mut Vec<ResourceChunk>, heading: &Option<String>, lines: &mut Vec<&str>| {
            let text = lines.join("\n").trim().to_string();
            lines.clear();
            if text.is_empty() {
                return;
            }
            let ord = chunks.len() as u32;
            chunks.push(ResourceChunk {
                chunk_id: format!("c-{}", ord + 1),
                heading: heading.clone(),
                body: text,
                ordinal: ord,
            });
        };

    for line in body.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with('#') {
            flush(&mut chunks, &current_heading, &mut current_lines);
            let h = trimmed.trim_start_matches('#').trim();
            current_heading = if h.is_empty() {
                None
            } else {
                Some(h.to_string())
            };
        } else {
            current_lines.push(line);
        }
    }
    flush(&mut chunks, &current_heading, &mut current_lines);

    if chunks.is_empty() && !body.trim().is_empty() {
        chunks.push(ResourceChunk {
            chunk_id: "c-1".to_string(),
            heading: None,
            body: body.trim().to_string(),
            ordinal: 0,
        });
    }
    chunks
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
        StoreError::RollbackDisabled { pot_id } => BoundaryError::domain(
            "rollback_disabled",
            format!("rollback is permanently disabled for pot '{pot_id}'"),
        ),
        StoreError::PreviewStale { preview_id } => BoundaryError::domain(
            "preview_stale",
            format!("restore preview '{preview_id}' is stale or tampered"),
        ),
        StoreError::NotFound(msg) => BoundaryError::domain("not_found", msg),
        StoreError::Validation(msg) | StoreError::Lifecycle(msg) | StoreError::Snapshot(msg) => {
            BoundaryError::domain("validation_error", msg)
        }
        StoreError::Journal(msg) => BoundaryError::domain("journal_error", msg),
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
