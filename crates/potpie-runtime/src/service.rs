//! High-level `EngineRuntime` implementing agent-door and graph-workbench
//! operations over the `potpie-store-api` traits.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use potpie_core::claims::{ClaimRow, UtcMicros};
use potpie_core::identity::{entity_key_prefix, mint_entity_key, EntityKeyInput};
use potpie_core::journal::RestoreMode;
use potpie_core::mutations::{
    lower_semantic_request, request_fingerprint, subgraph_for_predicate, EvidenceRef,
    GraphEntityRef, MutationActor, MutationBatch, SemanticMutation, SemanticMutationRequest,
};
use potpie_core::ontology::{
    EdgeType, EndpointPattern, EntityLabel, RecordType, SemanticMutationOp, SourceAuthority,
    TruthClass, GRAPH_CONTRACT_VERSION, ONTOLOGY_VERSION,
};
use potpie_core::ranking::{
    rank_candidates, Candidate, CoverageStatus, FreshnessPreference, TaskContext,
    DEFAULT_HALF_LIFE_SECS,
};
use potpie_core::snapshot::{normalize_snapshot_v2, validate_snapshot_merge};
use potpie_embed_onnx::{ConfigurableEmbedder, EmbedderMode};
use potpie_store_api::{
    ClaimQuery, ClaimQueryFilter, Embedder, EntityKey, Fingerprint, GraphAnalytics,
    GraphInspection, GraphJournal, GraphMutationDoor, GraphSnapshot, InboxStatus, InboxStore,
    LocalStoreOptions, MutationExecutionLookup, MutationId, NewInboxItem, PlanId, PlanRecord,
    PlanStatus, PlanStore, PotId, PreparedMutation, ProvenanceContext, ReserveOutcome,
    ResourceChunk, ResourceDocument, ResourceIndex, ResourceStore, Revision, StoreError,
    VectorIndex, WriteDisposition,
};
use roaring::RoaringBitmap;
use sha2::{Digest, Sha256};

use crate::config::ConfigStore;
use crate::protocol::{EngineOperation, ProtocolError};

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

#[derive(Debug, Clone)]
struct PendingPlanBatch {
    batch: MutationBatch,
    expected_version: Revision,
    provenance: ProvenanceContext,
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
    prepared_plans: Mutex<BTreeMap<(String, String), PendingPlanBatch>>,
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
            prepared_plans: Mutex::new(BTreeMap::new()),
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
            prepared_plans: Mutex::new(BTreeMap::new()),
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

    /// Dispatch one typed `EngineOperation` against `pot_id`.
    pub fn dispatch(
        &self,
        pot_id: &PotId,
        operation: EngineOperation,
        payload: &serde_json::Value,
        actor_id: &str,
    ) -> Result<serde_json::Value, ProtocolError> {
        match operation {
            EngineOperation::DataPlaneStatus => self.op_data_plane_status(pot_id),
            EngineOperation::Catalog => self.op_catalog(pot_id),
            EngineOperation::Record => self.op_record(pot_id, payload, actor_id),
            EngineOperation::Mutate => self.op_record(pot_id, payload, actor_id),
            EngineOperation::Propose => self.op_propose(pot_id, payload, actor_id),
            EngineOperation::Commit => self.op_commit(pot_id, payload),
            EngineOperation::CommitStatus => self.op_commit_status(pot_id, payload),
            EngineOperation::History => self.op_history(pot_id, payload),
            EngineOperation::Search => self.op_search(pot_id, payload),
            EngineOperation::Resolve => self.op_resolve(pot_id, payload),
            EngineOperation::Describe => self.op_describe(pot_id, payload),
            EngineOperation::Read => self.op_read(pot_id, payload),
            EngineOperation::SearchEntities => self.op_search_entities(pot_id, payload),
            EngineOperation::Neighborhood => self.op_neighborhood(pot_id, payload),
            EngineOperation::GraphSlice => self.op_graph_slice(pot_id, payload),
            EngineOperation::ExportSnapshot => self.op_export_snapshot(pot_id),
            EngineOperation::ImportSnapshot => self.op_import_snapshot(pot_id, payload),
            EngineOperation::ResetContext => self.op_reset_context(pot_id, payload),
            EngineOperation::JournalStatus => self.op_journal_status(pot_id),
            EngineOperation::Commits => self.op_commits(pot_id, payload),
            EngineOperation::CommitShow => self.op_commit_show(pot_id, payload),
            EngineOperation::RevertPreview => {
                self.op_restore_preview(pot_id, payload, RestoreMode::Revert)
            }
            EngineOperation::RollbackPreview => {
                self.op_restore_preview(pot_id, payload, RestoreMode::Rollback)
            }
            EngineOperation::ApplyPreview => self.op_apply_preview(pot_id, payload),
            EngineOperation::DisableRollback => self.op_disable_rollback(pot_id),
            EngineOperation::Quality => self.op_quality(pot_id),
            EngineOperation::InboxAdd => self.op_inbox_add(pot_id, payload, actor_id),
            EngineOperation::InboxList => self.op_inbox_list(pot_id, payload),
            EngineOperation::InboxShow => self.op_inbox_show(pot_id, payload),
            EngineOperation::InboxClaim => self.op_inbox_claim(pot_id, payload, actor_id),
            EngineOperation::InboxMarkApplied => {
                self.op_inbox_mark_applied(pot_id, payload, actor_id)
            }
            EngineOperation::InboxMarkRejected => {
                self.op_inbox_mark_rejected(pot_id, payload, actor_id)
            }
            EngineOperation::InboxClose => self.op_inbox_close(pot_id, payload, actor_id),
            EngineOperation::ResourceImport => self.op_resource_import(pot_id, payload),
            EngineOperation::ResourceGet => self.op_resource_get(pot_id, payload),
            EngineOperation::ResourceList => self.op_resource_list(pot_id),
            EngineOperation::ResourceRm => self.op_resource_rm(pot_id, payload),
            EngineOperation::ResourceStatus => self.op_resource_status(pot_id),
            EngineOperation::ResourceIndexStatus => self.op_resource_index_status(pot_id),
            EngineOperation::ResourceIndexBuild => self.op_resource_index_build(pot_id),
            EngineOperation::ResourceIndexRebuild => self.op_resource_index_rebuild(pot_id),
            other => Err(ProtocolError {
                code: "not_implemented".to_string(),
                message: format!(
                    "operation '{}' is not yet implemented in potpie-runtime",
                    other.as_str()
                ),
                details: BTreeMap::from([(
                    "operation".to_string(),
                    serde_json::json!(other.as_str()),
                )]),
                recommended_next_action: None,
                retry_posture: "not_applicable".to_string(),
                category: "domain".to_string(),
            }),
        }
    }

    fn index_pot_claims(&self, pot_id: &PotId) -> Result<(), StoreError> {
        let Some(embedder) = &self.embedder else {
            return Ok(());
        };
        self.vectors.check_or_bind_embedder(
            pot_id,
            embedder.embedder_id(),
            embedder.dimensions(),
        )?;
        let claims = self.graph.find_claims(&ClaimQueryFilter {
            pot_id: pot_id.as_str().to_string(),
            include_invalidated: true,
            include_retired: false,
            ..Default::default()
        })?;
        for claim in &claims {
            let text = claim_embedding_text(claim);
            let vec = embedder.embed(&text)?;
            self.vectors.upsert(pot_id, claim_vector_id(claim), &vec)?;
        }
        Ok(())
    }

    fn op_data_plane_status(&self, pot_id: &PotId) -> Result<serde_json::Value, ProtocolError> {
        let rev = self.graph.current_version(pot_id).map_err(store_to_proto)?;
        let counts = self.graph.counts(pot_id).map_err(store_to_proto)?;
        let freshness = self.graph.freshness(pot_id).map_err(store_to_proto)?;
        let journal = self.graph.journal_status(pot_id).map_err(store_to_proto)?;
        let resource_index = match &self.resources {
            Some(res) => res.resource_index_status(pot_id).ok(),
            None => None,
        };
        let embedder_id = self.embedder.as_ref().map(|e| e.embedder_id().to_string());

        Ok(serde_json::json!({
            "pot_id": pot_id.as_str(),
            "backend_profile": self.backend_profile,
            "backend_ready": true,
            "embedder_id": embedder_id,
            "revision": rev.0,
            "counts": {
                "entities": counts.entity_count,
                "active_claims": counts.active_claim_count,
                "total_claims": counts.total_claim_count,
                "entities_by_label": counts.entities_by_label,
                "claims_by_predicate": counts.claims_by_predicate,
            },
            "freshness": freshness,
            "journal": journal,
            "resource_index": resource_index,
        }))
    }

    fn op_catalog(&self, pot_id: &PotId) -> Result<serde_json::Value, ProtocolError> {
        let counts = self.graph.counts(pot_id).map_err(store_to_proto)?;
        let freshness = self.graph.freshness(pot_id).map_err(store_to_proto)?;
        let entity_types: Vec<serde_json::Value> = EntityLabel::ALL
            .iter()
            .map(|lbl| {
                let spec = lbl.spec();
                serde_json::json!({
                    "label": spec.name,
                    "key_prefix": spec.key_prefix,
                    "count": counts.entities_by_label.get(spec.name).copied().unwrap_or(0),
                })
            })
            .collect();
        let predicates: Vec<serde_json::Value> = EdgeType::ALL
            .iter()
            .map(|edge| {
                let spec = edge.spec();
                serde_json::json!({
                    "predicate": spec.name,
                    "subgraph": subgraph_for_predicate(spec.name),
                    "singleton": spec.singleton,
                    "category": spec.category,
                    "count": counts.claims_by_predicate.get(spec.name).copied().unwrap_or(0),
                })
            })
            .collect();
        let record_types: Vec<&str> = RecordType::ALL.iter().map(|r| r.spec().name).collect();

        Ok(serde_json::json!({
            "pot_id": pot_id.as_str(),
            "contract_version": GRAPH_CONTRACT_VERSION,
            "ontology_version": ONTOLOGY_VERSION,
            "entity_count": counts.entity_count,
            "active_claim_count": counts.active_claim_count,
            "total_claim_count": counts.total_claim_count,
            "entity_types": entity_types,
            "predicates": predicates,
            "record_types": record_types,
            "freshness": freshness,
        }))
    }

    fn op_record(
        &self,
        pot_id: &PotId,
        payload: &serde_json::Value,
        actor_id: &str,
    ) -> Result<serde_json::Value, ProtocolError> {
        let now = now_utc_micros();
        let req = parse_record_or_semantic_request(pot_id, payload, actor_id)?;
        let req_fp = Fingerprint(request_fingerprint(&req));

        let idem_key = req.idempotency_key.clone();
        let mutation_id = if let Some(ref k) = idem_key {
            Some(MutationId(format!("record:{k}")))
        } else {
            payload
                .get("mutation_id")
                .and_then(serde_json::Value::as_str)
                .map(|s| MutationId(s.to_string()))
        };

        let batch = lower_semantic_request(&req, now).map_err(|e| {
            ProtocolError::domain(
                "validation_error",
                format!("mutation validation failed: {e}"),
            )
        })?;
        let prepared = PreparedMutation::from_batch(mutation_id.clone(), batch);

        // Enforce IdempotencyKeyV2 when caller supplied an idempotency_key.
        let mut plan_id_out: Option<String> = None;
        if let Some(ref key) = idem_key {
            let candidate = PlanRecord {
                plan_id: PlanId(format!("plan_{}", uuid::Uuid::new_v4().simple())),
                pot_id: pot_id.clone(),
                idempotency_key: Some(key.clone()),
                request_fingerprint: req_fp.clone(),
                batch_fingerprint: Some(prepared.batch_fingerprint.clone()),
                status: PlanStatus::Applying,
                reserves_idempotency: true,
                mutation_id: mutation_id.clone(),
                committed_revision: None,
                created_at: now,
                updated_at: now,
            };
            let outcome = self
                .plans
                .reserve_idempotency(&candidate, key, &req_fp, true)
                .map_err(store_to_proto)?;
            match outcome {
                ReserveOutcome::ExistingOwner(existing) => {
                    plan_id_out = Some(existing.plan_id.0.clone());
                    if let Some(ref mid) = existing.mutation_id {
                        let fp = existing
                            .batch_fingerprint
                            .as_ref()
                            .unwrap_or(&prepared.batch_fingerprint);
                        match self
                            .graph
                            .lookup_execution(pot_id, mid, fp)
                            .map_err(store_to_proto)?
                        {
                            MutationExecutionLookup::Found(receipt) => {
                                return Ok(serde_json::json!({
                                    "ok": true,
                                    "disposition": WriteDisposition::Replayed,
                                    "revision": receipt.revision.0,
                                    "entities_written": receipt.result.entities_written,
                                    "claims_written": receipt.result.claims_written,
                                    "claims_closed": receipt.result.claims_closed,
                                    "commit_id": receipt.result.commit_id,
                                    "plan_id": existing.plan_id.0,
                                }));
                            }
                            MutationExecutionLookup::FingerprintMismatch { .. } => {
                                return Err(ProtocolError::domain(
                                    "idempotency_conflict",
                                    "existing mutation receipt fingerprint mismatch",
                                ));
                            }
                            MutationExecutionLookup::NotFound => {}
                        }
                    }
                }
                ReserveOutcome::Reserved(reserved) => {
                    plan_id_out = Some(reserved.plan_id.0.clone());
                }
            }
        }

        let expected_version = self.graph.current_version(pot_id).map_err(store_to_proto)?;
        let prov = ProvenanceContext {
            actor_user_id: Some(actor_id.to_string()),
            actor_surface: Some("runtime".to_string()),
            message: payload
                .get("message")
                .and_then(serde_json::Value::as_str)
                .map(str::to_string)
                .or_else(|| Some("record".to_string())),
            origin: Some("record".to_string()),
            committed_at: Some(now),
            ..Default::default()
        };

        let applied = self
            .graph
            .compare_and_apply(pot_id, expected_version, &prepared, Some(&prov))
            .map_err(store_to_proto)?;

        if applied.disposition == WriteDisposition::Applied {
            self.index_pot_claims(pot_id).map_err(store_to_proto)?;
        }

        if let Some(ref pid) = plan_id_out {
            if let Some(mut rec) = self
                .plans
                .get(pot_id, &PlanId(pid.clone()))
                .map_err(store_to_proto)?
            {
                let before = rec.clone();
                rec.status = PlanStatus::Committed;
                rec.committed_revision = Some(applied.revision);
                rec.updated_at = now_utc_micros();
                let _ = self.plans.compare_and_set(&before, &rec);
            }
        }

        Ok(serde_json::json!({
            "ok": true,
            "disposition": applied.disposition,
            "revision": applied.revision.0,
            "entities_written": applied.result.entities_written,
            "claims_written": applied.result.claims_written,
            "claims_closed": applied.result.claims_closed,
            "commit_id": applied.result.commit_id,
            "plan_id": plan_id_out,
        }))
    }

    fn op_propose(
        &self,
        pot_id: &PotId,
        payload: &serde_json::Value,
        actor_id: &str,
    ) -> Result<serde_json::Value, ProtocolError> {
        let now = now_utc_micros();
        let req = parse_record_or_semantic_request(pot_id, payload, actor_id)?;
        let expected_version = self.graph.current_version(pot_id).map_err(store_to_proto)?;
        let batch = lower_semantic_request(&req, now).map_err(|e| {
            ProtocolError::domain(
                "validation_error",
                format!("mutation validation failed: {e}"),
            )
        })?;
        let req_fp = Fingerprint(request_fingerprint(&req));
        let plan_id = PlanId(format!("plan_{}", uuid::Uuid::new_v4().simple()));
        let mutation_id = MutationId(format!("mut_{}", plan_id.0));
        let prepared = PreparedMutation::from_batch(Some(mutation_id.clone()), batch.clone());

        let record = PlanRecord {
            plan_id: plan_id.clone(),
            pot_id: pot_id.clone(),
            idempotency_key: req.idempotency_key.clone(),
            request_fingerprint: req_fp.clone(),
            batch_fingerprint: Some(prepared.batch_fingerprint.clone()),
            status: PlanStatus::Proposed,
            reserves_idempotency: req.idempotency_key.is_some(),
            mutation_id: Some(mutation_id),
            committed_revision: None,
            created_at: now,
            updated_at: now,
        };

        let active_record = if let Some(ref key) = req.idempotency_key {
            match self
                .plans
                .reserve_idempotency(&record, key, &req_fp, true)
                .map_err(store_to_proto)?
            {
                ReserveOutcome::Reserved(r) => r,
                ReserveOutcome::ExistingOwner(existing) => existing,
            }
        } else {
            self.plans.save(&record).map_err(store_to_proto)?;
            record
        };

        let prov = ProvenanceContext {
            actor_user_id: Some(actor_id.to_string()),
            actor_surface: Some("workbench".to_string()),
            message: payload
                .get("message")
                .and_then(serde_json::Value::as_str)
                .map(str::to_string)
                .or_else(|| Some("propose".to_string())),
            origin: Some("commit".to_string()),
            committed_at: Some(now),
            ..Default::default()
        };

        if let Ok(mut guard) = self.prepared_plans.lock() {
            guard
                .entry((pot_id.0.clone(), active_record.plan_id.0.clone()))
                .or_insert(PendingPlanBatch {
                    batch: batch.clone(),
                    expected_version,
                    provenance: prov,
                });
        }

        Ok(serde_json::json!({
            "plan_id": active_record.plan_id.0,
            "pot_id": pot_id.as_str(),
            "status": active_record.status,
            "expected_version": expected_version.0,
            "entities_planned": batch.entity_upserts.len(),
            "claims_planned": batch.edge_upserts.len(),
            "invalidations_planned": batch.invalidations.len(),
            "request_fingerprint": active_record.request_fingerprint.0,
            "batch_fingerprint": active_record.batch_fingerprint.as_ref().map(|f| &f.0),
        }))
    }

    fn op_commit(
        &self,
        pot_id: &PotId,
        payload: &serde_json::Value,
    ) -> Result<serde_json::Value, ProtocolError> {
        let plan_id_str = payload
            .get("plan_id")
            .and_then(serde_json::Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| ProtocolError::domain("validation_error", "plan_id is required"))?;
        let plan_id = PlanId(plan_id_str.to_string());

        let record = self
            .plans
            .get(pot_id, &plan_id)
            .map_err(store_to_proto)?
            .ok_or_else(|| {
                ProtocolError::domain("plan_not_found", format!("no plan {plan_id_str}"))
            })?;

        if let (Some(mid), Some(bfp)) = (&record.mutation_id, &record.batch_fingerprint) {
            match self
                .graph
                .lookup_execution(pot_id, mid, bfp)
                .map_err(store_to_proto)?
            {
                MutationExecutionLookup::Found(receipt) => {
                    if record.status != PlanStatus::Committed {
                        let mut updated = record.clone();
                        updated.status = PlanStatus::Committed;
                        updated.committed_revision = Some(receipt.revision);
                        updated.updated_at = now_utc_micros();
                        let _ = self.plans.compare_and_set(&record, &updated);
                    }
                    return Ok(serde_json::json!({
                        "ok": true,
                        "plan_id": plan_id.0,
                        "status": PlanStatus::Committed,
                        "disposition": WriteDisposition::Replayed,
                        "revision": receipt.revision.0,
                        "entities_written": receipt.result.entities_written,
                        "claims_written": receipt.result.claims_written,
                        "claims_closed": receipt.result.claims_closed,
                        "commit_id": receipt.result.commit_id,
                    }));
                }
                MutationExecutionLookup::FingerprintMismatch { .. } => {
                    return Err(ProtocolError::domain(
                        "mutation_execution_reuse",
                        "plan mutation_id matched a receipt with a different fingerprint",
                    ));
                }
                MutationExecutionLookup::NotFound => {}
            }
        }

        if record.status != PlanStatus::Proposed {
            return Err(ProtocolError::domain(
                "plan_state_invalid",
                format!("plan {} is in state {:?}", plan_id.0, record.status),
            ));
        }

        let pending = self
            .prepared_plans
            .lock()
            .ok()
            .and_then(|g| g.get(&(pot_id.0.clone(), plan_id.0.clone())).cloned())
            .ok_or_else(|| {
                ProtocolError::domain(
                    "plan_expired",
                    format!(
                        "prepared batch for plan {} is no longer available",
                        plan_id.0
                    ),
                )
            })?;

        let mut applying = record.clone();
        applying.status = PlanStatus::Applying;
        applying.updated_at = now_utc_micros();
        if !self
            .plans
            .compare_and_set(&record, &applying)
            .map_err(store_to_proto)?
        {
            return Err(ProtocolError::domain(
                "plan_conflict",
                "plan state changed concurrently",
            ));
        }

        let prepared = PreparedMutation::from_batch(record.mutation_id.clone(), pending.batch);
        match self.graph.compare_and_apply(
            pot_id,
            pending.expected_version,
            &prepared,
            Some(&pending.provenance),
        ) {
            Ok(applied) => {
                if applied.disposition == WriteDisposition::Applied {
                    self.index_pot_claims(pot_id).map_err(store_to_proto)?;
                }
                let mut committed = applying.clone();
                committed.status = PlanStatus::Committed;
                committed.committed_revision = Some(applied.revision);
                committed.updated_at = now_utc_micros();
                let _ = self.plans.compare_and_set(&applying, &committed);

                Ok(serde_json::json!({
                    "ok": true,
                    "plan_id": plan_id.0,
                    "status": PlanStatus::Committed,
                    "disposition": applied.disposition,
                    "revision": applied.revision.0,
                    "entities_written": applied.result.entities_written,
                    "claims_written": applied.result.claims_written,
                    "claims_closed": applied.result.claims_closed,
                    "commit_id": applied.result.commit_id,
                }))
            }
            Err(StoreError::VersionConflict { expected, actual }) => {
                let mut conflict = applying.clone();
                conflict.status = PlanStatus::Conflict;
                conflict.updated_at = now_utc_micros();
                let _ = self.plans.compare_and_set(&applying, &conflict);
                Err(ProtocolError::domain(
                    "version_conflict",
                    format!(
                        "graph revision changed from {} to {} before commit",
                        expected.0, actual.0
                    ),
                ))
            }
            Err(e) => Err(store_to_proto(e)),
        }
    }

    fn op_commit_status(
        &self,
        pot_id: &PotId,
        payload: &serde_json::Value,
    ) -> Result<serde_json::Value, ProtocolError> {
        let plan_id_str = payload
            .get("plan_id")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| ProtocolError::domain("validation_error", "plan_id is required"))?;
        let record = self
            .plans
            .get(pot_id, &PlanId(plan_id_str.to_string()))
            .map_err(store_to_proto)?
            .ok_or_else(|| {
                ProtocolError::domain("plan_not_found", format!("no plan {plan_id_str}"))
            })?;
        Ok(serde_json::to_value(record).unwrap_or_default())
    }

    fn op_history(
        &self,
        pot_id: &PotId,
        payload: &serde_json::Value,
    ) -> Result<serde_json::Value, ProtocolError> {
        let limit = payload
            .get("limit")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(50) as usize;
        let mut records = self.plans.list(pot_id).map_err(store_to_proto)?;
        records.sort_by_key(|record| std::cmp::Reverse(record.created_at));
        records.truncate(limit);
        Ok(serde_json::json!({
            "pot_id": pot_id.as_str(),
            "plans": records,
            "total": records.len(),
        }))
    }

    fn op_search(
        &self,
        pot_id: &PotId,
        payload: &serde_json::Value,
    ) -> Result<serde_json::Value, ProtocolError> {
        let query = payload
            .get("query")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .trim();
        let limit = payload
            .get("limit")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(10)
            .clamp(1, 200) as usize;
        let include_invalidated = payload
            .get("include_invalidated")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        let environment = payload
            .get("environment")
            .and_then(serde_json::Value::as_str)
            .map(str::to_string);
        let subgraph = payload
            .get("subgraph")
            .and_then(serde_json::Value::as_str)
            .map(str::to_string);
        let freshness = match payload
            .get("freshness")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("balanced")
        {
            "fresh" => FreshnessPreference::Fresh,
            "historical" => FreshnessPreference::Historical,
            _ => FreshnessPreference::Balanced,
        };

        let claims = self
            .graph
            .find_claims(&ClaimQueryFilter {
                pot_id: pot_id.as_str().to_string(),
                subgraph,
                environment,
                include_invalidated,
                include_retired: false,
                ..Default::default()
            })
            .map_err(store_to_proto)?;

        let mut sim_map: BTreeMap<u32, f64> = BTreeMap::new();
        if !query.is_empty() && !claims.is_empty() {
            if let Some(embedder) = &self.embedder {
                self.vectors
                    .check_or_bind_embedder(pot_id, embedder.embedder_id(), embedder.dimensions())
                    .map_err(store_to_proto)?;
                let mut bitmap = RoaringBitmap::new();
                for c in &claims {
                    bitmap.insert(claim_vector_id(c));
                }
                let qvec = embedder.embed(query).map_err(store_to_proto)?;
                let mut hits = self
                    .vectors
                    .search_filtered(pot_id, &qvec, &bitmap, claims.len().min(500))
                    .map_err(store_to_proto)?;
                // Lazy backfill if claims were inserted directly into the graph
                // store without going through `op_record`/`op_commit`.
                if hits.is_empty() {
                    self.index_pot_claims(pot_id).map_err(store_to_proto)?;
                    hits = self
                        .vectors
                        .search_filtered(pot_id, &qvec, &bitmap, claims.len().min(500))
                        .map_err(store_to_proto)?;
                }
                for (id, score) in hits {
                    sim_map.insert(id, (score as f64).clamp(0.0, 1.0));
                }
            }
        }

        let query_lower = query.to_ascii_lowercase();
        let candidates: Vec<Candidate<ClaimRow>> = claims
            .into_iter()
            .map(|c| {
                let id = claim_vector_id(&c);
                let mut sim = sim_map.get(&id).copied();
                if !query_lower.is_empty() {
                    let hay = claim_embedding_text(&c).to_ascii_lowercase();
                    if hay.contains(&query_lower) {
                        sim = Some(sim.unwrap_or(0.0).max(0.85));
                    }
                }
                let candidate_key = format!("{}::{}", c.claim_key, c.record_id);
                let strength = Some(c.evidence_strength);
                let valid_at = c.observed_at.or(c.interval.valid_at);
                let invalid_at = c.interval.invalid_at;
                let confidence = c.confidence;
                let corr = c.source_refs.len().max(1) as u32;
                Candidate {
                    candidate_key,
                    payload: c,
                    strength,
                    valid_at,
                    corroboration_count: corr,
                    scope_overlap: Some(1.0),
                    semantic_similarity: sim,
                    coverage_status: Some(CoverageStatus::Complete),
                    confidence,
                    invalid_at,
                }
            })
            .collect();

        let now = now_utc_micros();
        let ctx = TaskContext {
            pot_id: pot_id.0.clone(),
            freshness_preference: freshness,
            now,
            query: if query.is_empty() {
                None
            } else {
                Some(query.to_string())
            },
        };
        let mut ranked = rank_candidates(candidates, &ctx, DEFAULT_HALF_LIFE_SECS);
        let total = ranked.len();
        ranked.truncate(limit);

        let include_resources = payload
            .get("include_resources")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(true);
        let resource_results = if include_resources && !query.is_empty() {
            if let Some(res) = &self.resources {
                res.search_resources(pot_id, query, self.embedder_dyn(), limit)
                    .map_err(store_to_proto)?
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };

        let coverage = if ranked.is_empty() && resource_results.is_empty() {
            "no_coverage"
        } else {
            "complete"
        };

        let items: Vec<serde_json::Value> = ranked
            .into_iter()
            .map(|r| {
                let c = r.candidate.payload;
                let summary = c
                    .fact
                    .clone()
                    .or_else(|| c.description.clone())
                    .unwrap_or_default();
                serde_json::json!({
                    "claim_key": c.claim_key,
                    "record_id": c.record_id,
                    "subject_key": c.subject_key,
                    "predicate": c.predicate,
                    "object_key": c.object_key,
                    "subgraph": c.subgraph,
                    "summary": summary,
                    "truth": c.truth,
                    "strength": c.evidence_strength,
                    "confidence": c.confidence,
                    "observed_at": c.observed_at.map(|t| t.to_iso8601()),
                    "invalidated": r.breakdown.invalidated,
                    "score": r.score,
                    "breakdown": r.breakdown,
                })
            })
            .collect();

        Ok(serde_json::json!({
            "pot_id": pot_id.as_str(),
            "query": query,
            "coverage": coverage,
            "total": total,
            "results": items,
            "resource_results": resource_results,
        }))
    }

    fn op_resolve(
        &self,
        pot_id: &PotId,
        payload: &serde_json::Value,
    ) -> Result<serde_json::Value, ProtocolError> {
        let search_res = self.op_search(pot_id, payload)?;
        let entities_res = self.op_search_entities(pot_id, payload)?;
        Ok(serde_json::json!({
            "pot_id": pot_id.as_str(),
            "query": payload.get("query").and_then(serde_json::Value::as_str).unwrap_or(""),
            "claims": search_res.get("results").cloned().unwrap_or_else(|| serde_json::json!([])),
            "entities": entities_res.get("entities").cloned().unwrap_or_else(|| serde_json::json!([])),
            "coverage": search_res.get("coverage").cloned().unwrap_or_else(|| serde_json::json!("no_coverage")),
        }))
    }

    fn op_describe(
        &self,
        pot_id: &PotId,
        payload: &serde_json::Value,
    ) -> Result<serde_json::Value, ProtocolError> {
        let key_str = payload
            .get("key")
            .or_else(|| payload.get("entity_key"))
            .and_then(serde_json::Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| ProtocolError::domain("validation_error", "key is required"))?;
        let ek = EntityKey(key_str.to_string());

        let labels_map = self
            .graph
            .entity_labels(pot_id, std::slice::from_ref(&ek))
            .map_err(store_to_proto)?;
        let props_map = self
            .graph
            .entity_properties_many(pot_id, std::slice::from_ref(&ek))
            .map_err(store_to_proto)?;

        if !labels_map.contains_key(&ek) {
            return Err(ProtocolError::domain(
                "entity_not_found",
                format!("no entity matching '{key_str}'"),
            ));
        }

        let outgoing = self
            .graph
            .find_claims(&ClaimQueryFilter {
                pot_id: pot_id.as_str().to_string(),
                subject_keys: vec![key_str.to_string()],
                ..Default::default()
            })
            .map_err(store_to_proto)?;
        let incoming = self
            .graph
            .find_claims(&ClaimQueryFilter {
                pot_id: pot_id.as_str().to_string(),
                object_keys: vec![key_str.to_string()],
                ..Default::default()
            })
            .map_err(store_to_proto)?;

        Ok(serde_json::json!({
            "pot_id": pot_id.as_str(),
            "key": key_str,
            "labels": labels_map.get(&ek).cloned().unwrap_or_default(),
            "properties": props_map.get(&ek).cloned().unwrap_or_default(),
            "outgoing_claims": outgoing,
            "incoming_claims": incoming,
        }))
    }

    fn op_read(
        &self,
        pot_id: &PotId,
        payload: &serde_json::Value,
    ) -> Result<serde_json::Value, ProtocolError> {
        let subgraph = payload
            .get("subgraph")
            .and_then(serde_json::Value::as_str)
            .map(str::to_string);
        let environment = payload
            .get("environment")
            .and_then(serde_json::Value::as_str)
            .map(str::to_string);
        let include_invalidated = payload
            .get("include_invalidated")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        let limit = payload
            .get("limit")
            .and_then(serde_json::Value::as_u64)
            .map(|n| n as usize);

        let filter = ClaimQueryFilter {
            pot_id: pot_id.as_str().to_string(),
            subgraph: subgraph.clone(),
            environment,
            include_invalidated,
            include_retired: false,
            limit,
            ..Default::default()
        };
        let slice = self.graph.slice(&filter).map_err(store_to_proto)?;
        Ok(serde_json::json!({
            "pot_id": pot_id.as_str(),
            "subgraph": subgraph,
            "view": payload.get("view").and_then(serde_json::Value::as_str).unwrap_or("all"),
            "entities": slice.entities,
            "claims": slice.claims,
        }))
    }

    fn op_search_entities(
        &self,
        pot_id: &PotId,
        payload: &serde_json::Value,
    ) -> Result<serde_json::Value, ProtocolError> {
        let query = payload
            .get("query")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .to_ascii_lowercase();
        let entity_type = payload
            .get("type")
            .and_then(serde_json::Value::as_str)
            .map(str::to_string);
        let predicate = payload
            .get("predicate")
            .and_then(serde_json::Value::as_str)
            .map(str::to_string);
        let limit = payload
            .get("limit")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(15)
            .clamp(1, 200) as usize;

        let slice = self
            .graph
            .slice(&ClaimQueryFilter {
                pot_id: pot_id.as_str().to_string(),
                predicates: predicate.into_iter().collect(),
                include_invalidated: false,
                include_retired: false,
                ..Default::default()
            })
            .map_err(store_to_proto)?;

        let mut matches = Vec::new();
        for ent in slice.entities {
            if let Some(ref ty) = entity_type {
                let matched_label = ent
                    .labels
                    .iter()
                    .any(|l| l.spec().name.eq_ignore_ascii_case(ty));
                if !matched_label {
                    continue;
                }
            }
            if !query.is_empty() {
                let mut hay = ent.key.as_str().to_ascii_lowercase();
                for v in ent.properties.values() {
                    if let Some(s) = v.as_str() {
                        hay.push(' ');
                        hay.push_str(&s.to_ascii_lowercase());
                    }
                }
                if !hay.contains(&query) {
                    continue;
                }
            }
            let supporting: Vec<&ClaimRow> = slice
                .claims
                .iter()
                .filter(|c| c.subject_key == ent.key.as_str() || c.object_key == ent.key.as_str())
                .take(5)
                .collect();
            matches.push(serde_json::json!({
                "key": ent.key.as_str(),
                "labels": ent.labels,
                "properties": ent.properties,
                "supporting_claims": supporting,
            }));
            if matches.len() >= limit {
                break;
            }
        }

        Ok(serde_json::json!({
            "pot_id": pot_id.as_str(),
            "query": query,
            "total": matches.len(),
            "entities": matches,
        }))
    }

    fn op_neighborhood(
        &self,
        pot_id: &PotId,
        payload: &serde_json::Value,
    ) -> Result<serde_json::Value, ProtocolError> {
        let key_str = payload
            .get("key")
            .or_else(|| payload.get("entity_key"))
            .and_then(serde_json::Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| ProtocolError::domain("validation_error", "key is required"))?;
        let depth = payload
            .get("depth")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(1)
            .clamp(1, 4) as u8;
        let limit = payload
            .get("limit")
            .and_then(serde_json::Value::as_u64)
            .map(|n| n as usize);

        let slice = self
            .graph
            .neighborhood(pot_id, &EntityKey(key_str.to_string()), depth, limit)
            .map_err(store_to_proto)?;
        Ok(serde_json::json!({
            "pot_id": pot_id.as_str(),
            "center": key_str,
            "depth": depth,
            "entities": slice.entities,
            "claims": slice.claims,
        }))
    }

    fn op_graph_slice(
        &self,
        pot_id: &PotId,
        payload: &serde_json::Value,
    ) -> Result<serde_json::Value, ProtocolError> {
        let include_invalidated = payload
            .get("include_invalidated")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        let limit = payload
            .get("limit")
            .and_then(serde_json::Value::as_u64)
            .map(|n| n as usize);
        let slice = self
            .graph
            .slice(&ClaimQueryFilter {
                pot_id: pot_id.as_str().to_string(),
                include_invalidated,
                include_retired: false,
                limit,
                ..Default::default()
            })
            .map_err(store_to_proto)?;
        Ok(serde_json::json!({
            "pot_id": pot_id.as_str(),
            "entities": slice.entities,
            "claims": slice.claims,
        }))
    }

    fn op_export_snapshot(&self, pot_id: &PotId) -> Result<serde_json::Value, ProtocolError> {
        let snap = self.graph.export_snapshot(pot_id).map_err(store_to_proto)?;
        serde_json::to_value(snap)
            .map_err(|e| ProtocolError::domain("snapshot_error", e.to_string()))
    }

    fn op_import_snapshot(
        &self,
        pot_id: &PotId,
        payload: &serde_json::Value,
    ) -> Result<serde_json::Value, ProtocolError> {
        let raw_snap = payload.get("snapshot").unwrap_or(payload);
        let normalized = normalize_snapshot_v2(raw_snap, pot_id.as_str())
            .map_err(|e| ProtocolError::domain("validation_error", e.to_string()))?;

        let existing = self.graph.export_snapshot(pot_id).map_err(store_to_proto)?;
        if !existing.entities.is_empty() || !existing.claims.is_empty() {
            validate_snapshot_merge(&existing.entities, &existing.claims, &normalized)
                .map_err(|e| ProtocolError::domain("snapshot_merge_conflict", e.to_string()))?;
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
    ) -> Result<serde_json::Value, ProtocolError> {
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

    fn op_journal_status(&self, pot_id: &PotId) -> Result<serde_json::Value, ProtocolError> {
        let status = self.graph.journal_status(pot_id).map_err(store_to_proto)?;
        serde_json::to_value(status)
            .map_err(|e| ProtocolError::domain("journal_error", e.to_string()))
    }

    fn op_commits(
        &self,
        pot_id: &PotId,
        payload: &serde_json::Value,
    ) -> Result<serde_json::Value, ProtocolError> {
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
    ) -> Result<serde_json::Value, ProtocolError> {
        let commit_id = payload
            .get("commit_id")
            .and_then(serde_json::Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| ProtocolError::domain("validation_error", "commit_id is required"))?;
        let detail = self
            .graph
            .get_commit(pot_id, commit_id)
            .map_err(store_to_proto)?
            .ok_or_else(|| {
                ProtocolError::domain("commit_not_found", format!("no commit '{commit_id}'"))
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
    ) -> Result<serde_json::Value, ProtocolError> {
        let target_commit_id = payload
            .get("target_commit_id")
            .or_else(|| payload.get("commit_id"))
            .and_then(serde_json::Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| {
                ProtocolError::domain("validation_error", "target_commit_id is required")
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
    ) -> Result<serde_json::Value, ProtocolError> {
        let preview_id = payload
            .get("preview_id")
            .and_then(serde_json::Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| ProtocolError::domain("validation_error", "preview_id is required"))?;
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

    fn op_disable_rollback(&self, pot_id: &PotId) -> Result<serde_json::Value, ProtocolError> {
        self.graph
            .set_rollback_enabled(pot_id, false)
            .map_err(store_to_proto)?;
        let status = self.graph.journal_status(pot_id).map_err(store_to_proto)?;
        Ok(serde_json::json!({
            "ok": true,
            "journal": status,
        }))
    }

    fn op_quality(&self, pot_id: &PotId) -> Result<serde_json::Value, ProtocolError> {
        let counts = self.graph.counts(pot_id).map_err(store_to_proto)?;
        let slice = self
            .graph
            .slice(&ClaimQueryFilter {
                pot_id: pot_id.as_str().to_string(),
                include_invalidated: true,
                include_retired: false,
                ..Default::default()
            })
            .map_err(store_to_proto)?;

        let mut referenced: BTreeSet<&str> = BTreeSet::new();
        let mut low_confidence = 0usize;
        for c in &slice.claims {
            if c.interval.invalid_at.is_none() {
                referenced.insert(&c.subject_key);
                referenced.insert(&c.object_key);
                if c.confidence.unwrap_or(1.0) < 0.5 {
                    low_confidence += 1;
                }
            }
        }
        let orphan_entities: Vec<&str> = slice
            .entities
            .iter()
            .filter(|e| !referenced.contains(e.key.as_str()))
            .map(|e| e.key.as_str())
            .collect();

        Ok(serde_json::json!({
            "pot_id": pot_id.as_str(),
            "entity_count": counts.entity_count,
            "active_claim_count": counts.active_claim_count,
            "total_claim_count": counts.total_claim_count,
            "orphan_entity_count": orphan_entities.len(),
            "orphan_entities": orphan_entities,
            "low_confidence_claim_count": low_confidence,
        }))
    }

    // -----------------------------------------------------------------------
    // Inbox operations (7 ops)
    // -----------------------------------------------------------------------

    fn require_inbox(&self) -> Result<&Arc<dyn InboxStore>, ProtocolError> {
        self.inbox.as_ref().ok_or_else(|| {
            ProtocolError::unavailable("inbox_unavailable", "no inbox store configured on runtime")
        })
    }

    fn op_inbox_add(
        &self,
        pot_id: &PotId,
        payload: &serde_json::Value,
        actor_id: &str,
    ) -> Result<serde_json::Value, ProtocolError> {
        let inbox = self.require_inbox()?;
        let summary = payload
            .get("summary")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| ProtocolError::domain("validation_error", "summary is required"))?
            .to_string();
        let details = payload
            .get("details")
            .and_then(serde_json::Value::as_str)
            .map(str::to_string);
        let item_id = payload
            .get("item_id")
            .and_then(serde_json::Value::as_str)
            .map(str::to_string);
        let string_vec = |key: &str| -> Vec<String> {
            payload
                .get(key)
                .and_then(serde_json::Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(serde_json::Value::as_str)
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_default()
        };
        let created = inbox
            .add_inbox_item(
                pot_id,
                NewInboxItem {
                    item_id,
                    summary,
                    details,
                    evidence: string_vec("evidence"),
                    source_refs: string_vec("source_refs"),
                    suspected_subgraphs: string_vec("suspected_subgraphs"),
                    created_by: payload
                        .get("created_by")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or(actor_id)
                        .to_string(),
                    created_at: now_utc_micros(),
                },
            )
            .map_err(store_to_proto)?;
        serde_json::to_value(created)
            .map_err(|e| ProtocolError::domain("internal_error", e.to_string()))
    }

    fn op_inbox_list(
        &self,
        pot_id: &PotId,
        payload: &serde_json::Value,
    ) -> Result<serde_json::Value, ProtocolError> {
        let inbox = self.require_inbox()?;
        let status = match payload.get("status").and_then(serde_json::Value::as_str) {
            None | Some("") | Some("all") => None,
            Some("pending") => Some(InboxStatus::Pending),
            Some("claimed") => Some(InboxStatus::Claimed),
            Some("applied") => Some(InboxStatus::Applied),
            Some("rejected") => Some(InboxStatus::Rejected),
            Some("closed") => Some(InboxStatus::Closed),
            Some(other) => {
                return Err(ProtocolError::domain(
                    "validation_error",
                    format!("unknown inbox status '{other}'"),
                ));
            }
        };
        let limit = payload
            .get("limit")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(50)
            .clamp(1, 500) as usize;
        let items = inbox
            .list_inbox_items(pot_id, status, limit)
            .map_err(store_to_proto)?;
        Ok(serde_json::json!({
            "pot_id": pot_id.as_str(),
            "count": items.len(),
            "items": items,
        }))
    }

    fn op_inbox_show(
        &self,
        pot_id: &PotId,
        payload: &serde_json::Value,
    ) -> Result<serde_json::Value, ProtocolError> {
        let inbox = self.require_inbox()?;
        let item_id = payload
            .get("item_id")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| ProtocolError::domain("validation_error", "item_id is required"))?;
        let item = inbox
            .get_inbox_item(pot_id, item_id)
            .map_err(store_to_proto)?
            .ok_or_else(|| {
                ProtocolError::domain("not_found", format!("inbox item '{item_id}' not found"))
            })?;
        serde_json::to_value(item)
            .map_err(|e| ProtocolError::domain("internal_error", e.to_string()))
    }

    fn op_inbox_claim(
        &self,
        pot_id: &PotId,
        payload: &serde_json::Value,
        actor_id: &str,
    ) -> Result<serde_json::Value, ProtocolError> {
        let inbox = self.require_inbox()?;
        let item_id = payload
            .get("item_id")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| ProtocolError::domain("validation_error", "item_id is required"))?;
        let actor = payload
            .get("actor")
            .and_then(serde_json::Value::as_str)
            .unwrap_or(actor_id);
        let lease_secs = payload
            .get("lease_secs")
            .and_then(serde_json::Value::as_i64)
            .unwrap_or(300)
            .clamp(1, 86_400);
        let item = inbox
            .claim_inbox_item(pot_id, item_id, actor, now_utc_micros(), lease_secs)
            .map_err(store_to_proto)?;
        serde_json::to_value(item)
            .map_err(|e| ProtocolError::domain("internal_error", e.to_string()))
    }

    fn op_inbox_mark_applied(
        &self,
        pot_id: &PotId,
        payload: &serde_json::Value,
        actor_id: &str,
    ) -> Result<serde_json::Value, ProtocolError> {
        let inbox = self.require_inbox()?;
        let item_id = payload
            .get("item_id")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| ProtocolError::domain("validation_error", "item_id is required"))?;
        let actor = payload
            .get("actor")
            .and_then(serde_json::Value::as_str)
            .unwrap_or(actor_id);
        let plan_id = payload
            .get("plan_id")
            .and_then(serde_json::Value::as_str)
            .map(str::to_string);
        let mutation_id = payload
            .get("mutation_id")
            .and_then(serde_json::Value::as_str)
            .map(str::to_string);
        let item = inbox
            .mark_inbox_applied(
                pot_id,
                item_id,
                actor,
                now_utc_micros(),
                plan_id,
                mutation_id,
            )
            .map_err(store_to_proto)?;
        serde_json::to_value(item)
            .map_err(|e| ProtocolError::domain("internal_error", e.to_string()))
    }

    fn op_inbox_mark_rejected(
        &self,
        pot_id: &PotId,
        payload: &serde_json::Value,
        actor_id: &str,
    ) -> Result<serde_json::Value, ProtocolError> {
        let inbox = self.require_inbox()?;
        let item_id = payload
            .get("item_id")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| ProtocolError::domain("validation_error", "item_id is required"))?;
        let actor = payload
            .get("actor")
            .and_then(serde_json::Value::as_str)
            .unwrap_or(actor_id);
        let reason = payload
            .get("reason")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| ProtocolError::domain("validation_error", "reason is required"))?
            .to_string();
        let item = inbox
            .mark_inbox_rejected(pot_id, item_id, actor, now_utc_micros(), reason)
            .map_err(store_to_proto)?;
        serde_json::to_value(item)
            .map_err(|e| ProtocolError::domain("internal_error", e.to_string()))
    }

    fn op_inbox_close(
        &self,
        pot_id: &PotId,
        payload: &serde_json::Value,
        actor_id: &str,
    ) -> Result<serde_json::Value, ProtocolError> {
        let inbox = self.require_inbox()?;
        let item_id = payload
            .get("item_id")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| ProtocolError::domain("validation_error", "item_id is required"))?;
        let actor = payload
            .get("actor")
            .and_then(serde_json::Value::as_str)
            .unwrap_or(actor_id);
        let item = inbox
            .close_inbox_item(pot_id, item_id, actor, now_utc_micros())
            .map_err(store_to_proto)?;
        serde_json::to_value(item)
            .map_err(|e| ProtocolError::domain("internal_error", e.to_string()))
    }

    // -----------------------------------------------------------------------
    // Resource store & hybrid FTS5+SQ8 index operations (8 ops)
    // -----------------------------------------------------------------------

    fn require_resources(&self) -> Result<&Arc<dyn ResourceBackend>, ProtocolError> {
        self.resources.as_ref().ok_or_else(|| {
            ProtocolError::unavailable(
                "resource_store_unavailable",
                "no resource store configured on runtime",
            )
        })
    }

    fn op_resource_import(
        &self,
        pot_id: &PotId,
        payload: &serde_json::Value,
    ) -> Result<serde_json::Value, ProtocolError> {
        let resources = self.require_resources()?;
        let slug = payload
            .get("slug")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| ProtocolError::domain("validation_error", "slug is required"))?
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
                ProtocolError::domain("validation_error", format!("invalid chunks: {e}"))
            })?
        } else {
            let body = payload
                .get("body")
                .or_else(|| payload.get("content"))
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| {
                    ProtocolError::domain("validation_error", "chunks or body/content is required")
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
            .map_err(|e| ProtocolError::domain("internal_error", e.to_string()))
    }

    fn op_resource_get(
        &self,
        pot_id: &PotId,
        payload: &serde_json::Value,
    ) -> Result<serde_json::Value, ProtocolError> {
        let resources = self.require_resources()?;
        let slug = payload
            .get("slug")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| ProtocolError::domain("validation_error", "slug is required"))?;
        let doc = resources
            .get_resource(pot_id, slug)
            .map_err(store_to_proto)?
            .ok_or_else(|| {
                ProtocolError::domain("not_found", format!("resource '{slug}' not found"))
            })?;
        serde_json::to_value(doc)
            .map_err(|e| ProtocolError::domain("internal_error", e.to_string()))
    }

    fn op_resource_list(&self, pot_id: &PotId) -> Result<serde_json::Value, ProtocolError> {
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
    ) -> Result<serde_json::Value, ProtocolError> {
        let resources = self.require_resources()?;
        let slug = payload
            .get("slug")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| ProtocolError::domain("validation_error", "slug is required"))?;
        let removed = resources
            .remove_resource(pot_id, slug)
            .map_err(store_to_proto)?;
        Ok(serde_json::json!({
            "pot_id": pot_id.as_str(),
            "slug": slug,
            "removed": removed,
        }))
    }

    fn op_resource_status(&self, pot_id: &PotId) -> Result<serde_json::Value, ProtocolError> {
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

    fn op_resource_index_status(&self, pot_id: &PotId) -> Result<serde_json::Value, ProtocolError> {
        let resources = self.require_resources()?;
        let status = resources
            .resource_index_status(pot_id)
            .map_err(store_to_proto)?;
        serde_json::to_value(status)
            .map_err(|e| ProtocolError::domain("internal_error", e.to_string()))
    }

    fn op_resource_index_build(&self, pot_id: &PotId) -> Result<serde_json::Value, ProtocolError> {
        let resources = self.require_resources()?;
        let status = resources
            .build_resource_index(pot_id, self.embedder_dyn())
            .map_err(store_to_proto)?;
        serde_json::to_value(status)
            .map_err(|e| ProtocolError::domain("internal_error", e.to_string()))
    }

    fn op_resource_index_rebuild(
        &self,
        pot_id: &PotId,
    ) -> Result<serde_json::Value, ProtocolError> {
        let resources = self.require_resources()?;
        let status = resources
            .rebuild_resource_index(pot_id, self.embedder_dyn())
            .map_err(store_to_proto)?;
        serde_json::to_value(status)
            .map_err(|e| ProtocolError::domain("internal_error", e.to_string()))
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

fn default_label_for_pattern(pat: EndpointPattern) -> EntityLabel {
    match pat {
        EndpointPattern::Exact(label) => label,
        EndpointPattern::Scope => EntityLabel::Service,
        EndpointPattern::Activity => EntityLabel::Activity,
        EndpointPattern::Wildcard => EntityLabel::Service,
    }
}

/// Convert either a full `SemanticMutationRequest` JSON payload (`operations` array)
/// or a CLI-friendly shorthand (`subject`, `predicate`, `object`, `summary`, `truth`,
/// `idempotency_key`) into a canonical `SemanticMutationRequest`.
fn parse_record_or_semantic_request(
    pot_id: &PotId,
    payload: &serde_json::Value,
    actor_id: &str,
) -> Result<SemanticMutationRequest, ProtocolError> {
    if payload.get("operations").is_some() {
        let mut req: SemanticMutationRequest =
            serde_json::from_value(payload.clone()).map_err(|e| {
                ProtocolError::domain(
                    "validation_error",
                    format!("invalid semantic mutation request: {e}"),
                )
            })?;
        if req.pot_id.trim().is_empty() {
            req.pot_id = pot_id.0.clone();
        }
        return Ok(req);
    }

    let predicate = payload
        .get("predicate")
        .and_then(serde_json::Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| ProtocolError::domain("validation_error", "predicate is required"))?;
    let edge = EdgeType::from_name(predicate).ok_or_else(|| {
        ProtocolError::domain(
            "validation_error",
            format!("unknown predicate '{predicate}'"),
        )
    })?;
    let spec = edge.spec();
    let (subj_pat, obj_pat) = spec
        .allowed_pairs
        .first()
        .copied()
        .unwrap_or((EndpointPattern::Wildcard, EndpointPattern::Wildcard));

    let subject_raw = payload
        .get("subject")
        .and_then(serde_json::Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| ProtocolError::domain("validation_error", "subject is required"))?;
    let object_raw = payload
        .get("object")
        .and_then(serde_json::Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| ProtocolError::domain("validation_error", "object is required"))?;

    let subject = resolve_entity_ref(subject_raw, default_label_for_pattern(subj_pat))?;
    let object = resolve_entity_ref(object_raw, default_label_for_pattern(obj_pat))?;

    let summary = payload
        .get("summary")
        .or_else(|| payload.get("description"))
        .and_then(serde_json::Value::as_str)
        .map(str::to_string);

    let truth_str = payload
        .get("truth")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("agent_claim");
    let truth = TruthClass::from_str_opt(truth_str).ok_or_else(|| {
        ProtocolError::domain(
            "validation_error",
            format!("unknown truth class '{truth_str}'"),
        )
    })?;

    let confidence = payload
        .get("confidence")
        .and_then(serde_json::Value::as_f64)
        .unwrap_or(0.9);

    let evidence = if let Some(arr) = payload
        .get("evidence")
        .and_then(serde_json::Value::as_array)
    {
        serde_json::from_value::<Vec<EvidenceRef>>(serde_json::Value::Array(arr.clone())).map_err(
            |e| ProtocolError::domain("validation_error", format!("invalid evidence: {e}")),
        )?
    } else if truth.requires_strong_evidence() {
        vec![EvidenceRef {
            source_ref: format!("cli:record:{actor_id}"),
            authority: SourceAuthority::UserStatement,
            metadata: BTreeMap::new(),
        }]
    } else {
        vec![EvidenceRef {
            source_ref: format!("cli:record:{actor_id}"),
            authority: SourceAuthority::AgentObservation,
            metadata: BTreeMap::new(),
        }]
    };

    let environment = payload
        .get("environment")
        .and_then(serde_json::Value::as_str)
        .map(str::to_string);
    let idempotency_key = payload
        .get("idempotency_key")
        .and_then(serde_json::Value::as_str)
        .map(str::to_string);

    let mutation = SemanticMutation {
        op: SemanticMutationOp::AssertClaim,
        subject: Some(subject),
        object: Some(object),
        predicate: Some(predicate.to_string()),
        value: None,
        truth: Some(truth),
        confidence: Some(confidence),
        description: summary,
        environment,
        subgraph: Some(subgraph_for_predicate(predicate).to_string()),
        evidence,
        valid_from: None,
        valid_until: None,
        observed_at: None,
        occurred_at: None,
        verb: None,
        reason: None,
        superseded_by: None,
        patch: BTreeMap::new(),
    };

    Ok(SemanticMutationRequest {
        pot_id: pot_id.0.clone(),
        graph_contract_version: Some(GRAPH_CONTRACT_VERSION.to_string()),
        operations: vec![mutation],
        idempotency_key,
        created_by: MutationActor {
            surface: Some("cli".to_string()),
            harness: Some("potpie-rust".to_string()),
            user: Some(actor_id.to_string()),
        },
        approved_by: None,
        allow_review_required: true,
        expected_subgraph_versions: BTreeMap::new(),
    })
}

fn resolve_entity_ref(
    raw: &str,
    fallback_label: EntityLabel,
) -> Result<GraphEntityRef, ProtocolError> {
    if let Some(prefix) = entity_key_prefix(raw) {
        if let Some(label) = EntityLabel::from_prefix(prefix) {
            return Ok(GraphEntityRef {
                key: raw.to_string(),
                entity_type: Some(label),
                name: None,
                summary: None,
                description: None,
                properties: BTreeMap::new(),
            });
        }
    }
    let key = mint_entity_key(fallback_label, EntityKeyInput::Name(raw), &[]).map_err(|e| {
        ProtocolError::domain("validation_error", format!("invalid entity '{raw}': {e}"))
    })?;
    Ok(GraphEntityRef {
        key,
        entity_type: Some(fallback_label),
        name: Some(raw.to_string()),
        summary: None,
        description: None,
        properties: BTreeMap::new(),
    })
}

pub fn store_to_proto(err: StoreError) -> ProtocolError {
    match err {
        StoreError::VersionConflict { expected, actual } => ProtocolError::domain(
            "version_conflict",
            format!("expected revision {}, actual {}", expected.0, actual.0),
        ),
        StoreError::MutationExecutionReuse { mutation_id } => ProtocolError::domain(
            "mutation_execution_reuse",
            format!("mutation_id '{mutation_id}' already used with a different batch"),
        ),
        StoreError::IdempotencyConflict { key } => ProtocolError::domain(
            "idempotency_conflict",
            format!("idempotency key '{key}' is already owned by a different request"),
        ),
        StoreError::ResourceGuardActive { operation_id } => ProtocolError::domain(
            "resource_guard_active",
            format!("operation blocked by active resource guard '{operation_id}'"),
        ),
        StoreError::RollbackDisabled { pot_id } => ProtocolError::domain(
            "rollback_disabled",
            format!("rollback is permanently disabled for pot '{pot_id}'"),
        ),
        StoreError::PreviewStale { preview_id } => ProtocolError::domain(
            "preview_stale",
            format!("restore preview '{preview_id}' is stale or tampered"),
        ),
        StoreError::NotFound(msg) => ProtocolError::domain("not_found", msg),
        StoreError::Validation(msg) | StoreError::Lifecycle(msg) | StoreError::Snapshot(msg) => {
            ProtocolError::domain("validation_error", msg)
        }
        StoreError::Journal(msg) => ProtocolError::domain("journal_error", msg),
        StoreError::EmbedderMismatch { expected, actual } => ProtocolError {
            code: "embedder_mismatch".to_string(),
            message: format!(
                "vector index is bound to embedder '{expected}', but active embedder is '{actual}'"
            ),
            details: BTreeMap::from([
                ("expected".to_string(), serde_json::json!(expected)),
                ("actual".to_string(), serde_json::json!(actual)),
            ]),
            recommended_next_action: Some(
                "Run `potpie resource index rebuild` (or reindex) after switching embedders"
                    .to_string(),
            ),
            retry_posture: "do_not_retry".to_string(),
            category: "domain".to_string(),
        },
        StoreError::Internal(msg) => ProtocolError::unavailable("internal_error", msg),
    }
}
