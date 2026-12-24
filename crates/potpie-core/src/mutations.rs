//! Semantic mutation validation, risk classification, lowering, and deterministic
//! request/batch fingerprinting.
//!
//! Enforces invariants `MUT-1` through `MUT-4` from
//! `spec/rust-port/core-invariants.md`, matching
//! `semantic_mutation_validator.py`, `semantic_mutation_lowering.py`, and
//! `mutation_execution.py`.

use std::collections::btree_map::{BTreeMap, Entry};

use serde::{Deserialize, Deserializer, Serialize};
use thiserror::Error;

use crate::claims::{ClaimWriteResolution, UtcMicros};
use crate::identity::{
    canonical_entity_key, edge_identity_key, entity_key_matches_label, entity_key_prefix,
    make_claim_key, normalize_entity_key, sha256_hex, sha256_hex_prefix,
};
use crate::ontology::{
    EdgeType, EntityLabel, SemanticMutationOp, SourceAuthority, TruthClass, GRAPH_CONTRACT_VERSION,
    ONTOLOGY_VERSION,
};

/// The longest summary an entity keeps, before the ellipsis.
const MAX_SUMMARY_CHARS: usize = 320;

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum MutationValidationError {
    #[error("unsupported graph_contract_version: {0:?} (supported: {GRAPH_CONTRACT_VERSION})")]
    UnsupportedContractVersion(String),
    #[error("op[{index}]: {code}: {message}")]
    OperationInvalid {
        index: usize,
        code: &'static str,
        message: String,
    },
    #[error("mutation request has no operations")]
    EmptyOperations,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MutationRisk {
    Low,
    Medium,
    High,
}

fn trimmed<'de, D: Deserializer<'de>>(input: D) -> Result<String, D::Error> {
    Ok(String::deserialize(input)?.trim().to_owned())
}

fn trimmed_or_none<'de, D: Deserializer<'de>>(input: D) -> Result<Option<String>, D::Error> {
    let text = Option::<String>::deserialize(input)?;
    Ok(text
        .map(|text| text.trim().to_owned())
        .filter(|text| !text.is_empty()))
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvidenceRef {
    #[serde(deserialize_with = "trimmed")]
    pub source_ref: String,
    #[serde(default)]
    pub authority: Option<SourceAuthority>,
    #[serde(default)]
    pub metadata: BTreeMap<String, serde_json::Value>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphEntityRef {
    pub key: String,
    #[serde(rename = "type", default)]
    pub entity_type: Option<EntityLabel>,
    #[serde(default, deserialize_with = "trimmed_or_none")]
    pub name: Option<String>,
    #[serde(default, deserialize_with = "trimmed_or_none")]
    pub summary: Option<String>,
    #[serde(default, deserialize_with = "trimmed_or_none")]
    pub description: Option<String>,
    #[serde(default)]
    pub properties: BTreeMap<String, serde_json::Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SemanticMutation {
    pub op: SemanticMutationOp,
    #[serde(default)]
    pub subject: Option<GraphEntityRef>,
    #[serde(default)]
    pub object: Option<GraphEntityRef>,
    #[serde(default, deserialize_with = "trimmed_or_none")]
    pub predicate: Option<String>,
    #[serde(default)]
    pub value: Option<serde_json::Value>,
    #[serde(default)]
    pub truth: Option<TruthClass>,
    #[serde(default)]
    pub confidence: Option<f64>,
    #[serde(default, deserialize_with = "trimmed_or_none")]
    pub description: Option<String>,
    #[serde(default, deserialize_with = "trimmed_or_none")]
    pub environment: Option<String>,
    #[serde(default, deserialize_with = "trimmed_or_none")]
    pub subgraph: Option<String>,
    #[serde(default)]
    pub evidence: Vec<EvidenceRef>,
    #[serde(default)]
    pub valid_from: Option<UtcMicros>,
    #[serde(default)]
    pub valid_until: Option<UtcMicros>,
    #[serde(default)]
    pub observed_at: Option<UtcMicros>,
    #[serde(default)]
    pub occurred_at: Option<UtcMicros>,
    #[serde(default, deserialize_with = "trimmed_or_none")]
    pub verb: Option<String>,
    #[serde(default, deserialize_with = "trimmed_or_none")]
    pub reason: Option<String>,
    #[serde(default)]
    pub superseded_by: Option<GraphEntityRef>,
    #[serde(default)]
    pub patch: BTreeMap<String, serde_json::Value>,
    /// Facts about the claim itself, such as its code scope.
    #[serde(default)]
    pub extra: BTreeMap<String, serde_json::Value>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct MutationActor {
    #[serde(default, deserialize_with = "trimmed_or_none")]
    pub surface: Option<String>,
    #[serde(default, deserialize_with = "trimmed_or_none")]
    pub harness: Option<String>,
    #[serde(default, deserialize_with = "trimmed_or_none")]
    pub user: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SemanticMutationRequest {
    pub pot_id: String,
    #[serde(default)]
    pub graph_contract_version: Option<String>,
    pub operations: Vec<SemanticMutation>,
    #[serde(default)]
    pub idempotency_key: Option<String>,
    #[serde(default)]
    pub created_by: MutationActor,
    #[serde(default)]
    pub approved_by: Option<String>,
    #[serde(default)]
    pub allow_review_required: bool,
    #[serde(default)]
    pub expected_subgraph_versions: BTreeMap<String, u64>,
}

/// Structural entity write in a lowered `MutationBatch`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EntityUpsert {
    pub entity_key: String,
    pub labels: Vec<EntityLabel>,
    pub properties: BTreeMap<String, serde_json::Value>,
}

/// Structural claim / edge write in a lowered `MutationBatch`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EdgeUpsert {
    pub edge_type: String,
    pub from_entity_key: String,
    pub to_entity_key: String,
    pub properties: BTreeMap<String, serde_json::Value>,
}

/// Structural invalidation targeting an edge or entity.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InvalidationOp {
    pub target_entity_key: Option<String>,
    pub target_edge: Option<(String, String, String)>,
    pub reason: String,
    pub superseded_by_key: Option<String>,
    pub valid_to: UtcMicros,
    pub replacement_claim_key: Option<String>,
    #[serde(default)]
    pub target_claim_keys: Vec<String>,
    #[serde(default)]
    pub target_claim_record_ids: Vec<String>,
}

/// Backend-bound canonical mutation batch produced by lowering semantic mutations.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MutationBatch {
    #[serde(default)]
    pub reset_pot: bool,
    #[serde(default)]
    pub entity_upserts: Vec<EntityUpsert>,
    #[serde(default)]
    pub edge_upserts: Vec<EdgeUpsert>,
    #[serde(default)]
    pub invalidations: Vec<InvalidationOp>,
    #[serde(default)]
    pub claim_resolutions: Vec<ClaimWriteResolution>,
}

impl MutationBatch {
    pub fn has_work(&self) -> bool {
        self.reset_pot
            || !self.entity_upserts.is_empty()
            || !self.edge_upserts.is_empty()
            || !self.invalidations.is_empty()
    }
}

/// MUT-1: Only `None`, empty/whitespace, and `"v1.5"` are accepted.
pub fn validate_contract_version(
    version: Option<&str>,
) -> Result<&'static str, MutationValidationError> {
    match version.map(str::trim) {
        None | Some("") | Some(GRAPH_CONTRACT_VERSION) => Ok(GRAPH_CONTRACT_VERSION),
        Some(other) => Err(MutationValidationError::UnsupportedContractVersion(
            other.to_string(),
        )),
    }
}

/// MUT-2: Check evidence gate for a single `(truth, evidence)` pair.
pub fn check_evidence_gate(truth: TruthClass, evidence: &[EvidenceRef]) -> bool {
    if !truth.requires_strong_evidence() {
        return true;
    }
    evidence.iter().any(|ev| {
        !ev.source_ref.trim().is_empty() && ev.authority.is_some_and(SourceAuthority::is_strong)
    })
}

/// MUT-3: Validate an entity reference's key prefix against its declared label.
pub fn validate_entity_ref_prefix(entity: &GraphEntityRef) -> Result<EntityLabel, &'static str> {
    let key = normalize_entity_key(&entity.key);
    if key.is_empty() {
        return Err("entity key is empty");
    }
    match entity.entity_type {
        Some(declared) => {
            if !entity_key_matches_label(key, declared) {
                return Err("entity key prefix does not match declared EntityLabel");
            }
            Ok(declared)
        }
        None => {
            let prefix = entity_key_prefix(key).ok_or("entity key lacks canonical prefix")?;
            EntityLabel::from_prefix(prefix).ok_or("unknown entity key prefix")
        }
    }
}

/// Map a predicate to its canonical subgraph slice.
pub fn subgraph_for_predicate(predicate: &str) -> &'static str {
    let upper = predicate.trim().to_ascii_uppercase();
    match upper.as_str() {
        "PROVIDES" | "IMPLEMENTED_IN" => "features",
        "POLICY_APPLIES_TO" | "DECIDED" | "AFFECTS" => "decisions",
        "REPRODUCES" | "RESOLVED" | "ATTEMPTED_FIX_FAILED" | "VERIFIED" => "debugging",
        _ => match EdgeType::from_name(&upper).map(|e| e.spec().category) {
            Some("topology") => "infra_topology",
            Some("ownership") | Some("people") => "code_topology",
            Some("timeline") => "recent_changes",
            Some("knowledge") => "knowledge",
            Some("generic") => "admin",
            _ => "memory",
        },
    }
}

/// Risk level of one semantic operation.
pub const fn op_risk(op: SemanticMutationOp, truth: Option<TruthClass>) -> MutationRisk {
    match op {
        SemanticMutationOp::SupersedeClaim | SemanticMutationOp::MergeDuplicateEntities => {
            MutationRisk::High
        }
        SemanticMutationOp::EndRelationValidity
        | SemanticMutationOp::RetractClaim
        | SemanticMutationOp::PatchEntity
        | SemanticMutationOp::TransitionState => MutationRisk::Medium,
        SemanticMutationOp::LinkEntities | SemanticMutationOp::AssertClaim => match truth {
            Some(TruthClass::UserDecision) => MutationRisk::Medium,
            _ => MutationRisk::Low,
        },
        SemanticMutationOp::AppendEvent | SemanticMutationOp::UpsertEntity => MutationRisk::Low,
    }
}

/// Validate a semantic mutation request against MUT-1, MUT-2, MUT-3, and ontology endpoint rules.
pub fn validate_semantic_request(
    request: &SemanticMutationRequest,
) -> Result<MutationRisk, MutationValidationError> {
    validate_contract_version(request.graph_contract_version.as_deref())?;
    if request.operations.is_empty() {
        return Err(MutationValidationError::EmptyOperations);
    }

    let mut worst_risk = MutationRisk::Low;
    for (index, op) in request.operations.iter().enumerate() {
        worst_risk = worst_risk.max(validate_operation(index, op)?);
    }
    Ok(worst_risk)
}

/// Validate one operation of a request and classify its risk.
pub fn validate_operation(
    index: usize,
    op: &SemanticMutation,
) -> Result<MutationRisk, MutationValidationError> {
    let truth = op.truth.unwrap_or(TruthClass::AgentClaim);
    if matches!(
        op.op,
        SemanticMutationOp::LinkEntities
            | SemanticMutationOp::AssertClaim
            | SemanticMutationOp::SupersedeClaim
    ) && !check_evidence_gate(truth, &op.evidence)
    {
        return Err(MutationValidationError::OperationInvalid {
            index,
            code: "missing_evidence",
            message: format!(
                "truth class '{}' requires at least one strong-authority evidence reference",
                truth.as_str()
            ),
        });
    }

    if let Some(conf) = op.confidence {
        if !conf.is_finite() || !(0.0..=1.0).contains(&conf) {
            return Err(MutationValidationError::OperationInvalid {
                index,
                code: "invalid_confidence",
                message: "confidence must be finite and within [0.0, 1.0]".to_string(),
            });
        }
    }

    match op.op {
        SemanticMutationOp::UpsertEntity | SemanticMutationOp::PatchEntity => {
            let subj =
                op.subject
                    .as_ref()
                    .ok_or_else(|| MutationValidationError::OperationInvalid {
                        index,
                        code: "missing_subject",
                        message: "operation requires a subject entity".to_string(),
                    })?;
            validate_entity_ref_prefix(subj).map_err(|msg| {
                MutationValidationError::OperationInvalid {
                    index,
                    code: "invalid_entity_prefix",
                    message: msg.to_string(),
                }
            })?;
        }
        SemanticMutationOp::LinkEntities
        | SemanticMutationOp::AssertClaim
        | SemanticMutationOp::SupersedeClaim => {
            let subj =
                op.subject
                    .as_ref()
                    .ok_or_else(|| MutationValidationError::OperationInvalid {
                        index,
                        code: "missing_subject",
                        message: "claim operation requires a subject entity".to_string(),
                    })?;
            let subj_label = validate_entity_ref_prefix(subj).map_err(|msg| {
                MutationValidationError::OperationInvalid {
                    index,
                    code: "invalid_entity_prefix",
                    message: msg.to_string(),
                }
            })?;

            let pred_raw = op.predicate.as_deref().unwrap_or("").trim();
            if pred_raw.is_empty() {
                return Err(MutationValidationError::OperationInvalid {
                    index,
                    code: "missing_predicate",
                    message: "claim operation requires a predicate".to_string(),
                });
            }
            let pred_upper = pred_raw.to_ascii_uppercase();
            let edge_type = EdgeType::from_name(&pred_upper).ok_or_else(|| {
                MutationValidationError::OperationInvalid {
                    index,
                    code: "unknown_predicate",
                    message: format!("unknown predicate {pred_raw:?}"),
                }
            })?;

            if let Some(obj) = op.object.as_ref() {
                let obj_label = validate_entity_ref_prefix(obj).map_err(|msg| {
                    MutationValidationError::OperationInvalid {
                        index,
                        code: "invalid_entity_prefix",
                        message: msg.to_string(),
                    }
                })?;
                if !edge_type.allows_endpoints(subj_label, obj_label) {
                    return Err(MutationValidationError::OperationInvalid {
                        index,
                        code: "invalid_endpoints",
                        message: format!(
                            "{} does not allow {:?} -> {:?}",
                            edge_type.spec().name,
                            subj_label,
                            obj_label
                        ),
                    });
                }
            } else if matches!(
                op.op,
                SemanticMutationOp::LinkEntities | SemanticMutationOp::SupersedeClaim
            ) {
                return Err(MutationValidationError::OperationInvalid {
                    index,
                    code: "missing_object",
                    message: "operation requires an object entity".to_string(),
                });
            }

            if op.op == SemanticMutationOp::SupersedeClaim {
                let replacement = op.superseded_by.as_ref().ok_or_else(|| {
                    MutationValidationError::OperationInvalid {
                        index,
                        code: "missing_superseded_by",
                        message: "supersede_claim requires superseded_by".to_string(),
                    }
                })?;
                let repl_label = validate_entity_ref_prefix(replacement).map_err(|msg| {
                    MutationValidationError::OperationInvalid {
                        index,
                        code: "invalid_entity_prefix",
                        message: msg.to_string(),
                    }
                })?;
                if !edge_type.allows_endpoints(subj_label, repl_label) {
                    return Err(MutationValidationError::OperationInvalid {
                        index,
                        code: "invalid_endpoints",
                        message: format!(
                            "{} does not allow replacement {:?} -> {:?}",
                            edge_type.spec().name,
                            subj_label,
                            repl_label
                        ),
                    });
                }
            }
        }
        SemanticMutationOp::EndRelationValidity | SemanticMutationOp::RetractClaim => {
            if let Some(subj) = op.subject.as_ref() {
                validate_entity_ref_prefix(subj).map_err(|msg| {
                    MutationValidationError::OperationInvalid {
                        index,
                        code: "invalid_entity_prefix",
                        message: msg.to_string(),
                    }
                })?;
            }
            if let Some(obj) = op.object.as_ref() {
                validate_entity_ref_prefix(obj).map_err(|msg| {
                    MutationValidationError::OperationInvalid {
                        index,
                        code: "invalid_entity_prefix",
                        message: msg.to_string(),
                    }
                })?;
            }
        }
        SemanticMutationOp::AppendEvent
        | SemanticMutationOp::MergeDuplicateEntities
        | SemanticMutationOp::TransitionState => {
            if let Some(subj) = op.subject.as_ref() {
                validate_entity_ref_prefix(subj).map_err(|msg| {
                    MutationValidationError::OperationInvalid {
                        index,
                        code: "invalid_entity_prefix",
                        message: msg.to_string(),
                    }
                })?;
            }
            if let Some(obj) = op.object.as_ref() {
                validate_entity_ref_prefix(obj).map_err(|msg| {
                    MutationValidationError::OperationInvalid {
                        index,
                        code: "invalid_entity_prefix",
                        message: msg.to_string(),
                    }
                })?;
            }
        }
    }

    if let Some(key) = op.extra.keys().find(|key| key.starts_with('_')) {
        return Err(MutationValidationError::OperationInvalid {
            index,
            code: "reserved_extra",
            message: format!("extra key {key:?} is reserved for the engine"),
        });
    }

    Ok(op_risk(op.op, op.truth))
}

/// Lower a validated semantic mutation request into a deterministic `MutationBatch`.
pub fn lower_semantic_request(
    request: &SemanticMutationRequest,
    anchor: UtcMicros,
) -> Result<MutationBatch, MutationValidationError> {
    validate_semantic_request(request)?;

    let mut entity_by_key = Entities::new();
    let mut edge_upserts: Vec<EdgeUpsert> = Vec::new();
    let mut invalidations: Vec<InvalidationOp> = Vec::new();

    for op in &request.operations {
        match op.op {
            SemanticMutationOp::UpsertEntity => {
                if let Some(subj) = &op.subject {
                    ensure_entity(subj, &mut entity_by_key);
                }
            }
            SemanticMutationOp::PatchEntity => {
                if let Some(subj) = &op.subject {
                    let mut patched = subj.clone();
                    for (k, v) in &op.patch {
                        patched.properties.insert(k.clone(), v.clone());
                    }
                    patched.properties.insert(
                        "last_semantic_op".to_string(),
                        serde_json::Value::String("patch_entity".to_string()),
                    );
                    if let Some(reason) = &op.reason {
                        patched.properties.insert(
                            "last_patch_reason".to_string(),
                            serde_json::Value::String(reason.clone()),
                        );
                    }
                    ensure_entity(&patched, &mut entity_by_key);
                }
            }
            SemanticMutationOp::LinkEntities | SemanticMutationOp::AssertClaim => {
                lower_claim(op, request, anchor, &mut entity_by_key, &mut edge_upserts);
            }
            SemanticMutationOp::EndRelationValidity | SemanticMutationOp::RetractClaim => {
                let target_edge = match (&op.predicate, &op.subject, &op.object) {
                    (Some(p), Some(s), Some(o)) => Some((
                        p.trim().to_ascii_uppercase(),
                        normalize_entity_key(&s.key).to_string(),
                        normalize_entity_key(&o.key).to_string(),
                    )),
                    _ => None,
                };
                let target_entity_key = if target_edge.is_none() {
                    op.subject
                        .as_ref()
                        .map(|s| normalize_entity_key(&s.key).to_string())
                } else {
                    None
                };
                invalidations.push(InvalidationOp {
                    target_entity_key,
                    target_edge,
                    reason: op
                        .reason
                        .clone()
                        .unwrap_or_else(|| "claim retracted via semantic mutation".to_string()),
                    superseded_by_key: None,
                    valid_to: op.valid_until.unwrap_or(anchor),
                    replacement_claim_key: None,
                    target_claim_keys: Vec::new(),
                    target_claim_record_ids: Vec::new(),
                });
            }
            SemanticMutationOp::SupersedeClaim => {
                if let (Some(subj), Some(old_obj), Some(new_obj), Some(pred)) =
                    (&op.subject, &op.object, &op.superseded_by, &op.predicate)
                {
                    let cutover = op.valid_until.or(op.valid_from).unwrap_or(anchor);
                    let mut repl = op.clone();
                    repl.op = SemanticMutationOp::AssertClaim;
                    repl.object = Some(new_obj.clone());
                    repl.superseded_by = None;
                    repl.valid_from = Some(cutover);
                    repl.valid_until = None;

                    let ck = lower_claim(
                        &repl,
                        request,
                        anchor,
                        &mut entity_by_key,
                        &mut edge_upserts,
                    );
                    invalidations.push(InvalidationOp {
                        target_entity_key: None,
                        target_edge: Some((
                            pred.trim().to_ascii_uppercase(),
                            normalize_entity_key(&subj.key).to_string(),
                            normalize_entity_key(&old_obj.key).to_string(),
                        )),
                        reason: op.reason.clone().unwrap_or_else(|| {
                            "claim superseded via semantic mutation".to_string()
                        }),
                        superseded_by_key: Some(normalize_entity_key(&new_obj.key).to_string()),
                        valid_to: cutover,
                        replacement_claim_key: Some(ck),
                        target_claim_keys: Vec::new(),
                        target_claim_record_ids: Vec::new(),
                    });
                }
            }
            SemanticMutationOp::AppendEvent
            | SemanticMutationOp::MergeDuplicateEntities
            | SemanticMutationOp::TransitionState => {
                if let Some(subj) = &op.subject {
                    ensure_entity(subj, &mut entity_by_key);
                }
                if let Some(obj) = &op.object {
                    ensure_entity(obj, &mut entity_by_key);
                }
            }
        }
    }

    for invalidation in &mut invalidations {
        let edge = invalidation.target_edge.iter_mut();
        let ends = edge.flat_map(|(_, subject, object)| [subject, object]);
        let whole = [
            &mut invalidation.target_entity_key,
            &mut invalidation.superseded_by_key,
        ];
        for key in whole.into_iter().flatten().chain(ends) {
            *key = canonical_entity_key(key);
        }
    }

    Ok(MutationBatch {
        reset_pot: false,
        entity_upserts: distinct_entities(entity_by_key),
        edge_upserts: distinct_edges(edge_upserts),
        invalidations,
        claim_resolutions: Vec::new(),
    })
}

/// Entities by the key they were given, each with the order it came in.
type Entities = BTreeMap<String, (usize, EntityUpsert)>;

/// One entity per canonical key. The first one to set a property wins.
fn distinct_entities(entities: Entities) -> Vec<EntityUpsert> {
    let mut entities: Vec<_> = entities.into_values().collect();
    entities.sort_by_key(|(order, _)| *order);
    let mut kept: BTreeMap<String, EntityUpsert> = BTreeMap::new();
    for (_, mut entity) in entities {
        entity.entity_key = canonical_entity_key(&entity.entity_key);
        match kept.entry(entity.entity_key.clone()) {
            Entry::Vacant(place) => {
                place.insert(entity);
            }
            Entry::Occupied(earlier) => {
                let earlier = earlier.into_mut();
                for label in entity.labels {
                    if !earlier.labels.contains(&label) {
                        earlier.labels.push(label);
                    }
                }
                for (field, value) in entity.properties {
                    earlier.properties.entry(field).or_insert(value);
                }
            }
        }
    }
    kept.into_values().collect()
}

/// One claim per identity, between canonical keys: the last one said, in the
/// place of the first. An entity makes no claim about itself.
fn distinct_edges(edges: Vec<EdgeUpsert>) -> Vec<EdgeUpsert> {
    let mut kept: Vec<EdgeUpsert> = Vec::with_capacity(edges.len());
    let mut places = BTreeMap::new();
    for mut edge in edges {
        edge.from_entity_key = canonical_entity_key(&edge.from_entity_key);
        edge.to_entity_key = canonical_entity_key(&edge.to_entity_key);
        if edge.from_entity_key == edge.to_entity_key {
            continue;
        }
        let text = |field| edge.properties.get(field)?.as_str().map(str::to_owned);
        let identity = (
            edge.edge_type.clone(),
            edge.from_entity_key.clone(),
            edge.to_entity_key.clone(),
            text("claim_key"),
            text("source_ref"),
        );
        let place = *places.entry(identity).or_insert(kept.len());
        match kept.get_mut(place) {
            Some(earlier) => *earlier = edge,
            None => kept.push(edge),
        }
    }
    kept
}

fn ensure_entity(ref_in: &GraphEntityRef, entity_by_key: &mut Entities) -> String {
    let key = normalize_entity_key(&ref_in.key).to_string();
    let label = ref_in
        .entity_type
        .or_else(|| entity_key_prefix(&key).and_then(EntityLabel::from_prefix))
        .unwrap_or(EntityLabel::Observation);

    let order = entity_by_key.len();
    let (_, entry) = entity_by_key.entry(key.clone()).or_insert_with(|| {
        let entity = EntityUpsert {
            entity_key: key.clone(),
            labels: vec![label],
            properties: BTreeMap::new(),
        };
        (order, entity)
    });
    if !entry.labels.contains(&label) {
        entry.labels.push(label);
    }
    for (k, v) in &ref_in.properties {
        entry.properties.insert(k.clone(), v.clone());
    }
    if let Some(name) = &ref_in.name {
        entry
            .properties
            .entry("name".to_string())
            .or_insert_with(|| serde_json::Value::String(name.clone()));
    }
    if let Some(summary) = &ref_in.summary {
        entry.properties.insert(
            "summary".to_string(),
            serde_json::Value::String(summary.clone()),
        );
    }
    if let Some(description) = &ref_in.description {
        entry.properties.insert(
            "description".to_string(),
            serde_json::Value::String(description.clone()),
        );
    }
    // Only authored text makes a summary. One made from the key would replace
    // the summary that the stored entity already has.
    let authored = ["summary", "description", "title", "name"];
    let summary = authored
        .into_iter()
        .find_map(|field| compact_summary(entry.properties.get(field)?.as_str()?));
    match summary {
        Some(summary) => entry
            .properties
            .insert("summary".to_owned(), summary.into()),
        None => entry.properties.remove("summary"),
    };
    key
}

/// `text` on one line of at most [`MAX_SUMMARY_CHARS`] characters and an
/// ellipsis, unless it is blank.
fn compact_summary(text: &str) -> Option<String> {
    let line = one_line(text)?;
    if line.chars().count() > MAX_SUMMARY_CHARS {
        let cut: String = line.chars().take(MAX_SUMMARY_CHARS - 1).collect();
        return Some(format!("{}...", cut.trim_end()));
    }
    Some(line)
}

/// An entity's properties as a reader shows them: always with a name, a summary
/// and a description, which fall back to each other and then to the key.
pub fn display_properties(
    key: &str,
    properties: &BTreeMap<String, serde_json::Value>,
) -> BTreeMap<String, serde_json::Value> {
    let text = |field: &str| match properties.get(field) {
        None | Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::String(text)) => one_line(text),
        Some(other) => one_line(&other.to_string()),
    };
    let name = text("name").unwrap_or_else(|| key.to_owned());
    let summary = ["summary", "description", "title"]
        .into_iter()
        .find_map(text)
        .unwrap_or_else(|| name.clone());
    let summary = compact_summary(&summary).unwrap_or_default();
    let mut shown = properties.clone();
    if text("description").is_none() {
        shown.insert("description".to_owned(), summary.clone().into());
    }
    shown.insert("name".to_owned(), name.into());
    shown.insert("summary".to_owned(), summary.into());
    shown
}

fn one_line(text: &str) -> Option<String> {
    let line = text.split_whitespace().collect::<Vec<_>>().join(" ");
    (!line.is_empty()).then_some(line)
}

/// The fields that readers rank and show with the claim. They come from the
/// operation first, then from its subject and object.
fn structured_fields(op: &SemanticMutation) -> BTreeMap<String, serde_json::Value> {
    const FIELDS: [&str; 14] = [
        "policy_kind",
        "prescription",
        "strength",
        "audience",
        "symptom_signature",
        "fix_steps",
        "verification_status",
        "resolution_status",
        "change_kind",
        "evidence_review_required",
        "evidence_review_reason",
        "evidence_review_refs",
        "ticket_key",
        "pr_number",
    ];
    let ends = [&op.subject, &op.object];
    let ends = ends.into_iter().flatten().map(|end| &end.properties);
    let mut found = BTreeMap::new();
    for source in std::iter::once(&op.extra).chain(ends) {
        for field in FIELDS {
            match source.get(field) {
                None | Some(serde_json::Value::Null) => {}
                Some(serde_json::Value::String(text)) if text.trim().is_empty() => {}
                Some(value) => {
                    found
                        .entry(field.to_owned())
                        .or_insert_with(|| value.clone());
                }
            }
        }
    }
    found
}

/// The code that the claim applies to, for readers that match by scope.
fn code_scope(op: &SemanticMutation) -> serde_json::Map<String, serde_json::Value> {
    const FIELDS: [&str; 7] = [
        "language",
        "framework",
        "repo",
        "service",
        "file_path",
        "audience",
        "environment",
    ];
    let subject = op.subject.as_ref().map(|subject| &subject.properties);
    let mut found = serde_json::Map::new();
    for source in std::iter::once(&op.extra).chain(subject) {
        for field in FIELDS {
            let text = source.get(field).and_then(serde_json::Value::as_str);
            if let Some(text) = text.map(str::trim).filter(|text| !text.is_empty()) {
                found
                    .entry(field)
                    .or_insert_with(|| serde_json::Value::String(text.to_owned()));
            }
        }
    }
    if let Some(environment) = &op.environment {
        found
            .entry("environment")
            .or_insert_with(|| environment.trim().to_ascii_lowercase().into());
    }
    found
}

/// Who made the request, as its claims keep it.
fn created_by(request: &SemanticMutationRequest) -> serde_json::Value {
    let actor = &request.created_by;
    let named = [
        ("surface", &actor.surface),
        ("harness", &actor.harness),
        ("user", &actor.user),
        ("approved_by", &request.approved_by),
    ];
    named
        .into_iter()
        .filter_map(|(field, name)| Some((field, name.as_deref()?)))
        .collect()
}

fn lower_claim(
    op: &SemanticMutation,
    request: &SemanticMutationRequest,
    anchor: UtcMicros,
    entity_by_key: &mut Entities,
    edge_upserts: &mut Vec<EdgeUpsert>,
) -> String {
    let subject_key = op
        .subject
        .as_ref()
        .map(|s| ensure_entity(s, entity_by_key))
        .unwrap_or_else(|| "observation:_missing".to_string());
    let predicate = op
        .predicate
        .as_deref()
        .unwrap_or("RELATED_TO")
        .trim()
        .to_ascii_uppercase();
    let subgraph = op
        .subgraph
        .as_deref()
        .unwrap_or_else(|| subgraph_for_predicate(&predicate))
        .to_string();

    let (object_key, object_component) = if let Some(obj) = &op.object {
        let k = ensure_entity(obj, entity_by_key);
        (k.clone(), k)
    } else {
        let value_str = match &op.value {
            Some(serde_json::Value::String(s)) => s.clone(),
            Some(other) => other.to_string(),
            None => String::new(),
        };
        let obs_key = format!(
            "observation:{}",
            sha256_hex_prefix(value_str.as_bytes(), 12)
        );
        let mut props = BTreeMap::new();
        props.insert(
            "value".to_string(),
            serde_json::Value::String(value_str.clone()),
        );
        ensure_entity(
            &GraphEntityRef {
                key: obs_key.clone(),
                entity_type: Some(EntityLabel::Observation),
                name: None,
                summary: None,
                description: op.description.clone(),
                properties: props,
            },
            entity_by_key,
        );
        let comp = if value_str.is_empty() {
            obs_key.clone()
        } else {
            value_str
        };
        (obs_key, comp)
    };

    let disc = op
        .evidence
        .first()
        .map(|e| e.source_ref.as_str())
        .or(request.idempotency_key.as_deref());

    let claim_key = make_claim_key(
        &request.pot_id,
        &subgraph,
        &subject_key,
        &predicate,
        &object_component,
        disc,
        op.environment.as_deref(),
    );

    let truth = op.truth.unwrap_or(TruthClass::AgentClaim);
    let strength = truth.evidence_strength();
    let valid_at = op.valid_from.unwrap_or(anchor);
    let observed_at = op.observed_at.unwrap_or(anchor);

    let source_refs: Vec<serde_json::Value> = op
        .evidence
        .iter()
        .map(|e| serde_json::Value::String(e.source_ref.clone()))
        .collect();
    let source_identity_stable = !source_refs.is_empty();
    let source_ref = op
        .evidence
        .first()
        .map(|e| e.source_ref.clone())
        .or_else(|| request.idempotency_key.clone())
        .unwrap_or_else(|| claim_key.clone());

    let fact = op.description.clone().unwrap_or_else(|| {
        format!(
            "{} {} {}",
            subject_key,
            predicate.to_ascii_lowercase().replace('_', " "),
            object_key
        )
    });

    let edge_id = edge_identity_key(
        &subject_key,
        &predicate,
        &object_key,
        op.environment.as_deref(),
    );
    let mut id_vec = vec![
        serde_json::Value::String(edge_id.subject_key),
        serde_json::Value::String(edge_id.predicate),
        serde_json::Value::String(edge_id.object_key),
    ];
    if let Some(env) = edge_id.environment {
        id_vec.push(serde_json::Value::String(env));
    }

    let mut props = BTreeMap::new();
    props.insert(
        "claim_key".into(),
        serde_json::Value::String(claim_key.clone()),
    );
    props.insert("subgraph".into(), serde_json::Value::String(subgraph));
    props.insert(
        "truth".into(),
        serde_json::Value::String(truth.as_str().to_string()),
    );
    props.insert(
        "evidence_strength".into(),
        serde_json::Value::String(strength.as_str().to_string()),
    );
    props.insert(
        "confidence".into(),
        serde_json::json!(op.confidence.unwrap_or(1.0)),
    );
    props.insert("fact".into(), serde_json::Value::String(fact));
    props.insert("description".into(), serde_json::json!(op.description));
    props.insert(
        "source_identity_stable".into(),
        serde_json::Value::Bool(source_identity_stable),
    );
    props.insert("source_refs".into(), serde_json::Value::Array(source_refs));
    let evidence = op.evidence.iter().map(|one| {
        let mut kept = one.metadata.clone();
        kept.insert("source_ref".into(), serde_json::json!(one.source_ref));
        kept.insert("authority".into(), serde_json::json!(one.authority));
        serde_json::json!(kept)
    });
    props.insert("evidence".into(), evidence.collect());
    props.insert("created_by".into(), created_by(request));
    props.insert(
        "idempotency_key".into(),
        serde_json::json!(request.idempotency_key),
    );
    props.insert(
        "source_system".into(),
        serde_json::Value::String(
            request
                .created_by
                .surface
                .clone()
                .unwrap_or_else(|| "agent".to_string()),
        ),
    );
    props.insert("source_ref".into(), serde_json::Value::String(source_ref));
    props.insert(
        "valid_at".into(),
        serde_json::Value::String(valid_at.to_iso8601()),
    );
    props.insert(
        "valid_from".into(),
        serde_json::Value::String(valid_at.to_iso8601()),
    );
    props.insert(
        "observed_at".into(),
        serde_json::Value::String(observed_at.to_iso8601()),
    );
    if let Some(until) = op.valid_until {
        props.insert(
            "valid_until".into(),
            serde_json::Value::String(until.to_iso8601()),
        );
    }
    if let Some(env) = op
        .environment
        .as_deref()
        .map(str::trim)
        .filter(|e| !e.is_empty())
    {
        props.insert(
            "environment".into(),
            serde_json::Value::String(env.to_ascii_lowercase()),
        );
    }
    props.insert(
        "graph_contract_version".into(),
        serde_json::Value::String(GRAPH_CONTRACT_VERSION.to_string()),
    );
    props.insert(
        "ontology_version".into(),
        serde_json::Value::String(ONTOLOGY_VERSION.to_string()),
    );
    props.insert("identity_key".into(), serde_json::Value::Array(id_vec));
    if let Some(verb) = &op.verb {
        props.insert("verb_class".into(), serde_json::json!(verb));
    }
    if let Some(occurred_at) = op.occurred_at {
        props.insert("occurred_at".into(), occurred_at.to_iso8601().into());
    }
    props.extend(structured_fields(op));
    let scope = code_scope(op);
    if !scope.is_empty() {
        props.insert("code_scope".into(), scope.into());
    }

    edge_upserts.push(EdgeUpsert {
        edge_type: predicate,
        from_entity_key: subject_key,
        to_entity_key: object_key,
        properties: props,
    });
    claim_key
}

/// Canonicalize a JSON value by recursively sorting all object keys so serialization
/// is deterministic regardless of insertion order.
pub fn canonical_json_bytes(value: &serde_json::Value) -> Vec<u8> {
    let sorted = sort_json_value(value);
    serde_json::to_vec(&sorted).expect("canonical JSON serialization of Value cannot fail")
}

fn sort_json_value(value: &serde_json::Value) -> serde_json::Value {
    match value {
        serde_json::Value::Object(map) => {
            let mut entries: Vec<(&String, &serde_json::Value)> = map.iter().collect();
            entries.sort_by(|a, b| a.0.cmp(b.0));
            let mut out = serde_json::Map::with_capacity(entries.len());
            for (k, v) in entries {
                out.insert(k.clone(), sort_json_value(v));
            }
            serde_json::Value::Object(out)
        }
        serde_json::Value::Array(items) => {
            serde_json::Value::Array(items.iter().map(sort_json_value).collect())
        }
        other => other.clone(),
    }
}

/// MUT-4: Deterministic 64-hex SHA-256 fingerprint of a semantic mutation request,
/// excluding `expected_subgraph_versions` so retries after version bumps share identity.
pub fn request_fingerprint(request: &SemanticMutationRequest) -> String {
    let mut cloned = request.clone();
    cloned.expected_subgraph_versions.clear();
    let val = serde_json::to_value(&cloned).expect("SemanticMutationRequest serializes");
    sha256_hex(&canonical_json_bytes(&val))
}

/// MUT-4: Deterministic 64-hex SHA-256 fingerprint of a lowered `MutationBatch`.
pub fn batch_fingerprint(batch: &MutationBatch) -> String {
    let val = serde_json::to_value(batch).expect("MutationBatch serializes");
    sha256_hex(&canonical_json_bytes(&val))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_request(truth: TruthClass, with_evidence: bool) -> SemanticMutationRequest {
        SemanticMutationRequest {
            pot_id: "pot-1".into(),
            graph_contract_version: None,
            operations: vec![SemanticMutation {
                op: SemanticMutationOp::LinkEntities,
                subject: Some(GraphEntityRef {
                    key: "service:api".into(),
                    entity_type: Some(EntityLabel::Service),
                    name: Some("API".into()),
                    summary: None,
                    description: None,
                    properties: BTreeMap::new(),
                }),
                object: Some(GraphEntityRef {
                    key: "team:core".into(),
                    entity_type: Some(EntityLabel::Team),
                    name: Some("Core".into()),
                    summary: None,
                    description: None,
                    properties: BTreeMap::new(),
                }),
                predicate: Some("OWNED_BY".into()),
                value: None,
                truth: Some(truth),
                confidence: Some(1.0),
                description: Some("Core owns API".into()),
                environment: None,
                subgraph: None,
                evidence: if with_evidence {
                    vec![EvidenceRef {
                        source_ref: "CODEOWNERS".into(),
                        authority: Some(SourceAuthority::RepositoryMetadata),
                        metadata: BTreeMap::new(),
                    }]
                } else {
                    vec![]
                },
                valid_from: None,
                valid_until: None,
                observed_at: None,
                occurred_at: None,
                verb: None,
                reason: None,
                superseded_by: None,
                patch: BTreeMap::new(),
                extra: BTreeMap::new(),
            }],
            idempotency_key: Some("idem-1".into()),
            created_by: MutationActor::default(),
            approved_by: None,
            allow_review_required: false,
            expected_subgraph_versions: BTreeMap::new(),
        }
    }

    #[test]
    fn contract_version_and_evidence_gate_enforced() {
        let mut req = sample_request(TruthClass::AuthoritativeFact, false);
        assert!(matches!(
            validate_semantic_request(&req),
            Err(MutationValidationError::OperationInvalid {
                code: "missing_evidence",
                ..
            })
        ));

        req = sample_request(TruthClass::AuthoritativeFact, true);
        assert!(validate_semantic_request(&req).is_ok());

        req.graph_contract_version = Some("v2.0".into());
        assert!(matches!(
            validate_semantic_request(&req),
            Err(MutationValidationError::UnsupportedContractVersion(_))
        ));
    }

    #[test]
    fn request_fingerprint_ignores_expected_subgraph_versions() {
        let mut r1 = sample_request(TruthClass::AgentClaim, false);
        let mut r2 = r1.clone();
        r1.expected_subgraph_versions
            .insert("code_topology".into(), 1);
        r2.expected_subgraph_versions
            .insert("code_topology".into(), 99);
        let fp1 = request_fingerprint(&r1);
        let fp2 = request_fingerprint(&r2);
        assert_eq!(fp1, fp2);
        assert_eq!(fp1.len(), 64);

        let b1 = lower_semantic_request(&r1, UtcMicros::from_secs(1_700_000_000)).unwrap();
        let b2 = lower_semantic_request(&r2, UtcMicros::from_secs(1_700_000_000)).unwrap();
        assert_eq!(batch_fingerprint(&b1), batch_fingerprint(&b2));
        assert_eq!(b1.entity_upserts.len(), 2);
        assert_eq!(b1.edge_upserts.len(), 1);
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    #[kani::unwind(16)]
    fn prove_mut1_contract_version_closed() {
        assert!(validate_contract_version(None).is_ok());
        assert!(validate_contract_version(Some("")).is_ok());
        assert!(validate_contract_version(Some("  ")).is_ok());
        assert!(validate_contract_version(Some("v1.5")).is_ok());
        assert!(validate_contract_version(Some("v1.4")).is_err());
        assert!(validate_contract_version(Some("v2.0")).is_err());
    }

    #[kani::proof]
    #[kani::unwind(16)]
    fn prove_mut2_evidence_gate_rejects_ungrounded_objective_claims() {
        let idx: usize = kani::any();
        kani::assume(idx < TruthClass::ALL.len());
        let truth = TruthClass::ALL[idx];

        let no_evidence: &[EvidenceRef] = &[];
        let allowed_empty = check_evidence_gate(truth, no_evidence);
        if truth.requires_strong_evidence() {
            assert!(!allowed_empty);
        } else {
            assert!(allowed_empty);
        }

        // Weak agent observation never satisfies strong evidence gate for objective truth.
        let weak = [EvidenceRef {
            source_ref: String::from("session:1"),
            authority: Some(SourceAuthority::AgentObservation),
            metadata: BTreeMap::new(),
        }];
        if truth.requires_strong_evidence() {
            assert!(!check_evidence_gate(truth, &weak));
        }
    }

    #[kani::proof]
    #[kani::unwind(32)]
    fn prove_mut3_entity_prefix_mismatch_rejected() {
        let a: usize = kani::any();
        let b: usize = kani::any();
        kani::assume(a < EntityLabel::ALL.len() && b < EntityLabel::ALL.len() && a != b);
        let label_a = EntityLabel::ALL[a];
        let label_b = EntityLabel::ALL[b];
        let p = label_b.spec().key_prefix.as_bytes();
        let mut buf = [0u8; 32];
        let n = p.len();
        buf[..n].copy_from_slice(p);
        buf[n] = b':';
        buf[n + 1] = b'x';
        let key_bytes = &buf[..n + 2];
        assert!(!crate::identity::entity_key_bytes_match_label(
            key_bytes, label_a
        ));
        assert!(crate::identity::entity_key_bytes_match_label(
            key_bytes, label_b
        ));
    }
}
