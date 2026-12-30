//! Semantic mutation validation, risk classification, lowering, and deterministic
//! request/batch fingerprinting.
//!
//! Enforces invariants `MUT-1` through `MUT-4` from
//! `spec/rust-port/core-invariants.md`, matching
//! `semantic_mutation_validator.py`, `semantic_mutation_lowering.py`, and
//! `mutation_execution.py`.

use std::collections::btree_map::{BTreeMap, Entry};

use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use thiserror::Error;

use crate::checks::{check_operation, label_of, Issue};
use crate::claims::{ClaimInterval, ClaimWriteResolution, UtcMicros};
use crate::identity::{
    canonical_entity_key, edge_identity_key, entity_key_prefix, make_claim_key,
    normalize_entity_key, sha256_hex, sha256_hex_prefix,
};
use crate::ontology::{
    EdgeType, EntityLabel, SemanticMutationOp, SourceAuthority, TruthClass, GRAPH_CONTRACT_VERSION,
    ONTOLOGY_VERSION,
};

/// The longest summary an entity keeps, before the ellipsis.
const MAX_SUMMARY_CHARS: usize = 320;

/// Why a semantic request cannot be planned.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum MutationValidationError {
    /// The caller targets a different graph contract.
    #[error("unsupported graph_contract_version: {0:?} (supported: {GRAPH_CONTRACT_VERSION})")]
    UnsupportedContractVersion(String),
    /// One operation violates a validation rule.
    #[error("op[{index}]: {code}: {message}")]
    OperationInvalid {
        /// Position within the operation list.
        index: usize,
        /// Stable validation rule identifier.
        code: &'static str,
        /// Explanation of the invalid input.
        message: String,
    },
    /// A request needs at least one operation.
    #[error("mutation request has no operations")]
    EmptyOperations,
}

/// Review risk assigned to a proposal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MutationRisk {
    /// Routine change.
    Low,
    /// Change with intermediate risk.
    Medium,
    /// Change with elevated risk.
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

/// A time with an explicit offset.
fn moment<'de, D: Deserializer<'de>>(input: D) -> Result<Option<UtcMicros>, D::Error> {
    let Some(text) = trimmed_or_none(input)? else {
        return Ok(None);
    };
    let (_, clock) = text.split_at_checked(11).unwrap_or_default();
    let wrong = || {
        D::Error::custom(format!(
            "{text:?} is not a valid ISO 8601 timestamp with an explicit UTC offset"
        ))
    };
    if !clock.contains(['Z', 'z', '+', '-']) {
        return Err(wrong());
    }
    UtcMicros::parse_iso8601(&text)
        .map(Some)
        .map_err(|_| wrong())
}

fn as_moment<S: Serializer>(time: &Option<UtcMicros>, output: S) -> Result<S::Ok, S::Error> {
    time.map(UtcMicros::to_iso8601).serialize(output)
}

/// Reads an object, or a text that stands for `{ field: text }`.
fn named<'de, D: Deserializer<'de>>(
    input: D,
    field: &'static str,
) -> Result<serde_json::Value, D::Error> {
    let raw = serde_json::Value::deserialize(input)?;
    Ok(match raw {
        serde_json::Value::String(text) => serde_json::json!({ field: text }),
        mut other => {
            // A field without a value counts as missing.
            if let Some(fields) = other.as_object_mut() {
                fields.retain(|_, value| !value.is_null());
            }
            other
        }
    })
}

/// Origin and authority of a supporting observation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(remote = "Self")]
pub struct EvidenceRef {
    /// Location of the supporting material.
    #[serde(alias = "ref", deserialize_with = "trimmed")]
    pub source_ref: String,
    /// How much authority the source carries.
    #[serde(default)]
    pub authority: Option<SourceAuthority>,
    /// Additional source attributes.
    #[serde(default)]
    pub metadata: BTreeMap<String, serde_json::Value>,
}

impl<'de> Deserialize<'de> for EvidenceRef {
    fn deserialize<D: Deserializer<'de>>(input: D) -> Result<Self, D::Error> {
        let raw = named(input, "source_ref")?;
        let evidence = Self::deserialize(raw).map_err(D::Error::custom)?;
        if evidence.source_ref.is_empty() {
            return Err(D::Error::custom("evidence is missing 'source_ref'"));
        }
        Ok(evidence)
    }
}

impl Serialize for EvidenceRef {
    fn serialize<S: Serializer>(&self, output: S) -> Result<S::Ok, S::Error> {
        Self::serialize(self, output)
    }
}

/// An existing or proposed entity in an operation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(remote = "Self")]
pub struct GraphEntityRef {
    /// Canonical entity identity.
    #[serde(deserialize_with = "trimmed")]
    pub key: String,
    /// Ontology label for the entity.
    #[serde(rename = "type", default)]
    pub entity_type: Option<EntityLabel>,
    /// Display name.
    #[serde(default, deserialize_with = "trimmed_or_none")]
    pub name: Option<String>,
    /// Short description for lists.
    #[serde(default, deserialize_with = "trimmed_or_none")]
    pub summary: Option<String>,
    /// Full description for readers.
    #[serde(default, deserialize_with = "trimmed_or_none")]
    pub description: Option<String>,
    /// Additional entity attributes.
    #[serde(default)]
    pub properties: BTreeMap<String, serde_json::Value>,
}

impl<'de> Deserialize<'de> for GraphEntityRef {
    fn deserialize<D: Deserializer<'de>>(input: D) -> Result<Self, D::Error> {
        Self::deserialize(named(input, "key")?).map_err(D::Error::custom)
    }
}

impl Serialize for GraphEntityRef {
    fn serialize<S: Serializer>(&self, output: S) -> Result<S::Ok, S::Error> {
        Self::serialize(self, output)
    }
}

impl GraphEntityRef {
    /// An entity that the engine names.
    pub fn minted(key: String, label: EntityLabel) -> Self {
        Self {
            key,
            entity_type: Some(label),
            name: None,
            summary: None,
            description: None,
            properties: BTreeMap::new(),
        }
    }
}

/// One requested graph change before planning.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SemanticMutation {
    /// Change to perform.
    pub op: SemanticMutationOp,
    /// Entity the operation acts on.
    #[serde(default)]
    pub subject: Option<GraphEntityRef>,
    /// Target of the relationship.
    #[serde(default)]
    pub object: Option<GraphEntityRef>,
    /// Relation between the endpoints.
    #[serde(default, deserialize_with = "trimmed_or_none")]
    pub predicate: Option<String>,
    /// Content to assert.
    #[serde(default)]
    pub value: Option<serde_json::Value>,
    /// How the information became known.
    #[serde(default)]
    pub truth: Option<TruthClass>,
    /// Estimated certainty of the assertion.
    #[serde(default)]
    pub confidence: Option<f64>,
    /// Explanation for readers.
    #[serde(default, deserialize_with = "trimmed_or_none")]
    pub description: Option<String>,
    /// Deployment context.
    #[serde(default, deserialize_with = "trimmed_or_none")]
    pub environment: Option<String>,
    /// Graph partition for the operation.
    #[serde(default, deserialize_with = "trimmed_or_none")]
    pub subgraph: Option<String>,
    /// Sources supporting this change.
    #[serde(default)]
    pub evidence: Vec<EvidenceRef>,
    /// Start of the proposed validity period.
    #[serde(default, deserialize_with = "moment", serialize_with = "as_moment")]
    pub valid_from: Option<UtcMicros>,
    /// Scheduled end of validity.
    #[serde(default, deserialize_with = "moment", serialize_with = "as_moment")]
    pub valid_until: Option<UtcMicros>,
    /// When the source observed the fact.
    #[serde(default, deserialize_with = "moment", serialize_with = "as_moment")]
    pub observed_at: Option<UtcMicros>,
    /// When the event took place.
    #[serde(default, deserialize_with = "moment", serialize_with = "as_moment")]
    pub occurred_at: Option<UtcMicros>,
    /// Action recorded for an event.
    #[serde(default, deserialize_with = "trimmed_or_none")]
    pub verb: Option<String>,
    /// Why the operation is necessary.
    #[serde(default, deserialize_with = "trimmed_or_none")]
    pub reason: Option<String>,
    /// Replacement for the superseded value.
    #[serde(default)]
    pub superseded_by: Option<GraphEntityRef>,
    /// Fields to change on the entity.
    #[serde(default)]
    pub patch: BTreeMap<String, serde_json::Value>,
    /// Which claims a correction means, if its ends do not say it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub target_claim_keys: Vec<String>,
    /// Exact claim incarnations to modify.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub target_claim_record_ids: Vec<String>,
    /// Restrict the target to this source system.
    #[serde(
        default,
        deserialize_with = "trimmed_or_none",
        skip_serializing_if = "Option::is_none"
    )]
    pub target_source_system: Option<String>,
    /// Restrict the target to this source reference.
    #[serde(
        default,
        deserialize_with = "trimmed_or_none",
        skip_serializing_if = "Option::is_none"
    )]
    pub target_source_ref: Option<String>,
    /// Reject a stale entity edit against another version.
    #[serde(
        default,
        deserialize_with = "trimmed_or_none",
        skip_serializing_if = "Option::is_none"
    )]
    pub expected_entity_version: Option<String>,
    /// State expected before the transition.
    #[serde(
        default,
        deserialize_with = "trimmed_or_none",
        skip_serializing_if = "Option::is_none"
    )]
    pub from_state: Option<String>,
    /// State after the transition.
    #[serde(
        default,
        deserialize_with = "trimmed_or_none",
        skip_serializing_if = "Option::is_none"
    )]
    pub to_state: Option<String>,
    /// Identifiers assigned by external systems.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub external_ids: BTreeMap<String, serde_json::Value>,
    /// Who did what an event reports, to what, and what it mentions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actor: Option<GraphEntityRef>,
    /// Entities affected by the operation.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub targets: Vec<GraphEntityRef>,
    /// Entities referenced in the event.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mentions: Vec<GraphEntityRef>,
    /// Facts about the claim itself, such as its code scope.
    #[serde(default)]
    pub extra: BTreeMap<String, serde_json::Value>,
    /// Tells the claim apart from others between the same ends, in place of its
    /// first evidence. Only the engine sets it, for evidence that changes.
    #[serde(skip)]
    pub discriminator: Option<String>,
}

impl SemanticMutation {
    /// The identities in other systems that justify a merge.
    pub fn merge_ids(&self) -> Option<serde_json::Value> {
        if !self.external_ids.is_empty() {
            return Some(serde_json::json!(self.external_ids));
        }
        let ids = self.extra.get("external_ids")?;
        ids.as_object().filter(|ids| !ids.is_empty())?;
        Some(ids.clone())
    }
}

/// Attribution for a submitted proposal.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct MutationActor {
    /// Interface that submitted the operation.
    #[serde(default, deserialize_with = "trimmed_or_none")]
    pub surface: Option<String>,
    /// Agent environment that submitted it.
    #[serde(default, deserialize_with = "trimmed_or_none")]
    pub harness: Option<String>,
    /// User responsible for the request.
    #[serde(default, deserialize_with = "trimmed_or_none")]
    pub user: Option<String>,
}

/// Ordered changes for one pot and their preconditions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SemanticMutationRequest {
    /// Destination pot.
    pub pot_id: String,
    /// Version of the rules the caller expects.
    #[serde(default)]
    pub graph_contract_version: Option<String>,
    /// Changes to validate together.
    pub operations: Vec<SemanticMutation>,
    /// Caller token for retries of the same request.
    #[serde(default)]
    pub idempotency_key: Option<String>,
    /// Identity of the submitting actor.
    #[serde(default)]
    pub created_by: MutationActor,
    /// Who approved the write in advance. Only the host sets it.
    #[serde(skip_deserializing)]
    pub approved_by: Option<String>,
    /// Graph partition versions assumed by the caller.
    #[serde(default)]
    pub expected_subgraph_versions: BTreeMap<String, u64>,
}

/// Structural entity write in a lowered `MutationBatch`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EntityUpsert {
    /// Canonical key to create or update.
    pub entity_key: String,
    /// Ontology labels for the resulting entity.
    pub labels: Vec<EntityLabel>,
    /// Values to persist on the entity.
    pub properties: BTreeMap<String, serde_json::Value>,
}

/// Structural claim / edge write in a lowered `MutationBatch`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EdgeUpsert {
    /// Relationship to create or update.
    pub edge_type: String,
    /// Subject of the relationship.
    pub from_entity_key: String,
    /// Object of the relationship.
    pub to_entity_key: String,
    /// Attributes of the relationship.
    pub properties: BTreeMap<String, serde_json::Value>,
}

/// A claim that a correction ends, before and after it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClosedClaim {
    /// Incarnation affected by this change.
    pub record_id: String,
    /// Logical claim identity.
    pub claim_key: String,
    /// State expected before applying the change.
    pub before: ClaimInterval,
    /// State to persist.
    pub after: ClaimInterval,
}

/// Structural invalidation targeting an edge or entity.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct InvalidationOp {
    /// Entity to invalidate.
    pub target_entity_key: Option<String>,
    /// Relationship to invalidate.
    pub target_edge: Option<(String, String, String)>,
    /// Why the existing value no longer holds.
    pub reason: String,
    /// Key of the replacement entity.
    pub superseded_by_key: Option<String>,
    /// End of the old validity interval.
    pub valid_to: UtcMicros,
    /// Logical claim that replaces the old one.
    pub replacement_claim_key: Option<String>,
    /// Logical claims affected by the invalidation.
    #[serde(default)]
    pub target_claim_keys: Vec<String>,
    /// Exact incarnations selected at planning time.
    #[serde(default)]
    pub target_claim_record_ids: Vec<String>,
    /// What the write does to these claims.
    #[serde(default)]
    pub closed: Vec<ClosedClaim>,
    /// Narrows the target to the claims of one environment and source.
    #[serde(default)]
    pub environment: Option<String>,
    /// Partition affected by the invalidation.
    #[serde(default)]
    pub subgraph: Option<String>,
    /// Originating system used to narrow the selection.
    #[serde(default)]
    pub source_system: Option<String>,
    /// Source identity used to narrow the selection.
    #[serde(default)]
    pub source_ref: Option<String>,
}

impl InvalidationOp {
    /// The correction that `op` asks for, from `valid_to` on.
    fn correcting(op: &SemanticMutation, valid_to: UtcMicros, reason: &str) -> Self {
        let key = |entity: &GraphEntityRef| normalize_entity_key(&entity.key).to_owned();
        let subject = op.subject.as_ref().map(key);
        let target_edge = match (&op.predicate, &subject, &op.object) {
            (Some(predicate), Some(subject), Some(object)) => Some((
                predicate.trim().to_ascii_uppercase(),
                subject.clone(),
                key(object),
            )),
            _ => None,
        };
        Self {
            target_entity_key: subject.filter(|_| target_edge.is_none()),
            target_edge,
            reason: op.reason.clone().unwrap_or_else(|| reason.to_owned()),
            superseded_by_key: None,
            valid_to,
            replacement_claim_key: None,
            target_claim_keys: op.target_claim_keys.clone(),
            target_claim_record_ids: op.target_claim_record_ids.clone(),
            closed: Vec::new(),
            environment: op
                .environment
                .as_deref()
                .map(|name| name.trim().to_ascii_lowercase()),
            subgraph: op.subgraph.clone(),
            source_system: op.target_source_system.clone(),
            source_ref: op.target_source_ref.clone(),
        }
    }
}

/// Marks an open claim whose evidence changed (`DOC-5`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReviewMark {
    /// Incarnation requiring review.
    pub record_id: String,
    /// Logical claim requiring review.
    pub claim_key: String,
    /// Why automatic resolution was insufficient.
    pub reason: String,
    /// The chunks that changed.
    pub refs: Vec<String>,
}

/// Backend-bound canonical mutation batch produced by lowering semantic mutations.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MutationBatch {
    /// Entities to insert or update.
    #[serde(default)]
    pub entity_upserts: Vec<EntityUpsert>,
    /// Relationships to insert or update.
    #[serde(default)]
    pub edge_upserts: Vec<EdgeUpsert>,
    /// Values to retire or close.
    #[serde(default)]
    pub invalidations: Vec<InvalidationOp>,
    /// Incarnation choices fixed by planning.
    #[serde(default)]
    pub claim_resolutions: Vec<ClaimWriteResolution>,
    /// Issues requiring human review.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reviews: Vec<ReviewMark>,
}

impl MutationBatch {
    /// Returns whether the batch contains work to apply.
    pub fn has_work(&self) -> bool {
        !self.entity_upserts.is_empty()
            || !self.edge_upserts.is_empty()
            || !self.invalidations.is_empty()
            || !self.reviews.is_empty()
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

/// The first error of one operation, or its risk.
pub fn validate_operation(
    index: usize,
    op: &SemanticMutation,
) -> Result<MutationRisk, MutationValidationError> {
    let (issues, risk) = check_operation(index, op);
    match issues.into_iter().find(Issue::is_error) {
        Some(issue) => Err(MutationValidationError::OperationInvalid {
            index,
            code: issue.code,
            message: issue.message,
        }),
        None => Ok(risk),
    }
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
                    let kept = [
                        ("last_patch_reason", &op.reason),
                        ("expected_entity_version", &op.expected_entity_version),
                    ];
                    for (field, text) in kept {
                        if let Some(text) = text {
                            patched
                                .properties
                                .insert(field.to_owned(), text.clone().into());
                        }
                    }
                    ensure_entity(&patched, &mut entity_by_key);
                }
            }
            SemanticMutationOp::LinkEntities | SemanticMutationOp::AssertClaim => {
                lower_claim(op, request, anchor, &mut entity_by_key, &mut edge_upserts);
            }
            SemanticMutationOp::EndRelationValidity | SemanticMutationOp::RetractClaim => {
                invalidations.push(InvalidationOp::correcting(
                    op,
                    op.valid_until.unwrap_or(anchor),
                    "claim retracted via semantic mutation",
                ));
            }
            SemanticMutationOp::SupersedeClaim => {
                let cutover = op.valid_until.or(op.valid_from).unwrap_or(anchor);
                let mut replacement = op.clone();
                replacement.op = SemanticMutationOp::AssertClaim;
                replacement.object = replacement.superseded_by.take();
                replacement.valid_from = Some(cutover);
                replacement.valid_until = None;
                let reason = "claim superseded via semantic mutation";
                let mut correction = InvalidationOp::correcting(op, cutover, reason);
                let claim_key = lower_claim(
                    &replacement,
                    request,
                    anchor,
                    &mut entity_by_key,
                    &mut edge_upserts,
                );
                if let (Some(edge), Some((predicate, subject, object))) =
                    (edge_upserts.last_mut(), &correction.target_edge)
                {
                    edge.set([
                        ("last_semantic_op", "supersede_claim".into()),
                        ("correction_reason", correction.reason.as_str().into()),
                        ("supersedes_predicate", predicate.as_str().into()),
                        ("supersedes_subject_key", subject.as_str().into()),
                        ("supersedes_object_key", object.as_str().into()),
                    ]);
                    correction.superseded_by_key = Some(edge.to_entity_key.clone());
                }
                correction.replacement_claim_key = Some(claim_key);
                invalidations.push(correction);
            }
            SemanticMutationOp::AppendEvent => {
                for claim in event_claims(op) {
                    lower_claim(
                        &claim,
                        request,
                        anchor,
                        &mut entity_by_key,
                        &mut edge_upserts,
                    );
                }
            }
            SemanticMutationOp::MergeDuplicateEntities | SemanticMutationOp::TransitionState => {
                let at = op.occurred_at.or(op.observed_at).unwrap_or(anchor);
                let lowered = match op.op {
                    SemanticMutationOp::TransitionState => transition_claim(op, request, at),
                    _ => merge_claim(op, at),
                };
                if let Some((claim, properties)) = lowered {
                    lower_claim(
                        &claim,
                        request,
                        anchor,
                        &mut entity_by_key,
                        &mut edge_upserts,
                    );
                    if let Some(edge) = edge_upserts.last_mut() {
                        edge.set(properties);
                    }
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
        entity_upserts: distinct_entities(entity_by_key),
        edge_upserts: distinct_edges(edge_upserts),
        invalidations,
        claim_resolutions: Vec::new(),
        reviews: Vec::new(),
    })
}

type Fields = Vec<(&'static str, serde_json::Value)>;

impl EdgeUpsert {
    fn set(&mut self, properties: impl IntoIterator<Item = (&'static str, serde_json::Value)>) {
        let named = properties.into_iter();
        self.properties
            .extend(named.map(|(field, value)| (field.to_owned(), value)));
    }
}

/// One claim for the actor of an event, and for each thing that it touched or
/// mentions.
fn event_claims(op: &SemanticMutation) -> Vec<SemanticMutation> {
    let time = op.occurred_at.map(UtcMicros::to_iso8601);
    let mut activity = op.subject.clone().unwrap_or_else(|| {
        let text = |text: &Option<String>| text.clone().unwrap_or_default();
        let seed = format!(
            "{}:{}:{}",
            text(&op.verb),
            text(&time),
            text(&op.description)
        );
        let key = format!("activity:{}", sha256_hex_prefix(seed.as_bytes(), 12));
        let mut minted = GraphEntityRef::minted(key, EntityLabel::Activity);
        minted.description.clone_from(&op.description);
        minted
    });
    if let Some(verb) = &op.verb {
        let verb_class = activity.properties.entry("verb_class".to_owned());
        verb_class.or_insert_with(|| verb.clone().into());
    }
    if let Some(time) = time {
        activity
            .properties
            .insert("occurred_at".to_owned(), time.into());
    }
    let claim = |subject: &GraphEntityRef, predicate: EdgeType, object: &GraphEntityRef| {
        let truth = op.truth.unwrap_or(TruthClass::TimelineEvent);
        SemanticMutation {
            op: SemanticMutationOp::AssertClaim,
            subject: Some(subject.clone()),
            predicate: Some(predicate.spec().name.to_owned()),
            object: Some(object.clone()),
            truth: Some(truth),
            valid_from: op.valid_from.or(op.occurred_at),
            ..op.clone()
        }
    };
    let actor = op.actor.iter();
    let performed = actor.map(|one| claim(one, EdgeType::Performed, &activity));
    let touched = op.targets.iter();
    let touched = touched.map(|one| claim(&activity, EdgeType::Touched, one));
    let mentioned = op.mentions.iter();
    let mentioned = mentioned.map(|one| claim(&activity, EdgeType::Mentions, one));
    performed.chain(touched).chain(mentioned).collect()
}

/// The claim that records a merge, on the entity that gives way.
fn merge_claim(op: &SemanticMutation, at: UtcMicros) -> Option<(SemanticMutation, Fields)> {
    let (mut loser, winner) = (op.subject.clone()?, op.object.clone()?);
    let (losing, winning) = (
        normalize_entity_key(&loser.key).to_owned(),
        normalize_entity_key(&winner.key).to_owned(),
    );
    let reason = op.reason.clone().unwrap_or_default();
    let ids = op.merge_ids().unwrap_or_default();
    let time = serde_json::Value::from(at.to_iso8601());
    let kept: Fields = vec![
        ("merged_into", winning.as_str().into()),
        ("merge_status", "merged_duplicate".into()),
        ("merge_reason", reason.as_str().into()),
        ("merge_recorded_at", time.clone()),
        ("merge_external_ids", ids.clone()),
        ("last_semantic_op", "merge_duplicate_entities".into()),
    ];
    let kept = kept.into_iter();
    loser.properties = kept
        .map(|(field, value)| (field.to_owned(), value))
        .collect();
    let subgraph = label_of(&loser).map_or("memory", subgraph_for_entity);
    let description = op
        .description
        .clone()
        .unwrap_or_else(|| format!("{losing} was merged into {winning}: {reason}"));
    let properties = vec![
        ("last_semantic_op", "merge_duplicate_entities".into()),
        ("merge_record", true.into()),
        ("merge_loser_key", losing.into()),
        ("merge_winner_key", winning.into()),
        ("merge_external_ids", ids),
        ("correction_reason", reason.into()),
        ("occurred_at", time),
    ];
    let claim = SemanticMutation {
        op: SemanticMutationOp::AssertClaim,
        subject: Some(loser),
        predicate: Some(EdgeType::RelatedTo.spec().name.to_owned()),
        object: Some(winner),
        description: Some(description),
        subgraph: op.subgraph.clone().or(Some(subgraph.to_owned())),
        ..op.clone()
    };
    Some((claim, properties))
}

/// The claim that records a change of state, from the activity that made it.
fn transition_claim(
    op: &SemanticMutation,
    request: &SemanticMutationRequest,
    at: UtcMicros,
) -> Option<(SemanticMutation, Fields)> {
    let mut entity = op.subject.clone()?;
    let (from, to) = (op.from_state.as_deref()?, op.to_state.as_deref()?);
    let key = normalize_entity_key(&entity.key).to_owned();
    let reason = op.reason.as_deref().unwrap_or_default();
    let time = serde_json::Value::from(at.to_iso8601());
    entity.properties.extend([
        ("lifecycle_state".to_owned(), to.into()),
        ("previous_lifecycle_state".to_owned(), from.into()),
        ("state_transition_reason".to_owned(), reason.into()),
        ("state_transition_at".to_owned(), time.clone()),
        ("last_semantic_op".to_owned(), "transition_state".into()),
    ]);
    if let Some(version) = &op.expected_entity_version {
        let field = "expected_entity_version".to_owned();
        entity.properties.insert(field, version.as_str().into());
    }
    let description = op
        .description
        .clone()
        .unwrap_or_else(|| format!("{key} transitioned from {from} to {to}: {reason}"));
    let identity = request.idempotency_key.as_deref().unwrap_or(reason);
    let seed = format!("transition_state:{key}:{from}:{to}:{identity}");
    let activity = format!("activity:{}", sha256_hex_prefix(seed.as_bytes(), 12));
    let mut activity = GraphEntityRef::minted(activity, EntityLabel::Activity);
    activity.description = Some(description.clone());
    activity.properties.extend([
        ("verb_class".to_owned(), "transition_state".into()),
        ("occurred_at".to_owned(), time.clone()),
    ]);
    let properties = vec![
        ("verb_class", "transition_state".into()),
        ("occurred_at", time),
        ("state_transition_from", from.into()),
        ("state_transition_to", to.into()),
        ("state_transition_reason", reason.into()),
    ];
    let claim = SemanticMutation {
        op: SemanticMutationOp::AssertClaim,
        subject: Some(activity),
        predicate: Some(EdgeType::Mentions.spec().name.to_owned()),
        object: Some(entity),
        truth: Some(TruthClass::TimelineEvent),
        description: Some(description),
        ..op.clone()
    };
    Some((claim, properties))
}

/// The subgraph of a change to an entity itself.
fn subgraph_for_entity(label: EntityLabel) -> &'static str {
    use EntityLabel as Label;
    match label {
        Label::Preference | Label::Policy | Label::Decision => "decisions",
        Label::BugPattern | Label::Fix => "debugging",
        Label::Activity => "recent_changes",
        Label::Document | Label::DocumentSection => "knowledge",
        other => match other.spec().category {
            "topology" => "infra_topology",
            "ownership" | "people" => "code_topology",
            "timeline" => "recent_changes",
            "knowledge" => "knowledge",
            "generic" => "admin",
            _ => "memory",
        },
    }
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
        .discriminator
        .as_deref()
        .or_else(|| op.evidence.first().map(|e| e.source_ref.as_str()))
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
    let happened = op
        .occurred_at
        .filter(|_| truth == TruthClass::TimelineEvent);
    let valid_at = op.valid_from.or(happened).unwrap_or(anchor);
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
/// without the versions that it expects and its approval, so a retry of the same
/// content has the same one.
pub fn request_fingerprint(request: &SemanticMutationRequest) -> String {
    let mut cloned = request.clone();
    cloned.expected_subgraph_versions.clear();
    cloned.approved_by = None;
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
    use serde_json::json;

    fn sample_request(truth: TruthClass, with_evidence: bool) -> SemanticMutationRequest {
        let evidence = json!({"source_ref": "CODEOWNERS", "authority": "repository_metadata"});
        request(json!([{
            "op": "link_entities", "subject": {"key": "service:api", "name": "API"},
            "predicate": "OWNED_BY", "object": {"key": "team:core", "type": "Team"},
            "truth": truth, "confidence": 1.0, "description": "Core owns API",
            "evidence": if with_evidence { vec![evidence] } else { vec![] },
        }]))
    }

    fn request(operations: serde_json::Value) -> SemanticMutationRequest {
        let request = json!({"pot_id": "pot-1", "operations": operations, "idempotency_key": "i"});
        serde_json::from_value(request).unwrap()
    }

    #[test]
    fn events_merges_and_transitions_write_claims() {
        let now = UtcMicros::from_secs(1_700_000_000);
        let batch = lower_semantic_request(
            &request(json!([
                {"op": "append_event", "verb": "deployed", "actor": "person:ada",
                 "occurred_at": "2023-01-01T00:00:00Z", "targets": ["service:web"],
                 "mentions": ["decision:use-lmdb"], "description": "Ada deployed web"},
                {"op": "merge_duplicate_entities", "subject": "service:web2",
                 "object": "service:web", "external_ids": {"repo": 7}, "reason": "renamed"},
                {"op": "transition_state", "subject": "decision:use-lmdb", "reason": "agreed",
                 "from_state": "proposed", "to_state": "accepted"},
                {"op": "supersede_claim", "subject": "service:web", "predicate": "OWNED_BY",
                 "object": "team:core", "superseded_by": "team:infra", "reason": "handover"},
            ])),
            now,
        )
        .unwrap();
        let claims: Vec<_> = batch
            .edge_upserts
            .iter()
            .map(|one| (one.edge_type.as_str(), one.to_entity_key.as_str()))
            .collect();
        let activity = batch.edge_upserts[0].to_entity_key.as_str();
        assert_eq!(
            claims,
            [
                ("PERFORMED", activity),
                ("TOUCHED", "service:web"),
                ("MENTIONS", "decision:use-lmdb"),
                ("RELATED_TO", "service:web"),
                ("MENTIONS", "decision:use-lmdb"),
                ("OWNED_BY", "team:infra"),
            ]
        );
        let event = &batch.edge_upserts[1].properties;
        assert_eq!(event["valid_at"], "2023-01-01T00:00:00+00:00");
        assert_eq!(event["truth"], "timeline_event");
        assert_eq!(
            batch.edge_upserts[3].properties["subgraph"],
            "infra_topology"
        );
        let entity = |key: &str| {
            let mut found = batch.entity_upserts.iter();
            &found.find(|one| one.entity_key == key).unwrap().properties
        };
        assert_eq!(entity("service:web2")["merged_into"], "service:web");
        assert_eq!(entity("decision:use-lmdb")["lifecycle_state"], "accepted");
        let ended = &batch.invalidations[0];
        assert_eq!(ended.superseded_by_key.as_deref(), Some("team:infra"));
        assert_eq!(ended.valid_to, now);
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
