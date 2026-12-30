//! Portable Snapshot v2 validation, normalization, and merge safety.
//!
//! Enforces invariants `SNP-1` and `SNP-2` from
//! `spec/rust-port/core-invariants.md`, matching
//! `potpie_context_engine/core/graph_snapshot.py`.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::claims::{
    default_singleton_predicates, validate_incarnation_history, ClaimInterval, ClaimRow, UtcMicros,
};
use crate::ontology::{EvidenceStrength, TruthClass};

/// Version tag accepted by the snapshot reader.
pub const SNAPSHOT_FORMAT_VERSION: &str = "2";
/// Internal property names that imports cannot supply.
pub const RESERVED_SNAPSHOT_PROPERTIES: [&str; 2] = [
    "__potpie_snapshot_properties_v2",
    "__potpie_snapshot_claim_fields_v2",
];

/// Reason a graph export cannot be decoded or merged.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum SnapshotError {
    /// The root must be a JSON object.
    #[error("snapshot payload must be a non-empty JSON object")]
    NotAnObject,
    /// The supplied format tag is unsupported.
    #[error("unsupported snapshot format_version: {0:?}")]
    UnsupportedFormatVersion(String),
    /// A value fails validation at the reported location.
    #[error("missing or invalid field: {0}")]
    InvalidField(String),
    /// The object contains unexpected keys.
    #[error("unknown fields at {path}: {fields:?}")]
    UnknownFields {
        /// Location of the object.
        path: String,
        /// Names outside the schema.
        fields: Vec<String>,
    },
    /// The input supplies a store-owned attribute.
    #[error("reserved snapshot property key used at {path}: {key:?}")]
    ReservedProperty {
        /// Location of the property map.
        path: String,
        /// Forbidden property name.
        key: String,
    },
    /// Two rows have the same entity identity.
    #[error("duplicate entity identity: {0}")]
    DuplicateEntity(String),
    /// Two rows have the same claim identity.
    #[error("duplicate claim identity: {0}")]
    DuplicateClaim(String),
    /// Referenced endpoints are absent.
    #[error("snapshot claims reference missing entities: {0:?}")]
    MissingEntities(Vec<String>),
    /// The incoming row disagrees with a stored row.
    #[error("snapshot incarnation conflicts with target: {0}")]
    MergeConflict(String),
    /// The merged validity intervals would conflict.
    #[error("snapshot merge violates temporal history: {0}")]
    HistoryConflict(String),
}

/// Portable entity representation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SnapshotEntity {
    /// Canonical entity identity.
    pub key: String,
    /// Ontology labels on the entity.
    pub labels: Vec<String>,
    /// Attributes included in the export.
    pub properties: BTreeMap<String, serde_json::Value>,
}

impl SnapshotEntity {
    /// SNP-3: what the entity says, without the record ID that its pot gave it.
    pub fn without_id(&self) -> Self {
        let mut entity = self.clone();
        entity.properties.remove("record_id");
        entity.properties.remove("uuid");
        entity
    }
}

/// Portable assertion with provenance and validity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SnapshotClaim {
    /// Incarnation identity, when available.
    pub record_id: Option<String>,
    /// Logical identity across incarnations.
    pub claim_key: String,
    /// Relation or property asserted.
    pub predicate: String,
    /// Key of the entity being described.
    pub subject_key: String,
    /// Required, nonempty key of the target entity.
    pub object_key: String,
    /// System that supplied the assertion.
    pub source_system: Option<String>,
    /// Reference within the originating system.
    pub source_ref: Option<String>,
    /// Text of the assertion.
    pub fact: Option<String>,
    /// Partition that owns the assertion.
    pub subgraph: Option<String>,
    /// How the assertion became known.
    pub truth: Option<String>,
    /// Supporting explanation.
    pub description: Option<String>,
    /// Deployment context.
    pub environment: Option<String>,
    /// Write that produced the assertion.
    pub mutation_id: Option<String>,
    /// Graph rules in force at write time.
    pub graph_contract_version: Option<String>,
    /// Ontology in force at write time.
    pub ontology_version: Option<String>,
    /// Start of the validity interval.
    pub valid_at: Option<String>,
    /// Time of invalidation.
    pub invalid_at: Option<String>,
    /// Time of observation.
    pub observed_at: Option<String>,
    /// Scheduled end of validity.
    pub valid_until: Option<String>,
    /// Certainty of the assertion.
    pub confidence: Option<f64>,
    /// Strength of supporting material.
    pub evidence_strength: String,
    /// Locations that support the assertion.
    pub source_refs: Vec<String>,
    /// Structured supporting observations.
    pub evidence: Vec<serde_json::Value>,
    /// Vector for the assertion text.
    pub fact_embedding: Option<Vec<f32>>,
    /// Other exported attributes.
    pub properties: BTreeMap<String, serde_json::Value>,
}

impl SnapshotClaim {
    /// Resolves the record ID and rejects conflicting copies.
    pub fn record_identity(&self) -> Result<Option<String>, SnapshotError> {
        let prop_rid =
            extract_opt_nonempty_string(self.properties.get("record_id"), "properties.record_id")?;
        let prop_uuid =
            extract_opt_nonempty_string(self.properties.get("uuid"), "properties.uuid")?;
        if let (Some(a), Some(b)) = (&self.record_id, &prop_rid) {
            if a != b {
                return Err(SnapshotError::InvalidField(
                    "conflicting record_id values".into(),
                ));
            }
        }
        Ok(self.record_id.clone().or(prop_rid).or(prop_uuid))
    }

    /// Uses the record ID or falls back to a legacy claim key.
    pub fn snapshot_identity(&self) -> Result<String, SnapshotError> {
        if self.claim_key.is_empty() {
            return Err(SnapshotError::InvalidField("claim.claim_key".into()));
        }
        Ok(match self.record_identity()? {
            Some(rid) => format!("record:{rid}"),
            None => format!("legacy:{}", self.claim_key),
        })
    }

    /// Parses times and constructs a row for the destination pot.
    pub fn to_claim_row(&self, pot_id: &str) -> Result<ClaimRow, SnapshotError> {
        let valid_at = match &self.valid_at {
            Some(ts) => Some(
                UtcMicros::parse_iso8601(ts)
                    .map_err(|e| SnapshotError::InvalidField(format!("valid_at: {e}")))?,
            ),
            None => None,
        };
        let invalid_at = match &self.invalid_at {
            Some(ts) => Some(
                UtcMicros::parse_iso8601(ts)
                    .map_err(|e| SnapshotError::InvalidField(format!("invalid_at: {e}")))?,
            ),
            None => None,
        };
        let valid_until = match &self.valid_until {
            Some(ts) => Some(
                UtcMicros::parse_iso8601(ts)
                    .map_err(|e| SnapshotError::InvalidField(format!("valid_until: {e}")))?,
            ),
            None => None,
        };
        let observed_at = match &self.observed_at {
            Some(ts) => Some(
                UtcMicros::parse_iso8601(ts)
                    .map_err(|e| SnapshotError::InvalidField(format!("observed_at: {e}")))?,
            ),
            None => None,
        };
        let truth = self.truth.as_deref().and_then(TruthClass::from_str_opt);
        let strength = EvidenceStrength::from_str_opt(&self.evidence_strength)
            .or_else(|| truth.map(TruthClass::evidence_strength))
            .unwrap_or(EvidenceStrength::Stated);

        Ok(ClaimRow {
            record_id: self.record_identity()?.unwrap_or_default(),
            claim_key: self.claim_key.clone(),
            pot_id: pot_id.to_string(),
            subgraph: self.subgraph.clone(),
            subject_key: self.subject_key.clone(),
            predicate: self.predicate.clone(),
            object_key: self.object_key.clone(),
            environment: self.environment.clone(),
            source_system: self.source_system.clone(),
            source_ref: self.source_ref.clone(),
            fact: self.fact.clone(),
            description: self.description.clone(),
            truth,
            evidence_strength: strength,
            confidence: self.confidence,
            mutation_id: self.mutation_id.clone(),
            interval: ClaimInterval {
                valid_at,
                invalid_at,
                valid_until,
            },
            observed_at,
            retired: false,
            source_refs: self.source_refs.clone(),
            evidence: self.evidence.clone(),
            fact_embedding: self.fact_embedding.clone(),
            properties: self.properties.clone(),
        })
    }
}

/// Portable graph data in the version 2 format.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SnapshotV2 {
    /// Schema tag for this export.
    pub format_version: String,
    /// Originating pot.
    pub pot_id: String,
    /// Entities referenced by the graph.
    pub entities: Vec<SnapshotEntity>,
    /// Assertions including their history.
    pub claims: Vec<SnapshotClaim>,
}

const ALLOWED_TOP_FIELDS: [&str; 4] = ["format_version", "pot_id", "entities", "claims"];
const ALLOWED_ENTITY_FIELDS: [&str; 3] = ["key", "labels", "properties"];
const ALLOWED_CLAIM_FIELDS: [&str; 25] = [
    "predicate",
    "subject_key",
    "object_key",
    "record_id",
    "claim_key",
    "source_system",
    "source_ref",
    "fact",
    "subgraph",
    "truth",
    "description",
    "environment",
    "mutation_id",
    "graph_contract_version",
    "ontology_version",
    "valid_at",
    "invalid_at",
    "observed_at",
    "valid_until",
    "properties",
    "fact_embedding",
    "confidence",
    "source_refs",
    "evidence",
    "evidence_strength",
];

fn check_unknown_fields(
    obj: &serde_json::Map<String, serde_json::Value>,
    allowed: &[&str],
    path: &str,
) -> Result<(), SnapshotError> {
    let mut unknown: Vec<String> = obj
        .keys()
        .filter(|k| !allowed.contains(&k.as_str()))
        .cloned()
        .collect();
    if !unknown.is_empty() {
        unknown.sort();
        return Err(SnapshotError::UnknownFields {
            path: path.to_string(),
            fields: unknown,
        });
    }
    Ok(())
}

fn check_reserved_props(
    props: &BTreeMap<String, serde_json::Value>,
    path: &str,
) -> Result<(), SnapshotError> {
    for reserved in RESERVED_SNAPSHOT_PROPERTIES {
        if props.contains_key(reserved) {
            return Err(SnapshotError::ReservedProperty {
                path: path.to_string(),
                key: reserved.to_string(),
            });
        }
    }
    Ok(())
}

fn extract_opt_nonempty_string(
    value: Option<&serde_json::Value>,
    path: &str,
) -> Result<Option<String>, SnapshotError> {
    match value {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::String(s)) if !s.is_empty() => Ok(Some(s.clone())),
        _ => Err(SnapshotError::InvalidField(path.to_string())),
    }
}

fn extract_req_nonempty_string(
    obj: &serde_json::Map<String, serde_json::Value>,
    field: &str,
    path: &str,
) -> Result<String, SnapshotError> {
    match obj.get(field) {
        Some(serde_json::Value::String(s)) if !s.is_empty() => Ok(s.clone()),
        _ => Err(SnapshotError::InvalidField(format!("{path}.{field}"))),
    }
}

/// SNP-1: Validate and deterministically normalize a raw JSON Snapshot v2 payload.
pub fn normalize_snapshot_v2(
    payload: &serde_json::Value,
    target_pot_id: &str,
) -> Result<SnapshotV2, SnapshotError> {
    let obj = payload.as_object().ok_or(SnapshotError::NotAnObject)?;
    if obj.is_empty() {
        return Err(SnapshotError::NotAnObject);
    }
    let version = match obj.get("format_version") {
        Some(serde_json::Value::String(v)) => v.as_str(),
        _ => {
            return Err(SnapshotError::UnsupportedFormatVersion(format!(
                "{:?}",
                obj.get("format_version")
            )));
        }
    };
    if version != SNAPSHOT_FORMAT_VERSION {
        return Err(SnapshotError::UnsupportedFormatVersion(version.to_string()));
    }
    check_unknown_fields(obj, &ALLOWED_TOP_FIELDS, "$")?;

    let source_pot_id = extract_req_nonempty_string(obj, "pot_id", "$")?;
    if target_pot_id.is_empty() {
        return Err(SnapshotError::InvalidField("target_pot_id".into()));
    }

    let entities_raw = obj
        .get("entities")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| SnapshotError::InvalidField("entities".into()))?;
    let claims_raw = obj
        .get("claims")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| SnapshotError::InvalidField("claims".into()))?;

    let mut entities = Vec::with_capacity(entities_raw.len());
    let mut seen_entities: BTreeSet<String> = BTreeSet::new();
    for (idx, raw) in entities_raw.iter().enumerate() {
        let path = format!("entities[{idx}]");
        let eobj = raw
            .as_object()
            .ok_or_else(|| SnapshotError::InvalidField(path.clone()))?;
        check_unknown_fields(eobj, &ALLOWED_ENTITY_FIELDS, &path)?;
        let key = extract_req_nonempty_string(eobj, "key", &path)?;
        let labels_val = eobj
            .get("labels")
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| SnapshotError::InvalidField(format!("{path}.labels")))?;
        let mut labels = Vec::with_capacity(labels_val.len());
        let mut label_set = BTreeSet::new();
        for lv in labels_val {
            let ls = lv
                .as_str()
                .filter(|s| !s.is_empty())
                .ok_or_else(|| SnapshotError::InvalidField(format!("{path}.labels")))?;
            if !label_set.insert(ls) {
                return Err(SnapshotError::InvalidField(format!(
                    "{path}.labels contains duplicates"
                )));
            }
            labels.push(ls.to_string());
        }
        labels.sort();

        let props_map = eobj
            .get("properties")
            .and_then(serde_json::Value::as_object)
            .ok_or_else(|| SnapshotError::InvalidField(format!("{path}.properties")))?;
        let props: BTreeMap<String, serde_json::Value> = props_map
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        check_reserved_props(&props, &format!("{path}.properties"))?;

        if !seen_entities.insert(key.clone()) {
            return Err(SnapshotError::DuplicateEntity(key));
        }
        entities.push(SnapshotEntity {
            key,
            labels,
            properties: props,
        });
    }

    let mut claims = Vec::with_capacity(claims_raw.len());
    let mut seen_claim_ids: BTreeSet<String> = BTreeSet::new();
    let claim_prefix = format!("claim:{source_pot_id}:");

    for (idx, raw) in claims_raw.iter().enumerate() {
        let path = format!("claims[{idx}]");
        let cobj = raw
            .as_object()
            .ok_or_else(|| SnapshotError::InvalidField(path.clone()))?;
        check_unknown_fields(cobj, &ALLOWED_CLAIM_FIELDS, &path)?;

        let predicate = extract_req_nonempty_string(cobj, "predicate", &path)?;
        let subject_key = extract_req_nonempty_string(cobj, "subject_key", &path)?;
        let object_key = extract_req_nonempty_string(cobj, "object_key", &path)?;
        let mut claim_key = extract_req_nonempty_string(cobj, "claim_key", &path)?;
        if source_pot_id != target_pot_id {
            if let Some(rest) = claim_key.strip_prefix(&claim_prefix) {
                claim_key = format!("claim:{target_pot_id}:{rest}");
            }
        }

        let props: BTreeMap<String, serde_json::Value> = match cobj.get("properties") {
            None => BTreeMap::new(),
            Some(serde_json::Value::Object(map)) => {
                map.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
            }
            _ => return Err(SnapshotError::InvalidField(format!("{path}.properties"))),
        };
        check_reserved_props(&props, &format!("{path}.properties"))?;

        let source_refs: Vec<String> = match cobj.get("source_refs") {
            None => Vec::new(),
            Some(serde_json::Value::Array(arr)) => {
                let mut out = Vec::with_capacity(arr.len());
                for item in arr {
                    let s = item.as_str().filter(|s| !s.is_empty()).ok_or_else(|| {
                        SnapshotError::InvalidField(format!("{path}.source_refs"))
                    })?;
                    out.push(s.to_string());
                }
                out
            }
            _ => return Err(SnapshotError::InvalidField(format!("{path}.source_refs"))),
        };

        let evidence: Vec<serde_json::Value> = match cobj.get("evidence") {
            None => Vec::new(),
            Some(serde_json::Value::Array(arr)) => {
                if arr.iter().any(|v| !v.is_object()) {
                    return Err(SnapshotError::InvalidField(format!("{path}.evidence")));
                }
                arr.clone()
            }
            _ => return Err(SnapshotError::InvalidField(format!("{path}.evidence"))),
        };

        let fact_embedding: Option<Vec<f32>> = match cobj.get("fact_embedding") {
            None | Some(serde_json::Value::Null) => None,
            Some(serde_json::Value::Array(arr)) => {
                let mut vec = Vec::with_capacity(arr.len());
                for item in arr {
                    let n = item.as_f64().ok_or_else(|| {
                        SnapshotError::InvalidField(format!("{path}.fact_embedding"))
                    })?;
                    if !n.is_finite() {
                        return Err(SnapshotError::InvalidField(format!(
                            "{path}.fact_embedding"
                        )));
                    }
                    vec.push(n as f32);
                }
                Some(vec)
            }
            _ => {
                return Err(SnapshotError::InvalidField(format!(
                    "{path}.fact_embedding"
                )))
            }
        };

        let confidence: Option<f64> = match cobj.get("confidence") {
            None | Some(serde_json::Value::Null) => None,
            Some(v) => {
                let c = v
                    .as_f64()
                    .ok_or_else(|| SnapshotError::InvalidField(format!("{path}.confidence")))?;
                if !c.is_finite() || !(0.0..=1.0).contains(&c) {
                    return Err(SnapshotError::InvalidField(format!("{path}.confidence")));
                }
                Some(c)
            }
        };

        let valid_at =
            extract_opt_nonempty_string(cobj.get("valid_at"), &format!("{path}.valid_at"))?;
        let invalid_at =
            extract_opt_nonempty_string(cobj.get("invalid_at"), &format!("{path}.invalid_at"))?;
        let observed_at =
            extract_opt_nonempty_string(cobj.get("observed_at"), &format!("{path}.observed_at"))?;
        let valid_until =
            extract_opt_nonempty_string(cobj.get("valid_until"), &format!("{path}.valid_until"))?;

        for (fname, ts) in [
            ("valid_at", &valid_at),
            ("invalid_at", &invalid_at),
            ("observed_at", &observed_at),
            ("valid_until", &valid_until),
        ] {
            if let Some(val) = ts {
                UtcMicros::parse_iso8601(val)
                    .map_err(|_| SnapshotError::InvalidField(format!("{path}.{fname}")))?;
            }
        }

        let truth = extract_opt_nonempty_string(cobj.get("truth"), &format!("{path}.truth"))?;
        let expected_strength = truth
            .as_deref()
            .and_then(TruthClass::from_str_opt)
            .map(TruthClass::evidence_strength)
            .unwrap_or(EvidenceStrength::Stated)
            .as_str()
            .to_string();
        let evidence_strength = match cobj.get("evidence_strength") {
            None | Some(serde_json::Value::Null) => expected_strength,
            Some(serde_json::Value::String(s)) if !s.is_empty() => s.clone(),
            _ => {
                return Err(SnapshotError::InvalidField(format!(
                    "{path}.evidence_strength"
                )));
            }
        };

        let claim = SnapshotClaim {
            record_id: extract_opt_nonempty_string(
                cobj.get("record_id"),
                &format!("{path}.record_id"),
            )?,
            claim_key,
            predicate,
            subject_key,
            object_key,
            source_system: extract_opt_nonempty_string(
                cobj.get("source_system"),
                &format!("{path}.source_system"),
            )?,
            source_ref: extract_opt_nonempty_string(
                cobj.get("source_ref"),
                &format!("{path}.source_ref"),
            )?,
            fact: extract_opt_nonempty_string(cobj.get("fact"), &format!("{path}.fact"))?,
            subgraph: extract_opt_nonempty_string(
                cobj.get("subgraph"),
                &format!("{path}.subgraph"),
            )?,
            truth,
            description: extract_opt_nonempty_string(
                cobj.get("description"),
                &format!("{path}.description"),
            )?,
            environment: extract_opt_nonempty_string(
                cobj.get("environment"),
                &format!("{path}.environment"),
            )?,
            mutation_id: extract_opt_nonempty_string(
                cobj.get("mutation_id"),
                &format!("{path}.mutation_id"),
            )?,
            graph_contract_version: extract_opt_nonempty_string(
                cobj.get("graph_contract_version"),
                &format!("{path}.graph_contract_version"),
            )?,
            ontology_version: extract_opt_nonempty_string(
                cobj.get("ontology_version"),
                &format!("{path}.ontology_version"),
            )?,
            valid_at,
            invalid_at,
            observed_at,
            valid_until,
            confidence,
            evidence_strength,
            source_refs,
            evidence,
            fact_embedding,
            properties: props,
        };

        let ident = claim.snapshot_identity()?;
        if !seen_claim_ids.insert(ident.clone()) {
            return Err(SnapshotError::DuplicateClaim(ident));
        }
        claims.push(claim);
    }

    // Referential integrity check: every claim endpoint must exist in entities.
    let mut missing: BTreeSet<String> = BTreeSet::new();
    for claim in &claims {
        if !seen_entities.contains(&claim.subject_key) {
            missing.insert(claim.subject_key.clone());
        }
        if !seen_entities.contains(&claim.object_key) {
            missing.insert(claim.object_key.clone());
        }
    }
    if !missing.is_empty() {
        return Err(SnapshotError::MissingEntities(
            missing.into_iter().collect(),
        ));
    }

    entities.sort_by(|a, b| a.key.cmp(&b.key));
    claims.sort_by(|a, b| {
        a.snapshot_identity()
            .unwrap_or_default()
            .cmp(&b.snapshot_identity().unwrap_or_default())
    });

    Ok(SnapshotV2 {
        format_version: SNAPSHOT_FORMAT_VERSION.to_string(),
        pot_id: target_pot_id.to_string(),
        entities,
        claims,
    })
}

/// SNP-2: Validate merging an incoming Snapshot v2 into existing entities and claims.
pub fn validate_snapshot_merge(
    existing_entities: &[SnapshotEntity],
    existing_claims: &[SnapshotClaim],
    incoming: &SnapshotV2,
) -> Result<(), SnapshotError> {
    let existing_entity_map: BTreeMap<&str, &SnapshotEntity> = existing_entities
        .iter()
        .map(|e| (e.key.as_str(), e))
        .collect();
    for entity in &incoming.entities {
        if let Some(&prior) = existing_entity_map.get(entity.key.as_str()) {
            if prior.without_id() != entity.without_id() {
                return Err(SnapshotError::MergeConflict(entity.key.clone()));
            }
        }
    }

    let mut existing_claim_map: BTreeMap<String, &SnapshotClaim> = BTreeMap::new();
    for claim in existing_claims {
        existing_claim_map.insert(claim.snapshot_identity()?, claim);
    }
    for claim in &incoming.claims {
        let ident = claim.snapshot_identity()?;
        if let Some(&prior) = existing_claim_map.get(&ident) {
            if prior != claim {
                return Err(SnapshotError::MergeConflict(claim.claim_key.clone()));
            }
        }
    }

    // Merge unique claim identities and validate temporal + singleton incarnation history.
    let mut merged: BTreeMap<String, &SnapshotClaim> = BTreeMap::new();
    for claim in existing_claims {
        merged.insert(claim.snapshot_identity()?, claim);
    }
    for claim in &incoming.claims {
        merged.insert(claim.snapshot_identity()?, claim);
    }
    let mut rows = Vec::with_capacity(merged.len());
    for claim in merged.values() {
        rows.push(claim.to_claim_row(&incoming.pot_id)?);
    }
    validate_incarnation_history(&rows, &default_singleton_predicates())
        .map_err(|e| SnapshotError::HistoryConflict(e.to_string()))?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn minimal_snapshot() -> serde_json::Value {
        serde_json::json!({
            "format_version": "2",
            "pot_id": "pot-src",
            "entities": [
                {"key": "service:api", "labels": ["Service"], "properties": {"record_id": "ent-1"}},
                {"key": "team:core", "labels": ["Team"], "properties": {"record_id": "ent-2"}}
            ],
            "claims": [
                {
                    "record_id": "clm-1",
                    "claim_key": "claim:pot-src:code_topology:service:api:OWNED_BY:team:core:abc",
                    "predicate": "OWNED_BY",
                    "subject_key": "service:api",
                    "object_key": "team:core",
                    "truth": "authoritative_fact",
                    "valid_at": "2026-06-01T00:00:00+00:00",
                    "properties": {"source_identity_stable": true},
                    "source_system": "github",
                    "source_ref": "CODEOWNERS"
                }
            ]
        })
    }

    #[test]
    fn normalizes_retargets_and_rejects_dangling_endpoints() {
        let snap = normalize_snapshot_v2(&minimal_snapshot(), "pot-dst").unwrap();
        assert_eq!(snap.pot_id, "pot-dst");
        assert!(snap.claims[0].claim_key.starts_with("claim:pot-dst:"));
        assert_eq!(snap.claims[0].evidence_strength, "deterministic");

        let mut bad = minimal_snapshot();
        bad["entities"].as_array_mut().unwrap().pop();
        assert!(matches!(
            normalize_snapshot_v2(&bad, "pot-dst"),
            Err(SnapshotError::MissingEntities(_))
        ));
    }

    #[test]
    fn rejects_reserved_properties_and_unknown_fields() {
        let mut bad = minimal_snapshot();
        bad["extra"] = serde_json::json!(1);
        assert!(matches!(
            normalize_snapshot_v2(&bad, "pot-dst"),
            Err(SnapshotError::UnknownFields { .. })
        ));

        let mut reserved = minimal_snapshot();
        reserved["entities"][0]["properties"]["__potpie_snapshot_properties_v2"] =
            serde_json::json!(true);
        assert!(matches!(
            normalize_snapshot_v2(&reserved, "pot-dst"),
            Err(SnapshotError::ReservedProperty { .. })
        ));
    }

    #[test]
    fn merge_allows_exact_replay_and_rejects_reassigned_record_id() {
        let snap = normalize_snapshot_v2(&minimal_snapshot(), "pot-1").unwrap();
        assert!(validate_snapshot_merge(&snap.entities, &snap.claims, &snap).is_ok());

        let mut reassigned = snap.clone();
        reassigned.claims[0].claim_key = "claim:pot-1:other".into();
        assert!(matches!(
            validate_snapshot_merge(&snap.entities, &snap.claims, &reassigned),
            Err(SnapshotError::MergeConflict(key)) if key == "claim:pot-1:other"
        ));
    }
}
