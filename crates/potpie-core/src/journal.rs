//! Storage-independent graph journal contracts and server-only restore types.
//!
//! Enforces invariants `JRN-1` and `JRN-2` from
//! `spec/rust-port/core-invariants.md`, matching
//! `potpie_context_engine/core/graph_journal.py` and `journal_inverse.py`.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::claims::UtcMicros;
use crate::identity::sha256_hex;
use crate::mutations::canonical_json_bytes;

pub const JOURNAL_SCHEMA_VERSION: u32 = 1;
pub const JOURNAL_FIELD_REGISTRY_VERSION: u32 = 1;

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum JournalError {
    #[error("{code}: {message}")]
    Invariant { code: &'static str, message: String },
}

impl JournalError {
    pub fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self::Invariant {
            code,
            message: message.into(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AccessLevel {
    Read,
    Write,
    Admin,
}

impl AccessLevel {
    pub const fn rank(self) -> u8 {
        match self {
            Self::Read => 0,
            Self::Write => 1,
            Self::Admin => 2,
        }
    }
}

pub fn strongest_access(levels: &[AccessLevel]) -> AccessLevel {
    levels
        .iter()
        .copied()
        .max_by_key(|a| a.rank())
        .unwrap_or(AccessLevel::Write)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RestoreMode {
    Revert,
    Rollback,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JournalRecordKind {
    Entity,
    Claim,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JournalRecord {
    pub record_id: String,
    pub pot_id: String,
    pub logical_key: String,
    pub kind: JournalRecordKind,
    pub fields: BTreeMap<String, serde_json::Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FieldValue {
    pub present: bool,
    pub value: Option<serde_json::Value>,
}

impl FieldValue {
    pub fn absent() -> Self {
        Self {
            present: false,
            value: None,
        }
    }

    pub fn present(value: serde_json::Value) -> Self {
        Self {
            present: true,
            value: Some(value),
        }
    }

    pub fn validate(&self) -> Result<(), JournalError> {
        if !self.present && self.value.is_some() {
            return Err(JournalError::new(
                "invalid_journal",
                "absent fields cannot carry a value",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FieldChange {
    pub path: Vec<String>,
    pub before: FieldValue,
    pub after: FieldValue,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecordChange {
    pub record_id: String,
    pub logical_key: String,
    pub kind: JournalRecordKind,
    pub action: String,
    pub fields: Vec<FieldChange>,
    pub before_record: Option<JournalRecord>,
    pub after_record: Option<JournalRecord>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct JournalLimits {
    pub max_records: usize,
    pub max_bytes: usize,
    pub max_detail_records: usize,
    pub max_page_size: usize,
}

impl Default for JournalLimits {
    fn default() -> Self {
        Self {
            max_records: 1_000,
            max_bytes: 8_000_000,
            max_detail_records: 200,
            max_page_size: 200,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceGuard {
    pub operation_id: String,
    pub owner: String,
    pub generation: u64,
    pub status: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JournalState {
    pub pot_id: String,
    pub generation: String,
    pub sequence: u64,
    pub head: Option<String>,
    pub coverage_start: u64,
    pub resource_generation: u64,
    pub resource_guard: Option<ResourceGuard>,
    pub rollback_enabled: bool,
    pub limits: JournalLimits,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CommitReceipt {
    pub commit_id: String,
    pub pot_id: String,
    pub journal_generation: String,
    pub sequence: u64,
    pub parent_commit_id: Option<String>,
    pub fingerprint: String,
    pub committed_at: UtcMicros,
    pub actor: String,
    pub message: String,
    pub origin: String,
    pub required_access: AccessLevel,
    pub rollback_supported: bool,
    pub diff_complete: bool,
    pub semantic_changes: Vec<RecordChange>,
}

impl CommitReceipt {
    pub const fn can_undo(&self) -> bool {
        self.rollback_supported && self.diff_complete
    }
}

/// JRN-1: Server-only restore patch. Deliberately does NOT implement `serde::Deserialize`
/// so untrusted wire requests can never inject arbitrary restore records.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RestoreRecord {
    pub before: JournalRecord,
    pub after: JournalRecord,
}

/// JRN-1: Server-only verified restore plan constructed strictly by inverse planning.
/// Deliberately does NOT implement `serde::Deserialize`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RestorePlan {
    pub pot_id: String,
    pub journal_generation: String,
    pub resource_generation: u64,
    pub expected_head: String,
    pub patches: Vec<RestoreRecord>,
    pub selected_commit_ids: Vec<String>,
    pub required_access: AccessLevel,
    pub inverse_hash: String,
    pub mode: RestoreMode,
    pub target_commit_id: String,
}

impl RestorePlan {
    /// Construct a verified `RestorePlan` with its canonical `inverse_hash` computed
    /// strictly over its sorted patches.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        pot_id: String,
        journal_generation: String,
        resource_generation: u64,
        expected_head: String,
        mut patches: Vec<RestoreRecord>,
        selected_commit_ids: Vec<String>,
        required_access: AccessLevel,
        mode: RestoreMode,
        target_commit_id: String,
        limits: JournalLimits,
    ) -> Result<Self, JournalError> {
        patches.sort_by(|a, b| a.before.record_id.cmp(&b.before.record_id));
        if patches.len() > limits.max_records {
            return Err(JournalError::new(
                "limit_exceeded",
                "atomic rollback record limit exceeded",
            ));
        }
        let encoded = canonical_patches_bytes(&patches);
        if encoded.len() > limits.max_bytes {
            return Err(JournalError::new(
                "limit_exceeded",
                "atomic rollback byte limit exceeded",
            ));
        }
        let inverse_hash = sha256_hex(&encoded);
        Ok(Self {
            pot_id,
            journal_generation,
            resource_generation,
            expected_head,
            patches,
            selected_commit_ids,
            required_access,
            inverse_hash,
            mode,
            target_commit_id,
        })
    }

    /// Recompute `inverse_hash` from the plan's patches and check equality.
    pub fn verify_inverse_hash(&self) -> bool {
        compute_inverse_hash(&self.patches) == self.inverse_hash
    }
}

fn canonical_patches_bytes(patches: &[RestoreRecord]) -> Vec<u8> {
    let pairs: Vec<(&JournalRecord, &JournalRecord)> =
        patches.iter().map(|p| (&p.before, &p.after)).collect();
    let val = serde_json::to_value(&pairs).expect("RestoreRecord serializes");
    canonical_json_bytes(&val)
}

/// JRN-2: Deterministic SHA-256 hash over a restore plan's `(before, after)` patch list.
pub fn compute_inverse_hash(patches: &[RestoreRecord]) -> String {
    sha256_hex(&canonical_patches_bytes(patches))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_record(id: &str, active: bool) -> JournalRecord {
        let mut fields = BTreeMap::new();
        fields.insert("active".into(), serde_json::Value::Bool(active));
        JournalRecord {
            record_id: id.into(),
            pot_id: "pot-1".into(),
            logical_key: "service:api".into(),
            kind: JournalRecordKind::Entity,
            fields,
        }
    }

    #[test]
    fn inverse_hash_is_deterministic_and_sensitive_to_changes() {
        let p1 = RestoreRecord {
            before: sample_record("r1", true),
            after: sample_record("r1", false),
        };
        let p2 = RestoreRecord {
            before: sample_record("r2", false),
            after: sample_record("r2", true),
        };

        let plan_a = RestorePlan::new(
            "pot-1".into(),
            "gen-1".into(),
            0,
            "c2".into(),
            vec![p2.clone(), p1.clone()],
            vec!["c2".into()],
            AccessLevel::Write,
            RestoreMode::Revert,
            "c2".into(),
            JournalLimits::default(),
        )
        .unwrap();

        let plan_b = RestorePlan::new(
            "pot-1".into(),
            "gen-1".into(),
            0,
            "c2".into(),
            vec![p1.clone(), p2],
            vec!["c2".into()],
            AccessLevel::Write,
            RestoreMode::Revert,
            "c2".into(),
            JournalLimits::default(),
        )
        .unwrap();

        assert_eq!(plan_a.inverse_hash, plan_b.inverse_hash);
        assert!(plan_a.verify_inverse_hash());

        let mut tampered = plan_a.clone();
        tampered.patches[0]
            .after
            .fields
            .insert("active".into(), serde_json::Value::Bool(true));
        assert!(!tampered.verify_inverse_hash());
    }
}
