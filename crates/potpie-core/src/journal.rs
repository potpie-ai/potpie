//! Storage-independent graph journal contracts and server-only restore types.
//!
//! The rules are `JRN-1` to `JRN-8` in `spec/rust-port/core-invariants.md`.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

use crate::claims::UtcMicros;
use crate::identity::sha256_hex;
use crate::mutations::canonical_json_bytes;

pub const JOURNAL_SCHEMA_VERSION: u32 = 1;
pub const JOURNAL_FIELD_REGISTRY_VERSION: u32 = 1;

/// The code of a refusal that has no code of its own.
pub const INVALID_JOURNAL: &str = "invalid_journal";

/// A journal request that is refused, with the code that callers branch on.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[error("{message}")]
pub struct JournalError {
    pub code: &'static str,
    pub message: String,
}

impl JournalError {
    pub fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(kani, derive(kani::Arbitrary))]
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

/// What a host lets a caller do in one pot (`ACC-1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(kani, derive(kani::Arbitrary))]
pub struct Grants {
    pub access: AccessLevel,
    /// Whether the caller may approve a plan of medium or high risk.
    pub may_approve: bool,
}

impl Grants {
    /// Everything, as the only user of a laptop has.
    pub const FULL: Self = Self {
        access: AccessLevel::Admin,
        may_approve: true,
    };

    pub const fn allows(self, needed: AccessLevel) -> bool {
        self.access.rank() >= needed.rank()
    }

    /// What both allow (`ACC-2`).
    #[must_use]
    pub const fn and(self, other: Self) -> Self {
        Self {
            access: if self.allows(other.access) {
                other.access
            } else {
                self.access
            },
            may_approve: self.may_approve && other.may_approve,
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
                INVALID_JOURNAL,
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

/// The fields that differ, by path. Two maps are compared field by field.
pub fn changed_fields(
    before: &BTreeMap<String, serde_json::Value>,
    after: &BTreeMap<String, serde_json::Value>,
) -> Vec<FieldChange> {
    let mut changes = Vec::new();
    let names: BTreeSet<_> = before.keys().chain(after.keys()).collect();
    for name in names {
        let path = vec![name.clone()];
        collect_changes(path, before.get(name), after.get(name), &mut changes);
    }
    changes
}

fn collect_changes(
    path: Vec<String>,
    before: Option<&serde_json::Value>,
    after: Option<&serde_json::Value>,
    changes: &mut Vec<FieldChange>,
) {
    if before == after {
        return;
    }
    if let (Some(Value::Object(before)), Some(Value::Object(after))) = (before, after) {
        let names: BTreeSet<_> = before.keys().chain(after.keys()).collect();
        for name in names {
            let mut path = path.clone();
            path.push(name.clone());
            collect_changes(path, before.get(name), after.get(name), changes);
        }
        return;
    }
    let side = |value: Option<&Value>| {
        value.map_or_else(FieldValue::absent, |value| {
            FieldValue::present(value.clone())
        })
    };
    changes.push(FieldChange {
        path,
        before: side(before),
        after: side(after),
    });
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

/// What a listing shows of one commit. The records that it changed are stored
/// apart from it, so that a page of commits does not read them.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommitHeader {
    pub pot_id: String,
    pub commit_id: String,
    pub journal_generation: String,
    pub sequence: u64,
    pub parent_commit_id: Option<String>,
    pub actor: String,
    pub origin: String,
    pub message: String,
    pub committed_at: UtcMicros,
    pub required_access: AccessLevel,
    pub rollback_supported: bool,
    pub unsupported_reason: Option<String>,
    /// Whether `touched_keys` names every record that the commit changed.
    pub diff_complete: bool,
    pub affected_record_count: usize,
    pub resource_operation_id: Option<String>,
    /// Sorted, and at most [`JournalLimits::max_records`].
    pub touched_keys: Vec<String>,
    /// SHA-256 over the changed records and the fingerprint of the write.
    pub receipt_hash: String,
}

impl CommitHeader {
    pub const fn can_undo(&self) -> bool {
        self.rollback_supported && self.diff_complete
    }
}

/// How long a restore preview can be applied (JRN-5).
pub const PREVIEW_TTL_MICROS: i64 = 10 * 60 * UtcMicros::MICROS_PER_SEC;

/// A restore that the server has worked out and shown, but not written.
///
/// It names commits only. The records to write are worked out again when it is
/// applied (JRN-1).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RestorePreview {
    pub preview_id: String,
    pub actor: String,
    pub host: String,
    pub pot_id: String,
    pub journal_generation: String,
    pub resource_generation: u64,
    pub expected_head: String,
    pub inverse_hash: String,
    /// The commits that it undoes, oldest first.
    pub target_commit_ids: Vec<String>,
    pub required_access: AccessLevel,
    pub expires_at: UtcMicros,
    /// The commit that the caller named.
    pub target_commit_id: String,
    pub mode: RestoreMode,
    /// The commit that applied it (JRN-6).
    pub commit_id: Option<String>,
}

/// What a request to apply a preview meets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(kani, derive(kani::Arbitrary))]
pub struct PreviewCheck {
    pub owned: bool,
    pub applied: bool,
    pub rollback_enabled: bool,
    pub guarded: bool,
    pub live: bool,
    /// The head and both generations are the ones shown.
    pub fresh: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Admission {
    /// Work the restore out again and write it.
    Write,
    /// Answer with the commit that is already there.
    Replay,
    Refuse(&'static str, &'static str),
}

impl PreviewCheck {
    /// JRN-5 and JRN-6. A replay comes before every check but the owner, because
    /// it writes nothing and its caller may have lost the first answer.
    pub const fn admit(self) -> Admission {
        if !self.owned {
            Admission::Refuse(
                "preview_scope_mismatch",
                "Preview belongs to another actor, host, or pot.",
            )
        } else if self.applied {
            Admission::Replay
        } else if !self.live {
            Admission::Refuse(
                "preview_expired",
                "Preview expired; generate a new preview.",
            )
        } else if !self.rollback_enabled {
            Admission::Refuse(ROLLBACK_DISABLED.0, ROLLBACK_DISABLED.1)
        } else if self.guarded {
            Admission::Refuse(RESOURCE_INCOMPLETE.0, RESOURCE_INCOMPLETE.1)
        } else if !self.fresh {
            Admission::Refuse(
                "preview_stale",
                "Graph or resource generation changed; generate a new preview.",
            )
        } else {
            Admission::Write
        }
    }
}

pub const ROLLBACK_DISABLED: (&str, &str) =
    ("rollback_disabled", "rollback capability is disabled");
pub const RESOURCE_INCOMPLETE: (&str, &str) = (
    "resource_incomplete",
    "resource operation is active or incomplete",
);

impl RestorePreview {
    pub fn check(
        &self,
        actor: &str,
        host: &str,
        journal: &JournalState,
        now: UtcMicros,
    ) -> PreviewCheck {
        PreviewCheck {
            owned: self.actor == actor && self.host == host && self.pot_id == journal.pot_id,
            applied: self.commit_id.is_some(),
            rollback_enabled: journal.rollback_enabled,
            guarded: journal.resource_guard.is_some(),
            live: now < self.expires_at,
            fresh: journal.head.as_ref() == Some(&self.expected_head)
                && journal.generation == self.journal_generation
                && journal.resource_generation == self.resource_generation,
        }
    }
}

/// JRN-1: Server-only restore patch. Deliberately does NOT implement `serde::Deserialize`
/// so untrusted wire requests can never inject arbitrary restore records.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RestoreRecord {
    pub before: JournalRecord,
    pub after: JournalRecord,
}

/// JRN-1: What a restore writes, worked out by the server.
/// Deliberately does NOT implement `serde::Deserialize`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RestorePlan {
    pub patches: Vec<RestoreRecord>,
    /// The commits that it undoes, oldest first.
    pub selected_commit_ids: Vec<String>,
    pub required_access: AccessLevel,
    pub inverse_hash: String,
}

impl RestorePlan {
    /// Sorts the patches and computes the `inverse_hash` over them.
    pub fn new(
        mut patches: Vec<RestoreRecord>,
        selected_commit_ids: Vec<String>,
        required_access: AccessLevel,
        limits: JournalLimits,
    ) -> Result<Self, JournalError> {
        patches.sort_by(|a, b| a.before.record_id.cmp(&b.before.record_id));
        if patches.len() > limits.max_records {
            return Err(JournalError::new(
                INVALID_JOURNAL,
                "atomic rollback record limit exceeded",
            ));
        }
        let encoded = canonical_patches_bytes(&patches);
        if encoded.len() > limits.max_bytes {
            return Err(JournalError::new(
                INVALID_JOURNAL,
                "atomic rollback byte limit exceeded",
            ));
        }
        let inverse_hash = sha256_hex(&encoded);
        Ok(Self {
            patches,
            selected_commit_ids,
            required_access,
            inverse_hash,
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

        let plan = |patches| {
            let undone = vec!["c2".to_owned()];
            RestorePlan::new(
                patches,
                undone,
                AccessLevel::Write,
                JournalLimits::default(),
            )
        };
        let plan_a = plan(vec![p2.clone(), p1.clone()]).unwrap();
        let plan_b = plan(vec![p1.clone(), p2]).unwrap();

        assert_eq!(plan_a.inverse_hash, plan_b.inverse_hash);
        assert!(plan_a.verify_inverse_hash());

        let mut tampered = plan_a.clone();
        tampered.patches[0]
            .after
            .fields
            .insert("active".into(), serde_json::Value::Bool(true));
        assert!(!tampered.verify_inverse_hash());
    }
    #[test]
    fn changed_fields_name_the_path_and_keep_null_apart_from_absent() {
        let record =
            |value: Value| -> BTreeMap<String, Value> { serde_json::from_value(value).unwrap() };
        let before = record(serde_json::json!({
            "active": true, "properties": {"a": 1, "gone": null, "same": [1]}
        }));
        let after = record(serde_json::json!({
            "active": true, "properties": {"a": 2, "new": null, "same": [1]}
        }));
        let changes = changed_fields(&before, &after);
        let shown: Vec<_> = changes
            .iter()
            .map(|one| (one.path.join("."), one.before.present, one.after.present))
            .collect();
        assert_eq!(
            shown,
            [
                ("properties.a".to_owned(), true, true),
                ("properties.gone".to_owned(), true, false),
                ("properties.new".to_owned(), false, true),
            ]
        );
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    /// ACC-2 for every pair of grants: a second limit takes away, and never adds.
    #[kani::proof]
    fn prove_acc2_two_grants_allow_exactly_what_both_allow() {
        let (host, asked): (Grants, Grants) = (kani::any(), kani::any());
        let both = host.and(asked);
        let needed: AccessLevel = kani::any();
        assert!(both.allows(needed) == (host.allows(needed) && asked.allows(needed)));
        assert!(both.may_approve == (host.may_approve && asked.may_approve));
        assert!(both == asked.and(host));
        assert!(Grants::FULL.and(host) == host);
        assert!(Grants::FULL.allows(needed));
    }

    /// JRN-5 and JRN-6 for every request that a preview can meet.
    #[kani::proof]
    fn prove_jrn5_jrn6_a_preview_writes_once_and_replays_for_its_owner() {
        let met: PreviewCheck = kani::any();
        match met.admit() {
            Admission::Write => assert!(
                met.owned
                    && !met.applied
                    && met.rollback_enabled
                    && !met.guarded
                    && met.live
                    && met.fresh
            ),
            Admission::Replay => assert!(met.owned && met.applied),
            Admission::Refuse(..) => assert!(!(met.owned && met.applied)),
        }
    }
}
