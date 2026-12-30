//! Claim lifecycle, temporal intervals, soft closures, and frozen write resolutions.
//!
//! Enforces invariants `CLM-1` through `CLM-5` from
//! `spec/rust-port/core-invariants.md`, matching
//! `potpie_context_engine/core/claim_lifecycle.py`.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::ontology::{EdgeType, EvidenceStrength, TruthClass};

/// UTC timestamp represented as epoch microseconds, eliminating timezone
/// ambiguity and floating-point drift.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize,
)]
#[serde(transparent)]
pub struct UtcMicros(pub i64);

impl UtcMicros {
    /// Microseconds in one second.
    pub const MICROS_PER_SEC: i64 = 1_000_000;

    /// Converts Unix seconds to microseconds, saturating at the integer bounds.
    pub const fn from_secs(secs: i64) -> Self {
        Self(secs.saturating_mul(Self::MICROS_PER_SEC))
    }

    /// Subtracts `other` from this instant in signed microseconds.
    pub const fn checked_diff_micros(self, other: Self) -> Option<i128> {
        Some((self.0 as i128) - (other.0 as i128))
    }

    /// Parse an ISO-8601 / RFC-3339 timestamp (`YYYY-MM-DDTHH:MM:SS[.ffffff][Z|±HH:MM]`)
    /// into UTC epoch microseconds. Naive timestamps without offset are treated as UTC
    /// to match Python's `claim_codec._as_utc`.
    pub fn parse_iso8601(raw: &str) -> Result<Self, &'static str> {
        let s = raw.trim();
        let b = s.as_bytes();
        if b.len() < 19 {
            return Err("timestamp too short");
        }
        let year = parse_u32_digits(&b[0..4])? as i64;
        if b[4] != b'-' {
            return Err("expected '-' after year");
        }
        let month = parse_u32_digits(&b[5..7])?;
        if b[7] != b'-' {
            return Err("expected '-' after month");
        }
        let day = parse_u32_digits(&b[8..10])?;
        if b[10] != b'T' && b[10] != b't' && b[10] != b' ' {
            return Err("expected date/time separator");
        }
        let hour = parse_u32_digits(&b[11..13])?;
        if b[13] != b':' {
            return Err("expected ':' after hour");
        }
        let minute = parse_u32_digits(&b[14..16])?;
        if b[16] != b':' {
            return Err("expected ':' after minute");
        }
        let second = parse_u32_digits(&b[17..19])?;

        if !(1..=12).contains(&month) {
            return Err("month out of range");
        }
        let max_day = days_in_month(year, month);
        if day < 1 || day > max_day {
            return Err("day out of range");
        }
        if hour > 23 || minute > 59 || second > 59 {
            return Err("time component out of range");
        }

        let mut idx = 19usize;
        let mut micros: i64 = 0;
        if idx < b.len() && b[idx] == b'.' {
            idx += 1;
            let frac_start = idx;
            let mut scale: i64 = 100_000;
            while idx < b.len() && b[idx].is_ascii_digit() {
                if scale > 0 {
                    micros += ((b[idx] - b'0') as i64) * scale;
                    scale /= 10;
                }
                idx += 1;
            }
            if idx == frac_start {
                return Err("empty fractional seconds");
            }
        }

        let offset_secs: i64 = if idx == b.len() {
            0
        } else if b[idx] == b'Z' || b[idx] == b'z' {
            idx += 1;
            if idx != b.len() {
                return Err("trailing characters after Z");
            }
            0
        } else if b[idx] == b'+' || b[idx] == b'-' {
            let sign: i64 = if b[idx] == b'+' { 1 } else { -1 };
            idx += 1;
            if b.len() - idx != 5 || b[idx + 2] != b':' {
                return Err("invalid timezone offset");
            }
            let oh = parse_u32_digits(&b[idx..idx + 2])? as i64;
            let om = parse_u32_digits(&b[idx + 3..idx + 5])? as i64;
            if oh > 23 || om > 59 {
                return Err("timezone offset out of range");
            }
            sign * (oh * 3600 + om * 60)
        } else {
            return Err("unexpected timezone suffix");
        };

        let days = days_from_civil(year, month as i64, day as i64);
        let secs = days
            .checked_mul(86_400)
            .and_then(|d| {
                d.checked_add((hour as i64) * 3600 + (minute as i64) * 60 + (second as i64))
            })
            .and_then(|s| s.checked_sub(offset_secs))
            .ok_or("timestamp overflow")?;
        let total_micros = secs
            .checked_mul(Self::MICROS_PER_SEC)
            .and_then(|m| m.checked_add(micros))
            .ok_or("timestamp microsecond overflow")?;
        Ok(Self(total_micros))
    }

    /// Format as canonical UTC ISO-8601 (`YYYY-MM-DDTHH:MM:SS[.ffffff]+00:00`).
    pub fn to_iso8601(self) -> String {
        let total_secs = self.0.div_euclid(Self::MICROS_PER_SEC);
        let rem_micros = self.0.rem_euclid(Self::MICROS_PER_SEC);
        let days = total_secs.div_euclid(86_400);
        let sod = total_secs.rem_euclid(86_400);
        let hour = sod / 3600;
        let minute = (sod % 3600) / 60;
        let second = sod % 60;
        let (year, month, day) = civil_from_days(days);
        if rem_micros == 0 {
            format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}+00:00")
        } else {
            format!(
                "{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}.{rem_micros:06}+00:00"
            )
        }
    }
}

fn parse_u32_digits(bytes: &[u8]) -> Result<u32, &'static str> {
    let mut acc: u32 = 0;
    for &c in bytes {
        if !c.is_ascii_digit() {
            return Err("non-digit in timestamp");
        }
        acc = acc * 10 + (c - b'0') as u32;
    }
    Ok(acc)
}

const fn is_leap_year(year: i64) -> bool {
    (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
}

const fn days_in_month(year: i64, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(year) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

/// Howard Hinnant's civil-to-days algorithm (days since 1970-01-01).
const fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let m_adj = if month > 2 { month - 3 } else { month + 9 };
    let doy = (153 * m_adj + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// Inverse of `days_from_civil`.
const fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    (year, m as u32, d as u32)
}

/// Reason a claim cannot enter or leave its validity interval.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum ClaimLifecycleError {
    /// The assertion lacks an incarnation ID.
    #[error("claim incarnation identity is required")]
    MissingRecordId,
    /// A predecessor has a blank ID.
    #[error("invalid predecessor incarnation identity")]
    EmptyPredecessorId,
    /// The same predecessor appears twice.
    #[error("duplicate predecessor incarnation identity: {0}")]
    DuplicatePredecessor(String),
    /// An incarnation cannot replace itself.
    #[error("assertion cannot supersede itself: {0}")]
    SelfSupersession(String),
    /// The end must follow the start.
    #[error("resolved interval must have positive duration")]
    NonPositiveDuration,
    /// The proposed interval starts outside the assertion instant.
    #[error("new incarnation must start at its assertion time")]
    NewIncarnationStartMismatch,
    /// Use an explicit correction to edit a closed interval.
    #[error("changing a closed interval requires explicit correction")]
    AlreadyClosedRequiresCorrection,
    /// The proposed closure is at or before the start.
    #[error("closure must be after the incarnation start")]
    ClosureBeforeStart,
    /// Two incarnations of one claim overlap.
    #[error("overlapping logical claim history for scope")]
    OverlappingLogicalHistory,
    /// One source supplies competing values for a singleton.
    #[error("overlapping same-source singleton history")]
    OverlappingSingletonHistory,
    /// Retirement requires a separate operation.
    #[error("assertion cannot retire a claim incarnation")]
    CannotRetireInAssertion,
    /// The saved resolution expects a different number of matching rows.
    #[error("frozen incarnation is missing, duplicated, or already exists")]
    FrozenIncarnationMismatch,
    /// The saved resolution belongs to a different scope.
    #[error("frozen incarnation does not match assertion scope")]
    FrozenScopeMismatch,
    /// The interval changed after validation.
    #[error("frozen incarnation lifecycle changed")]
    FrozenLifecycleChanged,
    /// The predecessor no longer identifies exactly one row.
    #[error("frozen predecessor is missing or ambiguous: {0}")]
    FrozenPredecessorMissing(String),
    /// The predecessor belongs to another singleton scope.
    #[error("frozen predecessor does not match singleton scope: {0}")]
    FrozenPredecessorInvalid(String),
    /// The resolved interval intersects another incarnation.
    #[error("frozen assertion overlaps another logical incarnation")]
    FrozenOverlap,
    /// The predecessor list changed after validation.
    #[error("frozen singleton predecessor set is incomplete or changed")]
    FrozenSingletonSetMismatch,
    /// More than one incarnation matches.
    #[error("ambiguous claim incarnation")]
    AmbiguousIncarnation,
    /// Use a correction to change a closed period.
    #[error("assertion overlaps closed history; explicit correction required")]
    OverlapsClosedHistory,
    /// The assertion predates an existing incarnation.
    #[error("assertion precedes existing incarnation; explicit correction required")]
    PrecedesExistingIncarnation,
    /// A singleton already has a simultaneous or later value.
    #[error("singleton assertion overlaps a simultaneous or future claim")]
    SingletonSimultaneousOrFuture,
    /// Use a correction to replace the assertion content.
    #[error("changing claim {0} requires explicit correction")]
    ContentChangeRequiresCorrection(&'static str),
}

/// Half-open temporal validity interval `[valid_at, min(invalid_at, valid_until))`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClaimInterval {
    /// Inclusive start of validity.
    pub valid_at: Option<UtcMicros>,
    /// Time the assertion was invalidated.
    pub invalid_at: Option<UtcMicros>,
    /// Scheduled end of validity.
    pub valid_until: Option<UtcMicros>,
}

impl ClaimInterval {
    /// Earliest explicit closing bound, if any.
    pub const fn end(self) -> Option<UtcMicros> {
        match (self.invalid_at, self.valid_until) {
            (Some(a), Some(b)) => {
                if a.0 <= b.0 {
                    Some(a)
                } else {
                    Some(b)
                }
            }
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    }

    /// CLM-1: When `valid_at` is present, every present bound must be strictly after it.
    pub const fn validate(self) -> Result<(), ClaimLifecycleError> {
        if let Some(start) = self.valid_at {
            if let Some(inv) = self.invalid_at {
                if inv.0 <= start.0 {
                    return Err(ClaimLifecycleError::NonPositiveDuration);
                }
            }
            if let Some(until) = self.valid_until {
                if until.0 <= start.0 {
                    return Err(ClaimLifecycleError::NonPositiveDuration);
                }
            }
        }
        Ok(())
    }

    /// CLM-3: Half-open `[start, end)` overlap test. Touching intervals do not overlap.
    pub const fn overlaps(self, other: Self) -> bool {
        let left_end = self.end();
        let right_end = other.end();

        let left_before_right = match (left_end, other.valid_at) {
            (Some(le), Some(rs)) => le.0 <= rs.0,
            _ => false,
        };
        let right_before_left = match (right_end, self.valid_at) {
            (Some(re), Some(ls)) => re.0 <= ls.0,
            _ => false,
        };
        !(left_before_right || right_before_left)
    }

    /// Whether the interval is active at timestamp `at`.
    pub const fn is_active_at(self, at: UtcMicros) -> bool {
        if let Some(start) = self.valid_at {
            if start.0 > at.0 {
                return false;
            }
        }
        if let Some(end) = self.end() {
            if end.0 <= at.0 {
                return false;
            }
        }
        true
    }
}

/// Canonical claim row shared across core lifecycle checks, storage traits, and ranker.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClaimRow {
    /// Unique ID for this period of the claim.
    pub record_id: String,
    /// Logical identity shared across incarnations.
    pub claim_key: String,
    /// Pot that owns the assertion.
    pub pot_id: String,
    /// Graph partition for this assertion.
    pub subgraph: Option<String>,
    /// Entity the assertion describes.
    pub subject_key: String,
    /// Relationship or property asserted.
    pub predicate: String,
    /// Target entity for a relationship.
    pub object_key: String,
    /// Deployment context, when scoped.
    pub environment: Option<String>,
    /// Originating system.
    pub source_system: Option<String>,
    /// Reference within that system.
    pub source_ref: Option<String>,
    /// Text used to retrieve the assertion.
    pub fact: Option<String>,
    /// Additional explanation of the assertion.
    pub description: Option<String>,
    /// How the assertion became known.
    pub truth: Option<TruthClass>,
    /// How directly the evidence supports the assertion.
    pub evidence_strength: EvidenceStrength,
    /// Estimated certainty of the assertion.
    pub confidence: Option<f64>,
    /// Write that produced this row.
    pub mutation_id: Option<String>,
    /// Period during which the fact holds.
    pub interval: ClaimInterval,
    /// Time the source reported the fact.
    pub observed_at: Option<UtcMicros>,
    /// Whether normal reads should omit the row.
    pub retired: bool,
    /// References that support the assertion.
    pub source_refs: Vec<String>,
    /// Supporting records and their provenance.
    pub evidence: Vec<serde_json::Value>,
    /// Vector representation of the fact text.
    pub fact_embedding: Option<Vec<f32>>,
    /// Additional attributes, including provenance.
    pub properties: BTreeMap<String, serde_json::Value>,
}

/// Normalized scope tuple grouping incarnations of a logical claim or same-source singleton.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ClaimScope {
    /// Owning pot.
    pub pot_id: String,
    /// Graph partition used to compare claims.
    pub subgraph: Option<String>,
    /// Entity whose values compete.
    pub subject_key: String,
    /// Property whose values compete.
    pub predicate: String,
    /// Deployment context for comparison.
    pub environment: Option<String>,
    /// System that identifies the source.
    pub source_system: Option<String>,
    /// Identity within the source system.
    pub source_ref: Option<String>,
}

fn scope_value(value: Option<&str>, lower: bool) -> Option<String> {
    let trimmed = value?.trim();
    if trimmed.is_empty() {
        return None;
    }
    if lower {
        Some(trimmed.to_ascii_lowercase())
    } else {
        Some(trimmed.to_string())
    }
}

impl ClaimRow {
    /// Returns the dimensions used to compare competing claims.
    pub fn scope(&self) -> ClaimScope {
        ClaimScope {
            pot_id: self.pot_id.clone(),
            subgraph: scope_value(self.subgraph.as_deref(), true),
            subject_key: self.subject_key.clone(),
            predicate: self.predicate.clone(),
            environment: scope_value(self.environment.as_deref(), true),
            source_system: scope_value(self.source_system.as_deref(), false),
            source_ref: scope_value(self.source_ref.as_deref(), false),
        }
    }

    /// Checks the stable identity flag and both source identifiers.
    pub fn has_stable_source(&self) -> bool {
        self.properties
            .get("source_identity_stable")
            .and_then(serde_json::Value::as_bool)
            == Some(true)
            && scope_value(self.source_system.as_deref(), false).is_some()
            && scope_value(self.source_ref.as_deref(), false).is_some()
    }

    /// Compares scope and object, requiring equal claim keys when both are present.
    pub fn same_logical_claim(&self, other: &Self) -> bool {
        self.scope() == other.scope()
            && self.object_key == other.object_key
            && (self.claim_key.is_empty()
                || other.claim_key.is_empty()
                || self.claim_key == other.claim_key)
    }
}

/// Frozen physical write resolution selected once during preparation and verified
/// verbatim at commit time.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClaimWriteResolution {
    /// Incarnation selected for the write.
    pub record_id: String,
    /// Whether to reuse a stored incarnation.
    pub existing: bool,
    /// Time at which the assertion takes effect.
    pub effective_at: UtcMicros,
    /// Validity fixed during planning.
    pub interval: ClaimInterval,
    /// Predecessors to close at the effective time.
    pub superseded_record_ids: Vec<String>,
    /// Whether the write requires metadata review.
    pub metadata_review: bool,
}

impl ClaimWriteResolution {
    /// CLM-1 + CLM-2 constructor enforcing all resolution invariants.
    pub fn new(
        record_id: String,
        existing: bool,
        effective_at: UtcMicros,
        interval: ClaimInterval,
        superseded_record_ids: Vec<String>,
        metadata_review: bool,
    ) -> Result<Self, ClaimLifecycleError> {
        if record_id.is_empty() {
            return Err(ClaimLifecycleError::MissingRecordId);
        }
        let mut seen = BTreeSet::new();
        for pred in &superseded_record_ids {
            if pred.is_empty() {
                return Err(ClaimLifecycleError::EmptyPredecessorId);
            }
            if pred == &record_id {
                return Err(ClaimLifecycleError::SelfSupersession(record_id));
            }
            if !seen.insert(pred.as_str()) {
                return Err(ClaimLifecycleError::DuplicatePredecessor(pred.clone()));
            }
        }
        interval.validate()?;
        if !existing && interval.valid_at != Some(effective_at) {
            return Err(ClaimLifecycleError::NewIncarnationStartMismatch);
        }
        Ok(Self {
            record_id,
            existing,
            effective_at,
            interval,
            superseded_record_ids,
            metadata_review,
        })
    }
}

/// CLM-4: Pure soft closure shared by ordinary and journal mutations; never erases history.
pub fn close_claim_at(
    row: &ClaimRow,
    point: UtcMicros,
    anchor: UtcMicros,
) -> Result<ClaimRow, ClaimLifecycleError> {
    let end = row.interval.end();
    if row.retired || end.is_some_and(|e| e <= point) {
        return Ok(row.clone());
    }
    if end.is_some_and(|e| e <= anchor) {
        return Err(ClaimLifecycleError::AlreadyClosedRequiresCorrection);
    }
    if row.interval.valid_at.is_some_and(|start| point <= start) {
        return Err(ClaimLifecycleError::ClosureBeforeStart);
    }
    let mut closed = row.clone();
    closed.interval.invalid_at = Some(point);
    debug_assert!(closed.interval.validate().is_ok());
    Ok(closed)
}

/// Pure interval-level helper for CLM-4, enabling direct Kani proof over arbitrary timestamps.
pub fn close_interval_at(
    interval: ClaimInterval,
    retired: bool,
    point: UtcMicros,
    anchor: UtcMicros,
) -> Result<ClaimInterval, ClaimLifecycleError> {
    let end = interval.end();
    if retired || end.is_some_and(|e| e <= point) {
        return Ok(interval);
    }
    if end.is_some_and(|e| e <= anchor) {
        return Err(ClaimLifecycleError::AlreadyClosedRequiresCorrection);
    }
    if interval.valid_at.is_some_and(|start| point <= start) {
        return Err(ClaimLifecycleError::ClosureBeforeStart);
    }
    Ok(ClaimInterval {
        valid_at: interval.valid_at,
        invalid_at: Some(point),
        valid_until: interval.valid_until,
    })
}

/// Orders claims that are otherwise equal, the same on every store.
pub fn tie_order(a: &ClaimRow, b: &ClaimRow) -> Ordering {
    fn key(claim: &ClaimRow) -> [&str; 5] {
        [
            &claim.claim_key,
            &claim.predicate,
            &claim.subject_key,
            &claim.object_key,
            &claim.record_id,
        ]
        .map(String::as_str)
    }
    key(a).cmp(&key(b))
}

/// The claim that started last comes first, and one without a start last.
pub fn newest_first(a: &ClaimRow, b: &ClaimRow) -> Ordering {
    let start = |claim: &ClaimRow| claim.interval.valid_at;
    start(b).cmp(&start(a)).then_with(|| tie_order(a, b))
}

/// Two active, different-object values of one same-source singleton at once.
pub fn singleton_overlap(left: &ClaimRow, right: &ClaimRow) -> bool {
    !left.retired
        && !right.retired
        && left.object_key != right.object_key
        && left.scope() == right.scope()
        && left.has_stable_source()
        && right.has_stable_source()
        && left.interval.overlaps(right.interval)
}

/// CLM-5: Validate non-overlapping logical claim history and same-source singleton history.
pub fn validate_incarnation_history(
    rows: &[ClaimRow],
    singleton_predicates: &BTreeSet<String>,
) -> Result<(), ClaimLifecycleError> {
    let mut groups: BTreeMap<ClaimScope, Vec<&ClaimRow>> = BTreeMap::new();
    for row in rows {
        row.interval.validate()?;
        let peers = groups.entry(row.scope()).or_default();
        for &peer in peers.iter() {
            if row.same_logical_claim(peer) && row.interval.overlaps(peer.interval) {
                return Err(ClaimLifecycleError::OverlappingLogicalHistory);
            }
            if singleton_predicates.contains(&row.predicate)
                && (row.evidence_strength == EvidenceStrength::Deterministic
                    || peer.evidence_strength == EvidenceStrength::Deterministic)
                && singleton_overlap(row, peer)
            {
                return Err(ClaimLifecycleError::OverlappingSingletonHistory);
            }
        }
        peers.push(row);
    }
    Ok(())
}

/// Default singleton predicate names from the ontology (`OWNED_BY`, `SECTION_OF`).
pub fn default_singleton_predicates() -> BTreeSet<String> {
    EdgeType::ALL
        .iter()
        .filter(|e| e.spec().singleton)
        .map(|e| e.spec().name.to_string())
        .collect()
}

/// Apply a resolved claim write to an in-memory row set identically during
/// preparation and storage execution.
pub fn apply_claim_to_rows(
    rows: &[ClaimRow],
    resolved: &ClaimRow,
    resolution: &ClaimWriteResolution,
) -> Vec<ClaimRow> {
    let superseded: BTreeSet<&str> = resolution
        .superseded_record_ids
        .iter()
        .map(String::as_str)
        .collect();
    let mut out = Vec::with_capacity(rows.len() + 1);
    for prev in rows {
        if prev.pot_id == resolved.pot_id && prev.record_id == resolution.record_id {
            continue;
        }
        if prev.pot_id == resolved.pot_id && superseded.contains(prev.record_id.as_str()) {
            let mut closed = prev.clone();
            closed.interval.invalid_at = Some(resolution.effective_at);
            closed.properties.insert(
                "superseded_by_object".to_string(),
                serde_json::Value::String(resolved.object_key.clone()),
            );
            closed.properties.insert(
                "supersession_reason".to_string(),
                serde_json::Value::String("singleton_predicate".to_string()),
            );
            if let Some(mid) = &resolved.mutation_id {
                closed.properties.insert(
                    "last_mutation_id".to_string(),
                    serde_json::Value::String(mid.clone()),
                );
            }
            out.push(closed);
        } else {
            out.push(prev.clone());
        }
    }
    out.push(resolved.clone());
    out
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use proptest::prelude::*;

    pub(crate) fn sample_row(
        record_id: &str,
        object_key: &str,
        start: i64,
        end: Option<i64>,
    ) -> ClaimRow {
        let mut props = BTreeMap::new();
        props.insert(
            "source_identity_stable".to_string(),
            serde_json::Value::Bool(true),
        );
        ClaimRow {
            record_id: record_id.to_string(),
            claim_key: format!("claim:pot:s:service:a:OWNED_BY:{object_key}:src"),
            pot_id: "pot-1".to_string(),
            subgraph: Some("code_topology".to_string()),
            subject_key: "service:a".to_string(),
            predicate: "OWNED_BY".to_string(),
            object_key: object_key.to_string(),
            environment: None,
            source_system: Some("github".to_string()),
            source_ref: Some("CODEOWNERS".to_string()),
            fact: Some("service:a owned by team".to_string()),
            description: None,
            truth: Some(TruthClass::AuthoritativeFact),
            evidence_strength: EvidenceStrength::Deterministic,
            confidence: Some(1.0),
            mutation_id: Some("m1".to_string()),
            interval: ClaimInterval {
                valid_at: Some(UtcMicros(start)),
                invalid_at: end.map(UtcMicros),
                valid_until: None,
            },
            observed_at: Some(UtcMicros(start)),
            retired: false,
            source_refs: vec!["CODEOWNERS".to_string()],
            evidence: vec![],
            fact_embedding: None,
            properties: props,
        }
    }

    #[test]
    fn touching_intervals_do_not_overlap() {
        let a = ClaimInterval {
            valid_at: Some(UtcMicros(100)),
            invalid_at: Some(UtcMicros(200)),
            valid_until: None,
        };
        let b = ClaimInterval {
            valid_at: Some(UtcMicros(200)),
            invalid_at: Some(UtcMicros(300)),
            valid_until: None,
        };
        assert!(!a.overlaps(b));
        assert!(!b.overlaps(a));
    }

    #[test]
    fn resolution_rejects_self_and_duplicate_predecessors() {
        let interval = ClaimInterval {
            valid_at: Some(UtcMicros(100)),
            invalid_at: None,
            valid_until: None,
        };
        assert!(matches!(
            ClaimWriteResolution::new(
                "r1".into(),
                false,
                UtcMicros(100),
                interval,
                vec!["r1".into()],
                false
            ),
            Err(ClaimLifecycleError::SelfSupersession(_))
        ));
        assert!(matches!(
            ClaimWriteResolution::new(
                "r2".into(),
                false,
                UtcMicros(100),
                interval,
                vec!["r1".into(), "r1".into()],
                false
            ),
            Err(ClaimLifecycleError::DuplicatePredecessor(_))
        ));
        assert!(matches!(
            ClaimWriteResolution::new("r2".into(), false, UtcMicros(200), interval, vec![], false),
            Err(ClaimLifecycleError::NewIncarnationStartMismatch)
        ));
    }

    #[test]
    fn history_rejects_overlapping_logical_and_singleton_claims() {
        let singletons = default_singleton_predicates();
        let r1 = sample_row("r1", "team:a", 100, Some(300));
        let r2 = sample_row("r2", "team:a", 250, Some(400));
        assert!(matches!(
            validate_incarnation_history(&[r1.clone(), r2], &singletons),
            Err(ClaimLifecycleError::OverlappingLogicalHistory)
        ));

        let r3 = sample_row("r3", "team:b", 250, Some(400));
        assert!(matches!(
            validate_incarnation_history(&[r1.clone(), r3], &singletons),
            Err(ClaimLifecycleError::OverlappingSingletonHistory)
        ));

        let r4 = sample_row("r4", "team:b", 300, Some(500));
        assert!(validate_incarnation_history(&[r1, r4], &singletons).is_ok());
    }

    #[test]
    fn close_claim_at_respects_boundaries() {
        let row = sample_row("r1", "team:a", 100, None);
        assert!(matches!(
            close_claim_at(&row, UtcMicros(100), UtcMicros(50)),
            Err(ClaimLifecycleError::ClosureBeforeStart)
        ));
        let closed = close_claim_at(&row, UtcMicros(200), UtcMicros(150)).unwrap();
        assert_eq!(closed.interval.invalid_at, Some(UtcMicros(200)));
        // Idempotent when closing at same or later point
        let again = close_claim_at(&closed, UtcMicros(250), UtcMicros(150)).unwrap();
        assert_eq!(again.interval.invalid_at, Some(UtcMicros(200)));
        // Refuses moving already-closed interval before anchor
        assert!(matches!(
            close_claim_at(&closed, UtcMicros(180), UtcMicros(250)),
            Err(ClaimLifecycleError::AlreadyClosedRequiresCorrection)
        ));
    }

    proptest! {
        #[test]
        fn prop_overlap_symmetric(
            a_start in prop::option::of(-10_000i64..10_000),
            a_inv in prop::option::of(-10_000i64..10_000),
            a_until in prop::option::of(-10_000i64..10_000),
            b_start in prop::option::of(-10_000i64..10_000),
            b_inv in prop::option::of(-10_000i64..10_000),
            b_until in prop::option::of(-10_000i64..10_000),
        ) {
            let a = ClaimInterval {
                valid_at: a_start.map(UtcMicros),
                invalid_at: a_inv.map(UtcMicros),
                valid_until: a_until.map(UtcMicros),
            };
            let b = ClaimInterval {
                valid_at: b_start.map(UtcMicros),
                invalid_at: b_inv.map(UtcMicros),
                valid_until: b_until.map(UtcMicros),
            };
            prop_assert_eq!(a.overlaps(b), b.overlaps(a));
        }
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    fn any_opt_micros() -> Option<UtcMicros> {
        if kani::any() {
            Some(UtcMicros(kani::any()))
        } else {
            None
        }
    }

    fn any_interval() -> ClaimInterval {
        ClaimInterval {
            valid_at: any_opt_micros(),
            invalid_at: any_opt_micros(),
            valid_until: any_opt_micros(),
        }
    }

    #[kani::proof]
    fn prove_clm1_valid_interval_end_strictly_after_start() {
        let interval = any_interval();
        if interval.validate().is_ok() {
            if let (Some(start), Some(end)) = (interval.valid_at, interval.end()) {
                assert!(end.0 > start.0);
            }
        }
    }

    #[kani::proof]
    fn prove_clm3_overlap_symmetric_and_half_open() {
        let a = any_interval();
        let b = any_interval();
        assert_eq!(a.overlaps(b), b.overlaps(a));

        // Half-open touching intervals never overlap.
        let t1: i64 = kani::any();
        let t2: i64 = kani::any();
        let t3: i64 = kani::any();
        kani::assume(t1 < t2 && t2 < t3);
        let left = ClaimInterval {
            valid_at: Some(UtcMicros(t1)),
            invalid_at: Some(UtcMicros(t2)),
            valid_until: None,
        };
        let right = ClaimInterval {
            valid_at: Some(UtcMicros(t2)),
            invalid_at: Some(UtcMicros(t3)),
            valid_until: None,
        };
        assert!(!left.overlaps(right));
        assert!(!right.overlaps(left));
    }

    #[kani::proof]
    fn prove_clm4_close_interval_preserves_validity_and_is_idempotent() {
        let interval = any_interval();
        kani::assume(interval.validate().is_ok());
        let retired: bool = kani::any();
        let point = UtcMicros(kani::any());
        let anchor = UtcMicros(kani::any());

        if let Ok(closed) = close_interval_at(interval, retired, point, anchor) {
            assert!(closed.validate().is_ok());
            assert!(closed.valid_at == interval.valid_at);
            // Closing again at the same point is idempotent.
            match close_interval_at(closed, retired, point, anchor) {
                Ok(second) => {
                    assert!(second == closed);
                }
                Err(_) => unreachable!(),
            }
        }
    }
}
