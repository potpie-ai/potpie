//! The binary records of stored claims and entities (`ROW-1` to `ROW-3` in
//! `spec/rust-port/core-invariants.md`).
//!
//! A stored value starts with a tag byte. `{` is a row that a build before
//! home format 5 wrote as JSON, so rows of both kinds can share a table. Only
//! records are written.
//!
//! Two things make a record smaller than the JSON of its row:
//!
//! - A claim's `properties` repeat most of its fields, because `claim_row`
//!   copies the whole property map of the written edge and also lifts fields
//!   out of it. A property that says exactly what a field says is left out,
//!   and a bit in the mask says so. A read puts it back from the field.
//!   Whatever does not match a field exactly stays in the record as it is, so
//!   every row reads back as it was written.
//! - Fields are written in a fixed order without their names, times as
//!   integers and the two enums as codes. A predicate, a subgraph and the name
//!   of a property are one byte if they are in a list of well-known ones, and
//!   are written out if they are not.
//!
//! The lists ([`TRUTHS`], [`STRENGTHS`], [`LABELS`], [`MIRRORS`],
//! [`PREDICATES`], [`SUBGRAPHS`], [`NAMES`], [`VALUES`]) and what a read
//! rebuilds ([`iso`], the names of the enums, the start of a claim key) are
//! part of the stored format. They never change for a tag that is in use. A
//! list only grows at its end.

use std::borrow::Cow;
use std::collections::BTreeMap;

use potpie_core::claims::{ClaimInterval, ClaimRow, UtcMicros};
use potpie_core::ontology::{EntityLabel, EvidenceStrength, TruthClass};
use potpie_store::{ClaimFacts, EntityKey, GraphEntity, StoreError};
use serde::Deserialize;
use serde_json::{Map, Number, Value};

/// The first byte of a row that an older build wrote as JSON.
const TAG_JSON: u8 = b'{';
/// The first byte of the record of a claim.
const TAG_CLAIM: u8 = 0x02;
/// The first byte of the record of an entity.
const TAG_ENTITY: u8 = 0x03;

fn corrupt(what: &str) -> StoreError {
    StoreError::Internal(format!("corrupt row: {what}"))
}

// ---------------------------------------------------------------------------
// Exact comparison and rendering
// ---------------------------------------------------------------------------

/// Whether two values serialize to the same JSON. `==` is weaker: it takes
/// `0.0` for `-0.0`, and with `preserve_order` it ignores the order of keys.
fn same(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Null, Value::Null) => true,
        (Value::Bool(a), Value::Bool(b)) => a == b,
        (Value::Number(a), Value::Number(b)) => same_number(a, b),
        (Value::String(a), Value::String(b)) => a == b,
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same(a, b))
        }
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len()
                && a.iter()
                    .zip(b)
                    .all(|((ka, va), (kb, vb))| ka == kb && same(va, vb))
        }
        _ => false,
    }
}

fn same_number(a: &Number, b: &Number) -> bool {
    match (a.as_u64(), b.as_u64()) {
        (Some(a), Some(b)) => return a == b,
        (None, None) => {}
        _ => return false,
    }
    match (a.as_i64(), b.as_i64()) {
        (Some(a), Some(b)) => return a == b,
        (None, None) => {}
        _ => return false,
    }
    match (a.as_f64(), b.as_f64()) {
        (Some(a), Some(b)) => a.to_bits() == b.to_bits(),
        _ => false,
    }
}

/// The text of a time, without memory of its own.
#[derive(Clone, Copy)]
struct IsoText {
    text: [u8; 40],
    len: usize,
}

impl IsoText {
    fn as_str(&self) -> &str {
        // Only ASCII is ever written here.
        std::str::from_utf8(&self.text[..self.len]).unwrap_or_default()
    }
}

/// `UtcMicros::to_iso8601` without the formatting machinery, for the years
/// that have four digits. A read makes one for most properties with a time.
fn iso(time: UtcMicros) -> IsoText {
    const SEC: i64 = 1_000_000;
    let secs = time.0.div_euclid(SEC);
    let micros = time.0.rem_euclid(SEC);
    let days = secs.div_euclid(86_400);
    let sod = secs.rem_euclid(86_400);
    // The same steps as `civil_from_days` in `potpie_core::claims`.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    let mut text = [0u8; 40];
    if !(0..=9999).contains(&year) {
        // No time of an i64 takes more than 35 bytes.
        let long = time.to_iso8601();
        let len = long.len().min(text.len());
        text[..len].copy_from_slice(&long.as_bytes()[..len]);
        return IsoText { text, len };
    }
    let mut two = |at: usize, value: i64| {
        text[at] = b'0' + (value / 10) as u8;
        text[at + 1] = b'0' + (value % 10) as u8;
    };
    two(0, year / 100);
    two(2, year % 100);
    two(5, month);
    two(8, day);
    two(11, sod / 3600);
    two(14, sod % 3600 / 60);
    two(17, sod % 60);
    text[4] = b'-';
    text[7] = b'-';
    text[10] = b'T';
    text[13] = b':';
    text[16] = b':';
    let mut len = 19;
    if micros != 0 {
        text[19] = b'.';
        let mut left = micros;
        for at in (20..26).rev() {
            text[at] = b'0' + (left % 10) as u8;
            left /= 10;
        }
        len = 26;
    }
    text[len..len + 6].copy_from_slice(b"+00:00");
    IsoText { text, len: len + 6 }
}

/// The stored code of each truth class, by its place. Append only.
const TRUTHS: [TruthClass; 7] = [
    TruthClass::AuthoritativeFact,
    TruthClass::SourceObservation,
    TruthClass::AgentClaim,
    TruthClass::UserDecision,
    TruthClass::Preference,
    TruthClass::TimelineEvent,
    TruthClass::QualityFinding,
];

/// The stored code of each evidence strength, by its place. Append only.
const STRENGTHS: [EvidenceStrength; 5] = [
    EvidenceStrength::Speculative,
    EvidenceStrength::Inferred,
    EvidenceStrength::Stated,
    EvidenceStrength::Attested,
    EvidenceStrength::Deterministic,
];

/// The place of `value` in the list of its stored codes. A value that is not in
/// it would read back as another one or not at all, so it is not written.
fn code_of<T: PartialEq + std::fmt::Debug>(table: &[T], value: &T) -> Result<u8, StoreError> {
    let code = table.iter().position(|one| one == value);
    let code = code.and_then(|code| u8::try_from(code).ok());
    code.ok_or_else(|| StoreError::Internal(format!("{value:?} has no stored code")))
}

// ---------------------------------------------------------------------------
// The properties that repeat a field
// ---------------------------------------------------------------------------

/// The properties that can repeat a field, in the order of their names. The
/// place of each is its bit in the mask of a row. Append only: a name that comes
/// later also needs its place in the order of [`properties_of`].
const MIRRORS: [&str; 20] = [
    "claim_key",
    "confidence",
    "description",
    "environment",
    "evidence",
    "evidence_strength",
    "fact",
    "identity_key",
    "invalid_at",
    "observed_at",
    "occurred_at",
    "source_ref",
    "source_refs",
    "source_system",
    "subgraph",
    "truth",
    "valid_at",
    "valid_from",
    "valid_until",
    // The same name as bit 7: subject, predicate, object and environment.
    "identity_key",
];
/// The bit of an identity key without the environment.
const IDENTITY: usize = 7;
/// The bit of one with it, which is also how many names are in order.
const IDENTITY_WITH_ENVIRONMENT: usize = 19;

fn mirror_index(name: &str) -> Option<usize> {
    MIRRORS[..IDENTITY_WITH_ENVIRONMENT]
        .binary_search(&name)
        .ok()
}

fn is_text(value: &Value, field: Option<&str>) -> bool {
    matches!((value, field), (Value::String(text), Some(field)) if text == field)
}

/// Whether the property at `index` of [`MIRRORS`] with `value` says exactly
/// what the fields of `row` say. `times` keeps what was rendered before.
fn repeats(row: &ClaimRow, index: usize, value: &Value, times: &mut Times) -> bool {
    let interval = row.interval;
    match index {
        0 => is_text(value, Some(&row.claim_key)),
        1 => match (value, row.confidence) {
            (Value::Number(number), Some(confidence)) => {
                number.as_u64().is_none()
                    && number.as_i64().is_none()
                    && number
                        .as_f64()
                        .is_some_and(|one| one.to_bits() == confidence.to_bits())
            }
            _ => false,
        },
        2 => is_text(value, row.description.as_deref()),
        3 => is_text(value, row.environment.as_deref()),
        4 => match value {
            Value::Array(list) => {
                let evidence = &row.evidence;
                list.len() == evidence.len() && list.iter().zip(evidence).all(|(a, b)| same(a, b))
            }
            _ => false,
        },
        5 => is_text(value, Some(row.evidence_strength.as_str())),
        6 => is_text(value, row.fact.as_deref()),
        IDENTITY | IDENTITY_WITH_ENVIRONMENT => match value {
            Value::Array(list) => {
                let environment = row
                    .environment
                    .as_deref()
                    .filter(|_| index == IDENTITY_WITH_ENVIRONMENT);
                let parts = [&row.subject_key, &row.predicate, &row.object_key];
                let parts = parts
                    .map(|part| Some(part.as_str()))
                    .into_iter()
                    .chain((index != IDENTITY).then_some(environment));
                list.len() == 3 + usize::from(index != IDENTITY)
                    && list.iter().zip(parts).all(|(one, part)| is_text(one, part))
            }
            _ => false,
        },
        8 => times.is(value, interval.invalid_at),
        9 => times.is(value, row.observed_at),
        10 | 16 | 17 => times.is(value, interval.valid_at),
        11 => is_text(value, row.source_ref.as_deref()),
        12 => match value {
            Value::Array(list) => {
                let refs = &row.source_refs;
                list.len() == refs.len()
                    && list
                        .iter()
                        .zip(refs)
                        .all(|(one, text)| is_text(one, Some(text)))
            }
            _ => false,
        },
        13 => is_text(value, row.source_system.as_deref()),
        14 => is_text(value, row.subgraph.as_deref()),
        15 => is_text(value, row.truth.map(TruthClass::as_str)),
        18 => times.is(value, interval.valid_until),
        _ => false,
    }
}

/// The value of the property at `index` that the fields of `row` imply.
fn rebuilt(row: &ClaimRow, index: usize, times: &mut Times) -> Value {
    let text = |field: Option<&str>| Value::String(field.unwrap_or_default().to_owned());
    let interval = row.interval;
    match index {
        0 => text(Some(&row.claim_key)),
        1 => row
            .confidence
            .and_then(Number::from_f64)
            .map_or(Value::Null, Value::Number),
        2 => text(row.description.as_deref()),
        3 => text(row.environment.as_deref()),
        4 => Value::Array(row.evidence.clone()),
        5 => text(Some(row.evidence_strength.as_str())),
        6 => text(row.fact.as_deref()),
        IDENTITY | IDENTITY_WITH_ENVIRONMENT => {
            let mut parts = vec![
                text(Some(&row.subject_key)),
                text(Some(&row.predicate)),
                text(Some(&row.object_key)),
            ];
            if index == IDENTITY_WITH_ENVIRONMENT {
                parts.push(text(row.environment.as_deref()));
            }
            Value::Array(parts)
        }
        8 => times.text(interval.invalid_at),
        9 => times.text(row.observed_at),
        10 | 16 | 17 => times.text(interval.valid_at),
        11 => text(row.source_ref.as_deref()),
        12 => Value::Array(row.source_refs.iter().map(|one| text(Some(one))).collect()),
        13 => text(row.source_system.as_deref()),
        14 => text(row.subgraph.as_deref()),
        15 => text(row.truth.map(TruthClass::as_str)),
        18 => times.text(interval.valid_until),
        _ => Value::Null,
    }
}

/// The text of the last time that was rendered. Most properties with a time
/// repeat the start of the claim.
#[derive(Default)]
struct Times(Option<(UtcMicros, IsoText)>);

impl Times {
    fn render(&mut self, time: UtcMicros) -> &str {
        if self.0.as_ref().is_none_or(|(at, _)| *at != time) {
            self.0 = Some((time, iso(time)));
        }
        self.0.as_ref().map_or("", |(_, text)| text.as_str())
    }

    fn is(&mut self, value: &Value, time: Option<UtcMicros>) -> bool {
        matches!((value, time), (Value::String(text), Some(time)) if text == self.render(time))
    }

    fn text(&mut self, time: Option<UtcMicros>) -> Value {
        Value::String(time.map_or_else(String::new, |time| self.render(time).to_owned()))
    }
}

/// The mask of the properties of `row` that repeat its fields.
fn mask_of(row: &ClaimRow) -> u32 {
    let mut times = Times::default();
    let mut mask = 0;
    for (name, value) in &row.properties {
        let Some(index) = mirror_index(name) else {
            continue;
        };
        if repeats(row, index, value, &mut times) {
            mask |= 1 << index;
        } else if index == IDENTITY && repeats(row, IDENTITY_WITH_ENVIRONMENT, value, &mut times) {
            mask |= 1 << IDENTITY_WITH_ENVIRONMENT;
        }
    }
    mask
}

/// Whether a row with `mask` stores the property `name` itself.
fn is_kept(mask: u32, name: &str) -> bool {
    match mirror_index(name) {
        Some(IDENTITY) => mask & (1 << IDENTITY | 1 << IDENTITY_WITH_ENVIRONMENT) == 0,
        Some(index) => mask & 1 << index == 0,
        None => true,
    }
}

/// The properties of a row: `kept`, and those that `mask` says its fields
/// repeat. They are made in the order of their names, which is the order in
/// which the map gives them back, so that a row is freed as it was made.
fn properties_of(
    row: &ClaimRow,
    mask: u32,
    kept: &mut Kept<'_>,
) -> Result<BTreeMap<String, Value>, StoreError> {
    if mask >> MIRRORS.len() != 0 {
        return Err(corrupt("an unknown property mask"));
    }
    let mut times = Times::default();
    let mut all = Vec::with_capacity(kept.left + mask.count_ones() as usize);
    // Bit 19 has the name of bit 7, so its place in the order is there.
    let order = (0..IDENTITY_WITH_ENVIRONMENT).flat_map(|index| match index {
        IDENTITY => [Some(IDENTITY), Some(IDENTITY_WITH_ENVIRONMENT)],
        index => [Some(index), None],
    });
    for index in order.flatten().filter(|index| mask & 1 << index != 0) {
        let name = MIRRORS[index];
        while kept.name()?.is_some_and(|key| key < name) {
            all.push(kept.take()?);
        }
        all.push((name.to_owned(), rebuilt(row, index, &mut times)));
    }
    while kept.name()?.is_some() {
        all.push(kept.take()?);
    }
    // Sorted input makes the map in one pass, with full nodes.
    Ok(BTreeMap::from_iter(all))
}

// ---------------------------------------------------------------------------
// Bytes
// ---------------------------------------------------------------------------

fn put_varint(out: &mut Vec<u8>, mut value: u64) {
    while value >= 0x80 {
        out.push(value as u8 | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}

fn put_text(out: &mut Vec<u8>, text: &str) {
    put_varint(out, text.len() as u64);
    out.extend_from_slice(text.as_bytes());
}

/// Writes `text` as its place in `known`, or else with its length. The lowest
/// bit of the first number says which of the two follows.
fn put_coded(out: &mut Vec<u8>, text: &str, known: &[&str]) {
    match known.iter().position(|one| *one == text) {
        Some(code) => put_varint(out, (code as u64) << 1 | 1),
        None => {
            put_varint(out, (text.len() as u64) << 1);
            out.extend_from_slice(text.as_bytes());
        }
    }
}

/// The predicates that a row stores as one byte: those of the ontology.
/// Append only.
const PREDICATES: [&str; 28] = [
    "DEFINED_IN",
    "DEPLOYED_TO",
    "DEPENDS_ON",
    "USES",
    "USES_ADAPTER",
    "CONFIGURES",
    "DEPLOYED_WITH",
    "EXPOSES",
    "HOSTED_ON",
    "PROVIDES",
    "IMPLEMENTED_IN",
    "OWNED_BY",
    "MEMBER_OF",
    "TOUCHED",
    "PERFORMED",
    "AUTHORED",
    "IN_PERIOD",
    "MENTIONS",
    "POLICY_APPLIES_TO",
    "REPRODUCES",
    "RESOLVED",
    "ATTEMPTED_FIX_FAILED",
    "VERIFIED",
    "DECIDED",
    "AFFECTS",
    "SECTION_OF",
    "DOCUMENTS",
    "RELATED_TO",
];

/// The subgraphs that a row stores as one byte: those that
/// `subgraph_for_predicate` names. Append only.
const SUBGRAPHS: [&str; 9] = [
    "features",
    "decisions",
    "debugging",
    "infra_topology",
    "code_topology",
    "recent_changes",
    "knowledge",
    "admin",
    "memory",
];

/// The names of properties, and of the fields of an object in one, that a row
/// stores as one byte. Append only.
const NAMES: [&str; 58] = [
    // What the engine puts on a claim beside its fields.
    "graph_contract_version",
    "ontology_version",
    "source_identity_stable",
    "created_by",
    "idempotency_key",
    "verb_class",
    "code_scope",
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
    "superseded_by_object",
    "supersession_reason",
    "last_mutation_id",
    "prov_sources",
    "prov_repositories",
    "freshness",
    "sync_status",
    // The properties that can repeat a field, for a row where one does not.
    "claim_key",
    "confidence",
    "description",
    "environment",
    "evidence",
    "evidence_strength",
    "fact",
    "identity_key",
    "invalid_at",
    "observed_at",
    "occurred_at",
    "source_ref",
    "source_refs",
    "source_system",
    "subgraph",
    "truth",
    "valid_at",
    "valid_from",
    "valid_until",
    // Fields of the objects in `evidence`, `created_by` and `code_scope`.
    "authority",
    "surface",
    "harness",
    "user",
    "approved_by",
    "repository",
    "path",
    // What an entity has.
    "name",
    "summary",
    "title",
    "value",
];

/// The texts that a property stores as one byte. Append only.
const VALUES: [&str; 2] = ["v1.5", "2026-06-graph"];

/// A cursor over the bytes of a row.
#[derive(Clone, Copy)]
struct Cursor<'a>(&'a [u8]);

impl<'a> Cursor<'a> {
    fn take(&mut self, len: usize) -> Result<&'a [u8], StoreError> {
        let (taken, rest) = self
            .0
            .split_at_checked(len)
            .ok_or_else(|| corrupt("it ends early"))?;
        self.0 = rest;
        Ok(taken)
    }

    fn byte(&mut self) -> Result<u8, StoreError> {
        Ok(self.take(1)?[0])
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], StoreError> {
        let taken = self.take(N)?;
        Ok(taken.try_into().unwrap_or([0; N]))
    }

    fn varint(&mut self) -> Result<u64, StoreError> {
        let mut value = 0u64;
        for shift in (0..64).step_by(7) {
            let byte = self.byte()?;
            value |= u64::from(byte & 0x7f) << shift;
            if byte < 0x80 {
                return Ok(value);
            }
        }
        Err(corrupt("a number is too long"))
    }

    fn len(&mut self) -> Result<usize, StoreError> {
        let len = self.varint()?;
        // No list or text is longer than what is left of the row.
        if len > self.0.len() as u64 {
            return Err(corrupt("a length is past the end"));
        }
        Ok(len as usize)
    }

    fn text(&mut self) -> Result<&'a str, StoreError> {
        let len = self.len()?;
        std::str::from_utf8(self.take(len)?).map_err(|_| corrupt("a text is not UTF-8"))
    }

    /// A text that [`put_coded`] wrote with `known`.
    fn coded(&mut self, known: &'static [&'static str]) -> Result<&'a str, StoreError> {
        let number = self.varint()?;
        if number & 1 == 1 {
            let code = usize::try_from(number >> 1).ok();
            let text = code.and_then(|code| known.get(code));
            return text
                .copied()
                .ok_or_else(|| corrupt("an unknown code of a text"));
        }
        let len = number >> 1;
        if len > self.0.len() as u64 {
            return Err(corrupt("a length is past the end"));
        }
        std::str::from_utf8(self.take(len as usize)?).map_err(|_| corrupt("a text is not UTF-8"))
    }
}

// ---------------------------------------------------------------------------
// JSON values in binary
// ---------------------------------------------------------------------------

const V_NULL: u8 = 0;
const V_FALSE: u8 = 1;
const V_TRUE: u8 = 2;
const V_UNSIGNED: u8 = 3;
const V_NEGATIVE: u8 = 4;
const V_FLOAT: u8 = 5;
const V_TEXT: u8 = 6;
const V_ARRAY: u8 = 7;
const V_OBJECT: u8 = 8;
/// A text of [`VALUES`], by its place.
const V_KNOWN: u8 = 9;

/// Writes `value` so that [`Cursor::value`] reads the same value back: the same
/// kind of number, and the keys of an object in the same order.
fn put_value(out: &mut Vec<u8>, value: &Value) {
    match value {
        Value::Null => out.push(V_NULL),
        Value::Bool(false) => out.push(V_FALSE),
        Value::Bool(true) => out.push(V_TRUE),
        Value::Number(number) => {
            if let Some(unsigned) = number.as_u64() {
                out.push(V_UNSIGNED);
                put_varint(out, unsigned);
            } else if let Some(negative) = number.as_i64() {
                out.push(V_NEGATIVE);
                put_varint(out, !negative as u64);
            } else {
                out.push(V_FLOAT);
                let float = number.as_f64().unwrap_or_default();
                out.extend_from_slice(&float.to_le_bytes());
            }
        }
        Value::String(text) => match VALUES.iter().position(|one| one == text) {
            Some(code) => out.extend_from_slice(&[V_KNOWN, code as u8]),
            None => {
                out.push(V_TEXT);
                put_text(out, text);
            }
        },
        Value::Array(list) => {
            out.push(V_ARRAY);
            put_varint(out, list.len() as u64);
            for one in list {
                put_value(out, one);
            }
        }
        Value::Object(map) => {
            out.push(V_OBJECT);
            put_varint(out, map.len() as u64);
            for (key, one) in map {
                put_coded(out, key, &NAMES);
                put_value(out, one);
            }
        }
    }
}

/// How deep a stored value may nest. `serde_json` reads no deeper either.
const MAX_DEPTH: usize = 128;

impl Cursor<'_> {
    fn value(&mut self) -> Result<Value, StoreError> {
        self.value_at(0)
    }

    fn value_at(&mut self, depth: usize) -> Result<Value, StoreError> {
        if depth > MAX_DEPTH {
            return Err(corrupt("a value nests too deep"));
        }
        Ok(match self.byte()? {
            V_NULL => Value::Null,
            V_FALSE => Value::Bool(false),
            V_TRUE => Value::Bool(true),
            V_UNSIGNED => Value::Number(self.varint()?.into()),
            V_NEGATIVE => Value::Number((!self.varint()? as i64).into()),
            V_FLOAT => {
                let float = f64::from_le_bytes(self.array()?);
                Value::Number(
                    Number::from_f64(float).ok_or_else(|| corrupt("a number is not finite"))?,
                )
            }
            V_TEXT => Value::String(self.text()?.to_owned()),
            V_KNOWN => {
                let known = VALUES.get(usize::from(self.byte()?));
                Value::String(
                    (*known.ok_or_else(|| corrupt("an unknown code of a text"))?).to_owned(),
                )
            }
            V_ARRAY => {
                let len = self.len()?;
                let mut list = Vec::with_capacity(len);
                for _ in 0..len {
                    list.push(self.value_at(depth + 1)?);
                }
                Value::Array(list)
            }
            V_OBJECT => {
                let len = self.len()?;
                let mut map = Map::new();
                for _ in 0..len {
                    let key = self.coded(&NAMES)?.to_owned();
                    map.insert(key, self.value_at(depth + 1)?);
                }
                Value::Object(map)
            }
            _ => return Err(corrupt("an unknown kind of value")),
        })
    }
}

// ---------------------------------------------------------------------------
// The binary record of a claim
// ---------------------------------------------------------------------------

const RETIRED: u32 = 1 << 0;
const HAS_SUBGRAPH: u32 = 1 << 1;
const HAS_ENVIRONMENT: u32 = 1 << 2;
const HAS_SOURCE_SYSTEM: u32 = 1 << 3;
const HAS_SOURCE_REF: u32 = 1 << 4;
const HAS_FACT: u32 = 1 << 5;
const HAS_DESCRIPTION: u32 = 1 << 6;
/// The description is the fact, and is not stored.
const DESCRIPTION_IS_FACT: u32 = 1 << 7;
const HAS_TRUTH: u32 = 1 << 8;
const HAS_CONFIDENCE: u32 = 1 << 9;
/// The confidence is 1.0, and is not stored.
const CONFIDENCE_IS_ONE: u32 = 1 << 10;
const HAS_MUTATION_ID: u32 = 1 << 11;
const HAS_VALID_AT: u32 = 1 << 12;
const HAS_INVALID_AT: u32 = 1 << 13;
const HAS_VALID_UNTIL: u32 = 1 << 14;
const HAS_OBSERVED_AT: u32 = 1 << 15;
/// The claim was observed when it started, and that time is stored once.
const OBSERVED_AT_START: u32 = 1 << 16;
/// The claim is of the pot that stores it, and the ID is not stored.
const OWN_POT: u32 = 1 << 17;
/// The claim key starts with `claim:<pot>:<subgraph>:<subject>:<predicate>:`,
/// and only what follows is stored.
const KEY_TO_PREDICATE: u32 = 1 << 18;
/// The object key follows that, and only what follows it is stored.
const KEY_TO_OBJECT: u32 = 1 << 19;
const HAS_SOURCE_REFS: u32 = 1 << 20;
const HAS_EVIDENCE: u32 = 1 << 21;
const HAS_EMBEDDING: u32 = 1 << 22;
const HAS_PROPERTIES: u32 = 1 << 23;
/// The record ID is a UUID in lower case, stored as its 16 bytes.
const ID_IS_UUID: u32 = 1 << 24;
const KNOWN_FLAGS: u32 = (1 << 25) - 1;

/// The fixed start of a record: tag, mask, flags, truth and strength.
const HEAD: usize = 11;

fn uuid_bytes(text: &str) -> Option<[u8; 16]> {
    let text = text.as_bytes();
    if text.len() != 36 {
        return None;
    }
    let mut bytes = [0u8; 16];
    let mut digits = 0;
    for (at, &one) in text.iter().enumerate() {
        if matches!(at, 8 | 13 | 18 | 23) {
            if one != b'-' {
                return None;
            }
            continue;
        }
        let digit = match one {
            b'0'..=b'9' => one - b'0',
            b'a'..=b'f' => one - b'a' + 10,
            _ => return None,
        };
        bytes[digits / 2] |= digit << (4 * (1 - digits % 2));
        digits += 1;
    }
    Some(bytes)
}

fn uuid_text(bytes: [u8; 16]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut text = String::with_capacity(36);
    for (at, byte) in bytes.into_iter().enumerate() {
        if matches!(at, 4 | 6 | 8 | 10) {
            text.push('-');
        }
        text.push(HEX[usize::from(byte >> 4)] as char);
        text.push(HEX[usize::from(byte & 15)] as char);
    }
    text
}

/// What is left of `key` after `claim:<pot>:<subgraph>:<subject>:<predicate>:`
/// and after the object key, whichever of the two it starts with.
fn key_rest(row: &ClaimRow) -> (u32, &str) {
    let key = row.claim_key.as_str();
    let subgraph = row.subgraph.as_deref().unwrap_or("memory");
    let parts = [
        &row.pot_id,
        ":",
        subgraph,
        ":",
        &row.subject_key,
        ":",
        &row.predicate,
        ":",
    ];
    let mut rest = key.strip_prefix("claim:");
    for part in parts {
        rest = rest.and_then(|rest| rest.strip_prefix(part));
    }
    match rest {
        None => (0, key),
        Some(rest) => match rest.strip_prefix(row.object_key.as_str()) {
            Some(rest) => (KEY_TO_PREDICATE | KEY_TO_OBJECT, rest),
            None => (KEY_TO_PREDICATE, rest),
        },
    }
}

/// The record of `row`, which is a claim of the pot `pot_id`.
pub fn encode_claim(pot_id: &str, row: &ClaimRow) -> Result<Vec<u8>, StoreError> {
    let mut bytes = Vec::with_capacity(512);
    let out = &mut bytes;
    let mask = mask_of(row);
    let interval = row.interval;
    let has = |on: bool, flag: u32| if on { flag } else { 0 };
    let (key_flags, key) = key_rest(row);
    let id = uuid_bytes(&row.record_id);
    let kept = row
        .properties
        .iter()
        .filter(|(name, _)| is_kept(mask, name));
    let kept: Vec<_> = kept.collect();
    let description_is_fact = row.description.is_some() && row.description == row.fact;
    let observed_at_start = row.observed_at.is_some() && row.observed_at == interval.valid_at;
    // JSON has no other numbers, so no row ever kept one.
    let confidence = row.confidence.filter(|one| one.is_finite());
    let confidence_is_one = confidence.is_some_and(|one| one.to_bits() == 1f64.to_bits());
    let flags = has(row.retired, RETIRED)
        | has(row.subgraph.is_some(), HAS_SUBGRAPH)
        | has(row.environment.is_some(), HAS_ENVIRONMENT)
        | has(row.source_system.is_some(), HAS_SOURCE_SYSTEM)
        | has(row.source_ref.is_some(), HAS_SOURCE_REF)
        | has(row.fact.is_some(), HAS_FACT)
        | has(row.description.is_some(), HAS_DESCRIPTION)
        | has(description_is_fact, DESCRIPTION_IS_FACT)
        | has(row.truth.is_some(), HAS_TRUTH)
        | has(confidence.is_some(), HAS_CONFIDENCE)
        | has(confidence_is_one, CONFIDENCE_IS_ONE)
        | has(row.mutation_id.is_some(), HAS_MUTATION_ID)
        | has(interval.valid_at.is_some(), HAS_VALID_AT)
        | has(interval.invalid_at.is_some(), HAS_INVALID_AT)
        | has(interval.valid_until.is_some(), HAS_VALID_UNTIL)
        | has(row.observed_at.is_some(), HAS_OBSERVED_AT)
        | has(observed_at_start, OBSERVED_AT_START)
        | has(row.pot_id == pot_id, OWN_POT)
        | key_flags
        | has(!row.source_refs.is_empty(), HAS_SOURCE_REFS)
        | has(!row.evidence.is_empty(), HAS_EVIDENCE)
        | has(row.fact_embedding.is_some(), HAS_EMBEDDING)
        | has(!kept.is_empty(), HAS_PROPERTIES)
        | has(id.is_some(), ID_IS_UUID);
    out.push(TAG_CLAIM);
    out.extend_from_slice(&mask.to_le_bytes());
    out.extend_from_slice(&flags.to_le_bytes());
    out.push(match &row.truth {
        Some(truth) => code_of(&TRUTHS, truth)?,
        None => 0,
    });
    out.push(code_of(&STRENGTHS, &row.evidence_strength)?);
    let times = [
        interval.valid_at,
        interval.invalid_at,
        interval.valid_until,
        row.observed_at.filter(|_| !observed_at_start),
    ];
    for time in times.into_iter().flatten() {
        out.extend_from_slice(&time.0.to_le_bytes());
    }
    if let Some(confidence) = confidence.filter(|_| !confidence_is_one) {
        out.extend_from_slice(&confidence.to_le_bytes());
    }
    put_text(out, &row.subject_key);
    put_coded(out, &row.predicate, &PREDICATES);
    put_text(out, &row.object_key);
    match id {
        Some(id) => out.extend_from_slice(&id),
        None => put_text(out, &row.record_id),
    }
    put_text(out, key);
    if flags & OWN_POT == 0 {
        put_text(out, &row.pot_id);
    }
    if let Some(subgraph) = &row.subgraph {
        put_coded(out, subgraph, &SUBGRAPHS);
    }
    let texts = [
        row.environment.as_ref(),
        row.source_system.as_ref(),
        row.source_ref.as_ref(),
        row.mutation_id.as_ref(),
        row.fact.as_ref(),
        row.description.as_ref().filter(|_| !description_is_fact),
    ];
    for text in texts.into_iter().flatten() {
        put_text(out, text);
    }
    if !row.source_refs.is_empty() {
        put_varint(out, row.source_refs.len() as u64);
        for one in &row.source_refs {
            put_text(out, one);
        }
    }
    if !row.evidence.is_empty() {
        put_varint(out, row.evidence.len() as u64);
        for one in &row.evidence {
            put_value(out, one);
        }
    }
    if let Some(embedding) = &row.fact_embedding {
        put_varint(out, embedding.len() as u64);
        for one in embedding {
            out.extend_from_slice(&one.to_le_bytes());
        }
    }
    if !kept.is_empty() {
        put_varint(out, kept.len() as u64);
        for (name, value) in kept {
            put_coded(out, name, &NAMES);
            put_value(out, value);
        }
    }
    Ok(bytes)
}

/// The start of a binary record: what filters and counts read, without the
/// rest of the row and without a copy.
#[derive(Debug, Clone, Copy)]
struct ClaimHead<'a> {
    mask: u32,
    flags: u32,
    truth: Option<TruthClass>,
    strength: EvidenceStrength,
    interval: ClaimInterval,
    observed_at: Option<UtcMicros>,
    confidence: Option<f64>,
    subject_key: &'a str,
    predicate: &'a str,
    object_key: &'a str,
    rest: &'a [u8],
}

impl<'a> ClaimHead<'a> {
    fn retired(&self) -> bool {
        self.flags & RETIRED != 0
    }

    /// The times of the record `bytes`, which start at a fixed place.
    fn interval_of(bytes: &[u8]) -> Result<ClaimInterval, StoreError> {
        let mut bytes = Cursor(bytes);
        let head: [u8; HEAD] = bytes.array()?;
        let flags = u32::from_le_bytes([head[5], head[6], head[7], head[8]]);
        let mut time = |flag: u32| match flags & flag {
            0 => Ok(None),
            _ => Ok::<_, StoreError>(Some(UtcMicros(i64::from_le_bytes(bytes.array()?)))),
        };
        Ok(ClaimInterval {
            valid_at: time(HAS_VALID_AT)?,
            invalid_at: time(HAS_INVALID_AT)?,
            valid_until: time(HAS_VALID_UNTIL)?,
        })
    }

    fn read(bytes: &'a [u8]) -> Result<Self, StoreError> {
        let mut bytes = Cursor(bytes);
        let head: [u8; HEAD] = bytes.array()?;
        let mask = u32::from_le_bytes([head[1], head[2], head[3], head[4]]);
        let flags = u32::from_le_bytes([head[5], head[6], head[7], head[8]]);
        if head[0] != TAG_CLAIM || flags & !KNOWN_FLAGS != 0 {
            return Err(corrupt("an unknown kind of claim"));
        }
        let truth = match flags & HAS_TRUTH {
            0 => None,
            _ => Some(
                *TRUTHS
                    .get(usize::from(head[9]))
                    .ok_or_else(|| corrupt("a truth class"))?,
            ),
        };
        let strength = STRENGTHS.get(usize::from(head[10]));
        let strength = *strength.ok_or_else(|| corrupt("an evidence strength"))?;
        let mut time = |flag: u32| match flags & flag {
            0 => Ok(None),
            _ => Ok::<_, StoreError>(Some(UtcMicros(i64::from_le_bytes(bytes.array()?)))),
        };
        let interval = ClaimInterval {
            valid_at: time(HAS_VALID_AT)?,
            invalid_at: time(HAS_INVALID_AT)?,
            valid_until: time(HAS_VALID_UNTIL)?,
        };
        let observed_at = match flags & (HAS_OBSERVED_AT | OBSERVED_AT_START) {
            HAS_OBSERVED_AT => time(HAS_OBSERVED_AT)?,
            0 => None,
            _ => interval.valid_at,
        };
        let confidence = match flags & (HAS_CONFIDENCE | CONFIDENCE_IS_ONE) {
            HAS_CONFIDENCE => Some(f64::from_le_bytes(bytes.array()?)),
            0 => None,
            _ => Some(1.0),
        };
        Ok(Self {
            mask,
            flags,
            truth,
            strength,
            interval,
            observed_at,
            confidence,
            subject_key: bytes.text()?,
            predicate: bytes.coded(&PREDICATES)?,
            object_key: bytes.text()?,
            rest: bytes.0,
        })
    }

    fn facts(&self) -> ClaimFacts<'a> {
        ClaimFacts {
            subject_key: Cow::Borrowed(self.subject_key),
            predicate: Cow::Borrowed(self.predicate),
            object_key: Cow::Borrowed(self.object_key),
            interval: self.interval,
            retired: self.retired(),
        }
    }

    /// The whole claim. `pot_id` is the pot that stores it.
    ///
    /// The row is first read without a copy. Then its parts are made in the
    /// order of the fields of `ClaimRow`, in which they are also freed.
    fn row(&self, pot_id: &str) -> Result<ClaimRow, StoreError> {
        let flags = self.flags;
        let has = |flag: u32| flags & flag != 0;
        let mut bytes = Cursor(self.rest);
        let uuid = match has(ID_IS_UUID) {
            true => Some(bytes.array()?),
            false => None,
        };
        let id = match uuid {
            Some(_) => "",
            None => bytes.text()?,
        };
        let key_rest = bytes.text()?;
        let pot_id = match has(OWN_POT) {
            true => pot_id,
            false => bytes.text()?,
        };
        let subgraph = match has(HAS_SUBGRAPH) {
            true => Some(bytes.coded(&SUBGRAPHS)?),
            false => None,
        };
        let mut text = |stored: bool| match stored {
            false => Ok(None),
            true => Ok::<_, StoreError>(Some(bytes.text()?)),
        };
        let environment = text(has(HAS_ENVIRONMENT))?;
        let source_system = text(has(HAS_SOURCE_SYSTEM))?;
        let source_ref = text(has(HAS_SOURCE_REF))?;
        let mutation_id = text(has(HAS_MUTATION_ID))?;
        let fact = text(has(HAS_FACT))?;
        let description = match flags & (HAS_DESCRIPTION | DESCRIPTION_IS_FACT) {
            HAS_DESCRIPTION => text(true)?,
            0 => None,
            _ => fact,
        };
        let claim_key = match has(KEY_TO_PREDICATE) {
            false => key_rest.to_owned(),
            true => {
                let object = match has(KEY_TO_OBJECT) {
                    true => self.object_key,
                    false => "",
                };
                let parts = [
                    "claim:",
                    pot_id,
                    ":",
                    subgraph.unwrap_or("memory"),
                    ":",
                    self.subject_key,
                    ":",
                    self.predicate,
                    ":",
                    object,
                    key_rest,
                ];
                parts.concat()
            }
        };
        let owned = |text: Option<&str>| text.map(str::to_owned);
        let mut row = ClaimRow {
            record_id: uuid.map_or_else(|| id.to_owned(), uuid_text),
            claim_key,
            pot_id: pot_id.to_owned(),
            subgraph: owned(subgraph),
            subject_key: self.subject_key.to_owned(),
            predicate: self.predicate.to_owned(),
            object_key: self.object_key.to_owned(),
            environment: owned(environment),
            source_system: owned(source_system),
            source_ref: owned(source_ref),
            fact: owned(fact),
            description: owned(description),
            truth: self.truth,
            evidence_strength: self.strength,
            confidence: self.confidence,
            mutation_id: owned(mutation_id),
            interval: self.interval,
            observed_at: self.observed_at,
            retired: self.retired(),
            source_refs: Vec::new(),
            evidence: Vec::new(),
            fact_embedding: None,
            properties: BTreeMap::new(),
        };
        if has(HAS_SOURCE_REFS) {
            let len = bytes.len()?;
            row.source_refs.reserve_exact(len);
            for _ in 0..len {
                row.source_refs.push(bytes.text()?.to_owned());
            }
        }
        if has(HAS_EVIDENCE) {
            let len = bytes.len()?;
            row.evidence.reserve_exact(len);
            for _ in 0..len {
                row.evidence.push(bytes.value()?);
            }
        }
        if has(HAS_EMBEDDING) {
            let len = bytes.len()?;
            let mut embedding = Vec::with_capacity(len.min(bytes.0.len() / 4));
            for _ in 0..len {
                embedding.push(f32::from_le_bytes(bytes.array()?));
            }
            row.fact_embedding = Some(embedding);
        }
        let left = match has(HAS_PROPERTIES) {
            true => bytes.len()?,
            false => 0,
        };
        let mut kept = Kept {
            bytes,
            left,
            name: None,
        };
        row.properties = properties_of(&row, self.mask, &mut kept)?;
        if !kept.bytes.0.is_empty() {
            return Err(corrupt("bytes follow the claim"));
        }
        Ok(row)
    }
}

/// The properties at the end of a binary record, which are read as the map
/// of the row takes them.
struct Kept<'a> {
    bytes: Cursor<'a>,
    left: usize,
    /// The name that was read ahead.
    name: Option<&'a str>,
}

impl<'a> Kept<'a> {
    /// The name of the next one, if one is left.
    fn name(&mut self) -> Result<Option<&'a str>, StoreError> {
        if self.name.is_none() && self.left > 0 {
            self.name = Some(self.bytes.coded(&NAMES)?);
        }
        Ok(self.name)
    }

    fn take(&mut self) -> Result<(String, Value), StoreError> {
        let name = self
            .name()?
            .ok_or_else(|| corrupt("a property is missing"))?;
        self.name = None;
        self.left -= 1;
        Ok((name.to_owned(), self.bytes.value()?))
    }
}

// ---------------------------------------------------------------------------
// Claims of either kind
// ---------------------------------------------------------------------------

fn from_json<'a, T: Deserialize<'a>>(bytes: &'a [u8]) -> Result<T, StoreError> {
    serde_json::from_slice(bytes).map_err(|error| corrupt(&error.to_string()))
}

/// The claim that `bytes` store in the pot `pot_id`.
pub fn decode_claim(pot_id: &str, bytes: &[u8]) -> Result<ClaimRow, StoreError> {
    match bytes.first() {
        Some(&TAG_CLAIM) => ClaimHead::read(bytes)?.row(pot_id),
        Some(&TAG_JSON) => from_json(bytes),
        _ => Err(corrupt("an unknown kind of claim")),
    }
}

/// The part of a stored claim that a summary reads.
pub fn claim_facts(bytes: &[u8]) -> Result<ClaimFacts<'_>, StoreError> {
    match bytes.first() {
        Some(&TAG_CLAIM) => Ok(ClaimHead::read(bytes)?.facts()),
        Some(&TAG_JSON) => from_json(bytes),
        _ => Err(corrupt("an unknown kind of claim")),
    }
}

/// The times of a stored claim.
pub fn claim_interval(bytes: &[u8]) -> Result<ClaimInterval, StoreError> {
    match bytes.first() {
        Some(&TAG_CLAIM) => ClaimHead::interval_of(bytes),
        _ => Ok(claim_facts(bytes)?.interval),
    }
}

// ---------------------------------------------------------------------------
// Entities
// ---------------------------------------------------------------------------

/// The record ID is a UUID in lower case, stored as its 16 bytes.
const ENTITY_ID_IS_UUID: u8 = 1 << 0;
/// The property `summary` is the property `description`, and is stored once.
const SUMMARY_IS_DESCRIPTION: u8 = 1 << 1;
const ENTITY_KNOWN_FLAGS: u8 = (1 << 2) - 1;

/// The stored code of each label, by its place. Append only.
const LABELS: [EntityLabel; 25] = [
    EntityLabel::Repository,
    EntityLabel::Service,
    EntityLabel::Environment,
    EntityLabel::DataStore,
    EntityLabel::Cluster,
    EntityLabel::Dependency,
    EntityLabel::APIContract,
    EntityLabel::Adapter,
    EntityLabel::ConfigVariable,
    EntityLabel::DeploymentTarget,
    EntityLabel::CodeAsset,
    EntityLabel::Feature,
    EntityLabel::Team,
    EntityLabel::Person,
    EntityLabel::Activity,
    EntityLabel::Period,
    EntityLabel::Preference,
    EntityLabel::Policy,
    EntityLabel::BugPattern,
    EntityLabel::Fix,
    EntityLabel::Decision,
    EntityLabel::Document,
    EntityLabel::DocumentSection,
    EntityLabel::Observation,
    EntityLabel::QualityIssue,
];

/// The record of `entity`. Its key is the key of the row, and is not stored
/// again.
pub fn encode_entity(entity: &GraphEntity) -> Result<Vec<u8>, StoreError> {
    let mut bytes = Vec::with_capacity(256);
    let out = &mut bytes;
    let id = uuid_bytes(&entity.record_id);
    let description = entity.properties.get("description");
    let summary_is_description = match (entity.properties.get("summary"), description) {
        (Some(Value::String(summary)), Some(Value::String(description))) => summary == description,
        _ => false,
    };
    let has = |on: bool, flag: u8| if on { flag } else { 0 };
    out.push(TAG_ENTITY);
    out.push(
        has(id.is_some(), ENTITY_ID_IS_UUID) | has(summary_is_description, SUMMARY_IS_DESCRIPTION),
    );
    put_varint(out, entity.labels.len() as u64);
    for label in &entity.labels {
        out.push(code_of(&LABELS, label)?);
    }
    match id {
        Some(id) => out.extend_from_slice(&id),
        None => put_text(out, &entity.record_id),
    }
    let kept = entity.properties.iter();
    let kept: Vec<_> = kept
        .filter(|(name, _)| !summary_is_description || *name != "summary")
        .collect();
    put_varint(out, kept.len() as u64);
    for (name, value) in kept {
        put_coded(out, name, &NAMES);
        put_value(out, value);
    }
    Ok(bytes)
}

/// The start of the binary record of an entity: its labels, without a copy.
struct EntityHead<'a> {
    flags: u8,
    labels: &'a [u8],
    rest: &'a [u8],
}

impl<'a> EntityHead<'a> {
    fn read(bytes: &'a [u8]) -> Result<Self, StoreError> {
        let mut bytes = Cursor(bytes);
        let (tag, flags) = (bytes.byte()?, bytes.byte()?);
        if tag != TAG_ENTITY || flags & !ENTITY_KNOWN_FLAGS != 0 {
            return Err(corrupt("an unknown kind of entity"));
        }
        let len = bytes.len()?;
        let labels = bytes.take(len)?;
        if labels.iter().any(|&code| usize::from(code) >= LABELS.len()) {
            return Err(corrupt("an entity label"));
        }
        Ok(Self {
            flags,
            labels,
            rest: bytes.0,
        })
    }

    fn labels(&self) -> impl Iterator<Item = EntityLabel> + 'a {
        self.labels.iter().map(|&code| LABELS[usize::from(code)])
    }

    fn entity(&self, key: &str) -> Result<GraphEntity, StoreError> {
        let mut bytes = Cursor(self.rest);
        let record_id = match self.flags & ENTITY_ID_IS_UUID {
            0 => bytes.text()?.to_owned(),
            _ => uuid_text(bytes.array()?),
        };
        let len = bytes.len()?;
        let mut properties: Vec<(String, Value)> = Vec::with_capacity(len + 1);
        // The summary goes where its name belongs, after the description.
        let mut missing = self.flags & SUMMARY_IS_DESCRIPTION != 0;
        for at in 0..=len {
            let name = match at < len {
                true => Some(bytes.coded(&NAMES)?),
                false => None,
            };
            if missing && name.is_none_or(|name| name > "summary") {
                let description = properties.iter().find(|(name, _)| name == "description");
                let (_, description) =
                    description.ok_or_else(|| corrupt("a summary without a description"))?;
                properties.push(("summary".to_owned(), description.clone()));
                missing = false;
            }
            if let Some(name) = name {
                properties.push((name.to_owned(), bytes.value()?));
            }
        }
        if !bytes.0.is_empty() {
            return Err(corrupt("bytes follow the entity"));
        }
        Ok(GraphEntity {
            key: EntityKey(key.to_owned()),
            record_id,
            labels: self.labels().collect(),
            properties: BTreeMap::from_iter(properties),
        })
    }
}

/// The entity that `bytes` store under `key`.
pub fn decode_entity(key: &str, bytes: &[u8]) -> Result<GraphEntity, StoreError> {
    match bytes.first() {
        Some(&TAG_ENTITY) => EntityHead::read(bytes)?.entity(key),
        Some(&TAG_JSON) => from_json(bytes),
        _ => Err(corrupt("an unknown kind of entity")),
    }
}

/// The key and the labels of a stored entity.
pub fn entity_labels(key: &str, bytes: &[u8]) -> Result<(EntityKey, Vec<EntityLabel>), StoreError> {
    match bytes.first() {
        Some(&TAG_ENTITY) => {
            let head = EntityHead::read(bytes)?;
            Ok((EntityKey(key.to_owned()), head.labels().collect()))
        }
        _ => {
            let entity = decode_entity(key, bytes)?;
            Ok((entity.key, entity.labels))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use serde_json::json;

    /// Both kinds of row give the claim back, and the JSON of what they give
    /// back is the JSON of the claim (`ROW-2`).
    fn reads_back(pot_id: &str, row: &ClaimRow) {
        let json = serde_json::to_vec(row).unwrap();
        // What JSON cannot hold is not stored today either.
        let stored: ClaimRow = serde_json::from_slice(&json).unwrap();
        for bytes in [&json, &encode_claim(pot_id, &stored).unwrap()] {
            let read = decode_claim(pot_id, bytes).unwrap();
            assert_eq!(read, stored);
            assert_eq!(serde_json::to_vec(&read).unwrap(), json);
            let facts = claim_facts(bytes).unwrap();
            assert_eq!(facts.subject_key, stored.subject_key.as_str());
            assert_eq!(facts.predicate, stored.predicate.as_str());
            assert_eq!(facts.object_key, stored.object_key.as_str());
            assert_eq!(facts.interval, stored.interval);
            assert_eq!(facts.retired, stored.retired);
            assert_eq!(claim_interval(bytes).unwrap(), stored.interval);
        }
    }

    /// A claim as `claim_row` makes it from an edge of the engine.
    fn usual() -> ClaimRow {
        let at = UtcMicros(1_745_119_864_000_000);
        let key = "claim:pot-1:recent_changes:activity:pr1:TOUCHED:repo:r1@prod:00c351";
        let fact = "PR 1 touched r1";
        let properties = json!({
            "claim_key": key, "confidence": 1.0, "description": fact, "fact": fact,
            "environment": "prod", "evidence": [], "evidence_strength": "attested",
            "graph_contract_version": "v1.5", "identity_key": ["activity:pr1", "TOUCHED", "repo:r1", "prod"],
            "observed_at": at.to_iso8601(), "occurred_at": at.to_iso8601(),
            "source_identity_stable": false, "source_ref": "src1", "source_refs": [],
            "source_system": "github", "subgraph": "recent_changes", "truth": "timeline_event",
            "valid_at": at.to_iso8601(), "valid_from": at.to_iso8601(),
            "code_scope": {"environment": "prod", "b": 1, "a": [1, -2, 3.5, null, true]},
        });
        ClaimRow {
            record_id: "0a1b2c3d-0000-5000-8000-00000000abcd".into(),
            claim_key: key.into(),
            pot_id: "pot-1".into(),
            subgraph: Some("recent_changes".into()),
            subject_key: "activity:pr1".into(),
            predicate: "TOUCHED".into(),
            object_key: "repo:r1".into(),
            environment: Some("prod".into()),
            source_system: Some("github".into()),
            source_ref: Some("src1".into()),
            fact: Some(fact.into()),
            description: Some(fact.into()),
            truth: Some(TruthClass::TimelineEvent),
            evidence_strength: EvidenceStrength::Attested,
            confidence: Some(1.0),
            mutation_id: Some("m1".into()),
            interval: ClaimInterval {
                valid_at: Some(at),
                invalid_at: None,
                valid_until: None,
            },
            observed_at: Some(at),
            retired: false,
            source_refs: vec![],
            evidence: vec![],
            fact_embedding: None,
            properties: serde_json::from_value(properties).unwrap(),
        }
    }

    #[test]
    fn the_names_of_the_repeated_properties_are_in_order() {
        let names = &MIRRORS[..IDENTITY_WITH_ENVIRONMENT];
        assert!(names.windows(2).all(|pair| pair[0] < pair[1]));
        assert_eq!(MIRRORS[IDENTITY], MIRRORS[IDENTITY_WITH_ENVIRONMENT]);
        assert!(MIRRORS.len() <= 32);
    }

    #[test]
    fn the_lists_of_well_known_texts_have_what_the_engine_writes() {
        use potpie_core::ontology::{EdgeType, GRAPH_CONTRACT_VERSION, ONTOLOGY_VERSION};
        // A new edge type or version goes to the end of its list.
        for edge in EdgeType::ALL {
            assert!(
                PREDICATES.contains(&edge.spec().name),
                "{}",
                edge.spec().name
            );
            let subgraph = potpie_core::mutations::subgraph_for_predicate(edge.spec().name);
            assert!(SUBGRAPHS.contains(&subgraph), "{subgraph}");
        }
        assert!(SUBGRAPHS.contains(&potpie_core::mutations::subgraph_for_predicate("NO_SUCH")));
        assert!(VALUES.contains(&GRAPH_CONTRACT_VERSION));
        assert!(VALUES.contains(&ONTOLOGY_VERSION));
        for name in MIRRORS {
            assert!(NAMES.contains(&name), "{name}");
        }
        for name in [
            potpie_core::visibility::SOURCES,
            potpie_core::visibility::REPOSITORIES,
        ] {
            assert!(NAMES.contains(&name), "{name}");
        }
        // No text is in a list twice, or the second would never be written.
        fn distinct(list: &[&str]) -> bool {
            let mut sorted = list.to_vec();
            sorted.sort_unstable();
            sorted.windows(2).all(|pair| pair[0] != pair[1])
        }
        assert!(
            distinct(&PREDICATES) && distinct(&SUBGRAPHS) && distinct(&NAMES) && distinct(&VALUES)
        );
        assert!(VALUES.len() <= 256);
    }

    /// `ROW-3`. Stored bytes hold places in these lists, so a list only grows at
    /// its end. Whoever adds an entry adds a line with the new length and its
    /// digest. A line that is here never changes.
    #[test]
    fn a_stored_code_keeps_its_meaning() {
        use sha2::{Digest, Sha256};
        let names = |list: &[&str]| list.iter().map(|one| one.to_string()).collect::<Vec<_>>();
        type Frozen = &'static [(usize, &'static str)];
        let lists: [(&str, Vec<String>, Frozen); 8] = [
            (
                "PREDICATES",
                names(&PREDICATES),
                &[(28, "951f604cb53b74dd")],
            ),
            ("SUBGRAPHS", names(&SUBGRAPHS), &[(9, "21fc56a7aec7b259")]),
            ("NAMES", names(&NAMES), &[(58, "4d2ce871081fc9a3")]),
            ("VALUES", names(&VALUES), &[(2, "004ca45ebd79a7b3")]),
            ("MIRRORS", names(&MIRRORS), &[(20, "8ba39505db4bd601")]),
            (
                "TRUTHS",
                names(&TRUTHS.map(TruthClass::as_str)),
                &[(7, "3911c1fcf55147d7")],
            ),
            (
                "STRENGTHS",
                names(&STRENGTHS.map(EvidenceStrength::as_str)),
                &[(5, "a0c451ef2c95f76f")],
            ),
            (
                "LABELS",
                names(&LABELS.map(|label| label.spec().name)),
                &[(25, "7fc88662ad64a281")],
            ),
        ];
        for (list, entries, frozen) in lists {
            for (len, digest) in frozen {
                let found = Sha256::digest(entries[..*len].join("\n"));
                let found = format!("{found:x}");
                assert_eq!(&found[..16], *digest, "the first {len} of {list}");
            }
            let last = frozen.last().map(|(len, _)| *len);
            assert_eq!(last, Some(entries.len()), "{list} has a new entry");
        }
        assert!(EntityLabel::ALL.iter().all(|label| LABELS.contains(label)));
        assert!(EvidenceStrength::ALL
            .iter()
            .all(|one| STRENGTHS.contains(one)));
    }

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|byte| format!("{byte:02x}")).collect()
    }

    /// `ROW-3`, for what is no list: the tags, the flags, the kinds of values,
    /// and the texts that a read makes from the fields.
    #[test]
    fn stored_records_keep_their_bytes() {
        let bytes = encode_claim("pot-1", &usual()).unwrap();
        assert_eq!(hex(&bytes), "027ffe0b00fe9f8f010503008e95612d3306000c61637469766974793a7072311b077265706f3a72310a1b2c3d00005000800000000000abcd0c4070726f643a3030633335310b0470726f64066769746875620473726331026d310f5052203120746f7563686564207231030d08030261070503010401050000000000000c400002026203013f060470726f640109000501");
        let entity = GraphEntity {
            key: EntityKey("activity:dep1".into()),
            record_id: "ent-1".into(),
            labels: vec![EntityLabel::Activity],
            properties: serde_json::from_value(json!({
                "description": "Deploy", "summary": "Deploy", "n": [-3, 1, 0.5],
            }))
            .unwrap(),
        };
        assert_eq!(
            hex(&encode_entity(&entity).unwrap()),
            "0302010e05656e742d31023d06064465706c6f79026e07030402030105000000000000e03f"
        );
    }

    #[test]
    fn a_usual_claim_keeps_only_what_no_field_says() {
        let row = usual();
        let mask = mask_of(&row);
        let kept: Vec<_> = row
            .properties
            .keys()
            .filter(|name| is_kept(mask, name))
            .collect();
        assert_eq!(
            kept,
            [
                "code_scope",
                "graph_contract_version",
                "source_identity_stable"
            ]
        );
        reads_back("pot-1", &row);
        // The record is a fraction of the JSON.
        let json = serde_json::to_vec(&row).unwrap().len();
        let rec = encode_claim("pot-1", &row).unwrap().len();
        assert!(rec * 4 < json, "{rec} of {json}");
    }

    #[test]
    fn a_property_that_differs_from_its_field_is_kept_as_it_is() {
        let mut odd = usual();
        let set = |row: &mut ClaimRow, name: &str, value: Value| {
            row.properties.insert(name.to_owned(), value);
        };
        // The same moment, written another way.
        set(&mut odd, "valid_at", json!("2025-04-20T03:31:04Z"));
        set(&mut odd, "valid_from", json!("2025-04-20T05:31:04+02:00"));
        set(&mut odd, "observed_at", json!(null));
        // The same number, of another kind.
        set(&mut odd, "confidence", json!(1));
        set(&mut odd, "description", json!(null));
        set(&mut odd, "fact", json!(7));
        set(&mut odd, "truth", json!("not a truth class"));
        set(&mut odd, "identity_key", json!(["activity:pr1", "TOUCHED"]));
        set(&mut odd, "evidence", json!([{"b": 1, "a": 2}]));
        set(&mut odd, "source_refs", json!(["x", 3]));
        set(&mut odd, "claim_key", json!("another key"));
        let mask = mask_of(&odd);
        for name in [
            "valid_at",
            "valid_from",
            "observed_at",
            "confidence",
            "description",
            "fact",
            "truth",
            "identity_key",
            "evidence",
            "source_refs",
            "claim_key",
        ] {
            assert!(is_kept(mask, name), "{name}");
        }
        reads_back("pot-1", &odd);

        let mut other = usual();
        other.pot_id = "another-pot".into();
        other.record_id = "0A1B2C3D-0000-5000-8000-00000000ABCD".into();
        other.claim_key = "a key of another shape".into();
        other.subgraph = None;
        other.description = None;
        other.fact = None;
        other.truth = None;
        other.confidence = Some(-0.0);
        other.retired = true;
        other.mutation_id = None;
        other.source_refs = vec!["a".into(), String::new()];
        other.evidence = vec![
            json!({"z": 1, "a": {"k": [u64::MAX, i64::MIN, 1e300, -0.0]}}),
            json!(null),
        ];
        other.fact_embedding = Some(vec![0.25, -1.5, f32::MIN_POSITIVE]);
        other.interval.invalid_at = Some(UtcMicros(1_745_119_864_000_001));
        other.interval.valid_until = Some(UtcMicros(-1));
        other.observed_at = None;
        let said = [
            ("evidence", json!(other.evidence)),
            ("source_refs", json!(other.source_refs)),
            (
                "invalid_at",
                json!(other.interval.invalid_at.unwrap().to_iso8601()),
            ),
            (
                "valid_until",
                json!(other.interval.valid_until.unwrap().to_iso8601()),
            ),
        ];
        for (name, value) in said {
            set(&mut other, name, value);
        }
        let mask = mask_of(&other);
        for name in ["evidence", "source_refs", "invalid_at", "valid_until"] {
            assert!(!is_kept(mask, name), "{name}");
        }
        reads_back("pot-1", &other);
        // A claim whose key ends at the predicate, and one that says "memory".
        other.claim_key = "claim:another-pot:memory:activity:pr1:TOUCHED:0123abcd:_".into();
        reads_back("pot-1", &other);
        reads_back("another-pot", &other);
        // A predicate, a subgraph and names that no list has, and a long one.
        other.predicate = "NOT_IN_THE_ONTOLOGY".into();
        other.subgraph = Some("x".repeat(200));
        set(
            &mut other,
            &"n".repeat(100),
            json!({"surface": "cli", "not known": ["v1.5", "v1.6"]}),
        );
        set(&mut other, "", json!(""));
        reads_back("pot-1", &other);
        let empty = ClaimRow {
            properties: BTreeMap::new(),
            ..other
        };
        reads_back("pot-1", &empty);
    }

    #[test]
    fn a_time_reads_as_the_core_writes_it() {
        let day = 86_400_000_000i64;
        let mut times = vec![0, -1, 1, 999_999, 1_000_000, -1_000_000, i64::MAX, i64::MIN];
        // The ends of months, and of leap years and others.
        for year in [
            -1i64, 0, 1, 1600, 1900, 1970, 1999, 2000, 2024, 2026, 9999, 10_000,
        ] {
            let start = (year - 1970) * 365 * day;
            times.extend((-800..800).map(|days| start + days * day + 86_399_999_999));
            times.extend((-800..800).map(|days| start + days * day));
        }
        for micros in times {
            let time = UtcMicros(micros);
            assert_eq!(iso(time).as_str(), time.to_iso8601(), "{micros}");
        }
    }

    #[test]
    fn a_damaged_record_is_refused() {
        let row = usual();
        let bytes = encode_claim("pot-1", &row).unwrap();
        for len in 0..bytes.len() {
            assert!(decode_claim("pot-1", &bytes[..len]).is_err(), "{len}");
        }
        let mut longer = bytes.clone();
        longer.push(0);
        assert!(decode_claim("pot-1", &longer).is_err());
        // No byte makes a read fail in another way than with an error.
        for at in 0..bytes.len() {
            for bit in 0..8 {
                let mut flipped = bytes.clone();
                flipped[at] ^= 1 << bit;
                let _ = decode_claim("pot-1", &flipped);
                let _ = claim_facts(&flipped);
                let _ = claim_interval(&flipped);
            }
        }
    }

    #[test]
    fn an_entity_reads_back() {
        let properties = json!({
            "description": "Deploy s0252", "summary": "Deploy s0252", "zeta": {"b": [1, 2.5], "a": null},
            "occurred_at": "2025-03-21T11:07:30+00:00", "alpha": -3,
        });
        let mut entity = GraphEntity {
            key: EntityKey("activity:dep1".into()),
            record_id: "9d6555a0-a6c2-5a84-9219-a89e0a572b0c".into(),
            labels: vec![EntityLabel::Activity, EntityLabel::Service],
            properties: serde_json::from_value(properties).unwrap(),
        };
        let check = |entity: &GraphEntity| {
            let json = serde_json::to_vec(entity).unwrap();
            for bytes in [&json, &encode_entity(entity).unwrap()] {
                let read = decode_entity(entity.key.as_str(), bytes).unwrap();
                assert_eq!(&read, entity);
                assert_eq!(serde_json::to_vec(&read).unwrap(), json);
                let (key, labels) = entity_labels(entity.key.as_str(), bytes).unwrap();
                assert_eq!((key, labels), (entity.key.clone(), entity.labels.clone()));
            }
        };
        check(&entity);
        entity
            .properties
            .insert("summary".into(), json!("another text"));
        check(&entity);
        entity.properties.remove("description");
        check(&entity);
        entity.properties.remove("summary");
        entity.record_id = "ent-1".into();
        entity.labels.clear();
        check(&entity);
        entity.properties.clear();
        check(&entity);
        for label in EntityLabel::ALL {
            entity.labels.push(label);
        }
        check(&entity);
    }

    fn value() -> impl Strategy<Value = Value> {
        let leaf = prop_oneof![
            Just(Value::Null),
            any::<bool>().prop_map(Value::from),
            any::<u64>().prop_map(Value::from),
            any::<i64>().prop_map(Value::from),
            any::<f64>()
                .prop_filter("finite", |f| f.is_finite())
                .prop_map(Value::from),
            "[a-z:@_ é]{0,12}".prop_map(Value::from),
            (0..VALUES.len()).prop_map(|at| Value::from(VALUES[at])),
        ];
        leaf.prop_recursive(3, 16, 4, |inner| {
            prop_oneof![
                prop::collection::vec(inner.clone(), 0..4).prop_map(Value::Array),
                prop::collection::btree_map(
                    prop_oneof![
                        "[a-z]{0,4}",
                        (0..NAMES.len()).prop_map(|at| NAMES[at].to_owned())
                    ],
                    inner,
                    0..4,
                )
                .prop_map(|map| Value::Object(map.into_iter().collect())),
            ]
        })
    }

    fn text() -> impl Strategy<Value = String> {
        let known =
            |list: &'static [&'static str]| (0..list.len()).prop_map(|at| list[at].to_owned());
        prop_oneof![
            "[a-zA-Z0-9:_@. é-]{0,24}",
            Just("prod".to_owned()),
            Just(String::new()),
            known(&PREDICATES),
            known(&SUBGRAPHS),
            known(&VALUES),
            "[a-z]{60,140}",
        ]
    }

    fn time() -> impl Strategy<Value = Option<UtcMicros>> {
        let near = (1_600_000_000i64..1_900_000_000).prop_map(|secs| secs * 1_000_000);
        let any = prop_oneof![near.clone(), near.prop_map(|at| at + 123_456), any::<i64>()];
        prop::option::of(any.prop_map(UtcMicros))
    }

    prop_compose! {
        fn claim()(
            texts in prop::collection::vec(text(), 6),
            options in prop::collection::vec(prop::option::of(text()), 7),
            times in prop::collection::vec(time(), 4),
            truth in prop::option::of(0..TRUTHS.len()),
            strength in 0..STRENGTHS.len(),
            confidence in prop::option::of(prop_oneof![Just(1.0), Just(0.5), -1e9..1e9f64]),
            retired in any::<bool>(),
            source_refs in prop::collection::vec(text(), 0..3),
            evidence in prop::collection::vec(value(), 0..3),
            embedding in prop::option::of(prop::collection::vec(-2.0..2.0f32, 0..4)),
            own_key in any::<bool>(),
            uuid in any::<Option<u128>>(),
            // For each property that can repeat a field: absent, the field, or another value.
            mirrors in prop::collection::vec((0..3u8, value()), MIRRORS.len()),
            more in prop::collection::btree_map(
                prop_oneof!["[a-z_]{0,14}", (0..NAMES.len()).prop_map(|at| NAMES[at].to_owned())],
                value(),
                0..6,
            ),
        ) -> ClaimRow {
            let mut row = ClaimRow {
                record_id: match uuid {
                    Some(id) => uuid_text(id.to_be_bytes()),
                    None => texts[0].clone(),
                },
                claim_key: texts[1].clone(),
                pot_id: texts[2].clone(),
                subgraph: options[0].clone(),
                subject_key: texts[3].clone(),
                predicate: texts[4].clone(),
                object_key: texts[5].clone(),
                environment: options[1].clone(),
                source_system: options[2].clone(),
                source_ref: options[3].clone(),
                fact: options[4].clone(),
                description: options[5].clone(),
                truth: truth.map(|at| TRUTHS[at]),
                evidence_strength: STRENGTHS[strength],
                confidence,
                mutation_id: options[6].clone(),
                interval: ClaimInterval {
                    valid_at: times[0],
                    invalid_at: times[1],
                    valid_until: times[2],
                },
                observed_at: times[3],
                retired,
                source_refs,
                evidence,
                fact_embedding: embedding,
                properties: more,
            };
            if own_key {
                let subgraph = row.subgraph.as_deref().unwrap_or("memory");
                row.claim_key = format!(
                    "claim:{}:{}:{}:{}:{}{}",
                    row.pot_id, subgraph, row.subject_key, row.predicate, row.object_key, texts[1]
                );
            }
            let mut times = Times::default();
            for (index, (kind, other)) in mirrors.into_iter().enumerate() {
                let value = match kind {
                    0 => continue,
                    1 => rebuilt(&row, index, &mut times),
                    _ => other,
                };
                row.properties.insert(MIRRORS[index].to_owned(), value);
            }
            row
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(2000))]

        #[test]
        fn any_claim_reads_back(row in claim(), same_pot in any::<bool>()) {
            let pot_id = if same_pot { row.pot_id.clone() } else { "another".to_owned() };
            reads_back(&pot_id, &row);
        }

        #[test]
        fn any_value_reads_back(value in value()) {
            let mut bytes = Vec::new();
            put_value(&mut bytes, &value);
            let mut cursor = Cursor(&bytes);
            let read = cursor.value().unwrap();
            prop_assert!(cursor.0.is_empty());
            prop_assert!(same(&read, &value));
            prop_assert_eq!(serde_json::to_vec(&read).unwrap(), serde_json::to_vec(&value).unwrap());
        }
    }
}
