//! Turns a `record` request into semantic operations.
//!
//! Enforces `REC-1` to `REC-5` from `spec/rust-port/core-invariants.md`,
//! matching `core/record_to_semantic.py`, `core/context_records.py` and
//! `build_context_record_source_id`.

use std::collections::BTreeSet;
use std::fmt::Write;

use serde_json::{json, Map, Value};
use thiserror::Error;

use crate::identity::{sha256_hex_prefix, short_entity_key, shortened, slugify};
use crate::ontology::{EntityLabel, RecordType};
use crate::repository::RepositoryIdentity;

type JsonMap = Map<String, Value>;

/// Who a record is approved by. Writing one is already a deliberate act.
pub const RECORD_APPROVER: &str = "context_record";

/// Reason a note cannot expand into a mutation.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum RecordError {
    /// The details do not match the note kind.
    #[error("{record_type}: {message}")]
    Details {
        /// Kind of note being validated.
        record_type: &'static str,
        /// Explanation of the invalid details.
        message: String,
    },
    /// A supplied source reference is blank.
    #[error("evidence is missing 'source_ref'")]
    BlankSourceRef,
}

/// One record to translate. The summary is not blank.
#[derive(Debug, Clone, Copy)]
pub struct Record<'a> {
    /// Pot to receive the note.
    pub pot_id: &'a str,
    /// Kind of note to expand.
    pub record_type: RecordType,
    /// Short description of the finding.
    pub summary: &'a str,
    /// Structured content specific to the note kind.
    pub details: &'a JsonMap,
    /// Entities or places the note applies to.
    pub scope: &'a JsonMap,
    /// Supporting locations for the note.
    pub source_refs: &'a [String],
    /// Token for retries of the same submission.
    pub idempotency_key: Option<&'a str>,
}

impl RecordType {
    /// Reads a record type in any case, with or without space around it.
    pub fn from_name(name: &str) -> Option<Self> {
        let name = name.trim().to_lowercase();
        Self::ALL.into_iter().find(|one| one.spec().name == name)
    }
}

impl Record<'_> {
    /// The identity of this record, which is also its retry key (REC-1).
    pub fn id(&self) -> String {
        if let Some(key) = self.idempotency_key.and_then(stripped) {
            return key.to_owned();
        }
        self.content_id(self.details)
    }

    /// The ID that this record had before 2.1.0, when its details were not
    /// part of it (REC-1). Nothing if that is the same or a caller chose it.
    pub fn earlier_id(&self) -> Option<String> {
        let is_own = !self.details.is_empty() && self.id() == self.content_id(self.details);
        is_own.then(|| self.content_id(&JsonMap::new()))
    }

    fn content_id(&self, details: &JsonMap) -> String {
        let name = self.record_type.spec().name;
        let mut content = json!({
            "record_type": name,
            "summary": self.summary,
            "scope": self.scope,
            "source_refs": self.source_refs,
        });
        if !details.is_empty() {
            content["details"] = json!(details);
        }
        let digest = sha256_hex_prefix(reference_json(&content).as_bytes(), 24);
        format!("context_record:{name}:{digest}")
    }

    /// The operations that save this record, in the wire form of `mutate`.
    pub fn operations(&self) -> Result<Vec<Value>, RecordError> {
        let operations = match self.record_type {
            RecordType::Preference | RecordType::Policy => self.preference()?,
            RecordType::BugPattern => self.bug_pattern()?,
            RecordType::Fix => self.fix()?,
            RecordType::Verification => self.verification()?,
            RecordType::Decision => self.decision()?,
            _ => self.note(),
        };
        if self.source_refs.iter().any(|one| stripped(one).is_none()) {
            return Err(RecordError::BlankSourceRef);
        }
        Ok(operations)
    }

    fn preference(&self) -> Result<Vec<Value>, RecordError> {
        let spec = self.record_type.spec();
        self.required_or_summary("prescription")?;
        self.required("policy_kind")?;
        let strength = self.one_of("strength", "soft", &["hard", "soft", "strong"])?;
        let audience = self.one_of(
            "audience",
            "team",
            &["global", "project", "service", "team"],
        )?;
        let empty = JsonMap::new();
        let code_scope = match self.truthy("code_scope") {
            None => &empty,
            Some(Value::Object(scope)) => scope,
            Some(_) => return Err(self.invalid("code_scope must be an object")),
        };

        let prescription = self.text_or_summary("prescription")?;
        let mut properties = self.code_scope();
        properties.insert("policy_kind".into(), json!(self.text("policy_kind")?));
        properties.insert("prescription".into(), json!(prescription));
        let mut defaults = JsonMap::new();
        defaults.insert("strength".into(), json!(strength));
        defaults.insert("audience".into(), json!(audience));
        // The scope may name an audience of its own, which wins.
        defaults.append(&mut properties);
        let mut properties = defaults;
        for (key, value) in code_scope {
            if value.as_str().is_some_and(|text| stripped(text).is_some()) {
                properties.insert(key.clone(), value.clone());
            }
        }
        let subject = json!({
            "key": key_of(spec.name, &prescription),
            "type": spec.anchor_label.spec().name,
            "description": self.summary,
            "properties": properties,
        });
        Ok(vec![self.claim(
            "POLICY_APPLIES_TO",
            "decisions",
            "preference",
            subject,
            self.target(),
            self.summary,
        )])
    }

    fn bug_pattern(&self) -> Result<Vec<Value>, RecordError> {
        self.required("kind")?;
        self.required_or_summary("symptom_signature")?;
        self.check_scope_kind()?;
        self.strings("reproduction_steps")?;
        let key = self.optional("bug_pattern_id")?;

        let symptom = self.text_or_summary("symptom_signature")?;
        let mut properties = self.code_scope();
        properties.insert("symptom_signature".into(), json!(symptom));
        properties.insert("kind".into(), json!(self.text("kind")?));
        let subject = json!({
            "key": key.map_or_else(
                || key_of("bug_pattern", &self.occurrence()),
                |key| with_prefix(&key, "bug_pattern"),
            ),
            "type": "BugPattern",
            "description": self.summary,
            "properties": properties,
        });
        Ok(vec![self.claim(
            "REPRODUCES",
            "debugging",
            "agent_claim",
            subject,
            self.target(),
            &joined(self.summary, &symptom),
        )])
    }

    fn fix(&self) -> Result<Vec<Value>, RecordError> {
        self.required_or_summary("symptom_signature")?;
        let given = self.details.get("fix_steps");
        let steps = self.strings("fix_steps")?;
        let stated = given.is_some_and(|given| !given.is_null() && !given.is_string());
        if stated && steps.is_empty() {
            return Err(self.invalid("'fix_steps' must have at least one entry"));
        }
        if self
            .truthy("verification_status")
            .is_some_and(|status| !status.is_string())
        {
            return Err(self.invalid("verification_status must be a string"));
        }
        self.check_scope_kind()?;
        let failed_attempts = self.strings("attempted_failed_fixes")?;
        let incident = self.optional("incident_id")?;
        let fix = self.optional("fix_id")?;
        let bug_pattern = self.optional("bug_pattern_id")?;

        let symptom = self.text_or_summary("symptom_signature")?;
        let occurrence = incident.clone().unwrap_or_else(|| self.occurrence());
        let bug = json!({
            "key": bug_pattern.map_or_else(
                || key_of("bug_pattern", &occurrence),
                |key| with_prefix(&key, "bug_pattern"),
            ),
            "type": "BugPattern",
            "description": symptom,
        });
        let status = self.text("verification_status")?;
        let status = status.unwrap_or_else(|| "unverified".to_owned());
        let predicate = match status.to_lowercase().as_str() {
            "failed" | "didnt_work" | "did_not_work" | "didn't_work" => "ATTEMPTED_FIX_FAILED",
            _ => "RESOLVED",
        };

        let mut properties = self.code_scope();
        if !steps.is_empty() {
            properties.insert("fix_steps".into(), json!(steps));
        }
        properties.insert("verification_status".into(), json!(status));
        if let Some(cause) = self.text("root_cause")? {
            properties.insert("root_cause".into(), json!(cause));
        }
        let subject = json!({
            "key": fix.or(incident).map_or_else(
                || key_of("fix", &occurrence),
                |key| with_prefix(&key, "fix"),
            ),
            "type": "Fix",
            "description": self.summary,
            "properties": properties,
        });
        let description = joined(self.summary, &symptom);
        let debugging = |predicate, subject, object, description: &str| {
            self.claim(
                predicate,
                "debugging",
                "agent_claim",
                subject,
                object,
                description,
            )
        };
        let mut operations = vec![
            debugging("REPRODUCES", bug.clone(), self.target(), &description),
            debugging(predicate, subject, bug.clone(), &description),
        ];
        for attempt in failed_attempts {
            let mut properties = self.code_scope();
            properties.insert("fix_steps".into(), json!([attempt]));
            properties.insert("verification_status".into(), json!("failed"));
            properties.insert("resolution_status".into(), json!("failed"));
            let subject = json!({
                "key": key_of("fix", &format!("{occurrence}:{attempt}")),
                "type": "Fix",
                "description": attempt,
                "properties": properties,
            });
            operations.push(debugging(
                "ATTEMPTED_FIX_FAILED",
                subject,
                bug.clone(),
                &joined(&attempt, &format!("failed attempt for {symptom}")),
            ));
        }
        Ok(operations)
    }

    fn verification(&self) -> Result<Vec<Value>, RecordError> {
        let target = self.required("target_ref")?;
        const OUTCOMES: &[&str] = &["didnt_work", "partial", "worked"];
        let outcome = self.details.get("outcome").and_then(Value::as_str);
        let outcome = outcome.filter(|one| OUTCOMES.contains(one));
        let outcome = outcome.ok_or_else(|| self.not_one_of("outcome", OUTCOMES))?;

        let named = self
            .truthy("verification_id")
            .or_else(|| self.details.get("activity_id"));
        let key = match named.map(|named| self.as_text("verification_id", named)) {
            Some(key) => key?,
            None => None,
        };
        let subject = json!({
            "key": key.map_or_else(
                || key_of("activity:verification", &self.id()),
                |key| with_prefix(&key, "activity"),
            ),
            "type": "Activity",
            "description": self.summary,
            "properties": { "verb_class": "verified", "outcome": outcome },
        });
        let fix = if target.starts_with("fix:") {
            target
        } else {
            key_of("fix", &target)
        };
        let mut operation = self.claim(
            "VERIFIED",
            "debugging",
            "timeline_event",
            subject,
            json!({ "key": fix, "type": "Fix" }),
            self.summary,
        );
        // The endpoints can change later. The claim keeps what this check found.
        operation["extra"]["outcome"] = json!(outcome);
        Ok(vec![operation])
    }

    fn decision(&self) -> Result<Vec<Value>, RecordError> {
        self.required_or_summary("title")?;
        let rationale = self.required("rationale")?;
        let rejected = self.strings("alternatives_rejected")?;
        let affected = self.strings("affects_refs")?;

        let title = self.text_or_summary("title")?;
        let mut properties = JsonMap::new();
        properties.insert("title".into(), json!(title));
        properties.insert("rationale".into(), json!(rationale));
        if !rejected.is_empty() {
            properties.insert("alternatives_rejected".into(), json!(rejected));
        }
        let decision = json!({
            "key": key_of("decision", &title),
            "type": "Decision",
            "description": self.summary,
            "properties": properties,
        });
        let decided = |predicate, object, description: &str| {
            self.claim(
                predicate,
                "decisions",
                "user_decision",
                decision.clone(),
                object,
                description,
            )
        };
        let mut operations = vec![decided(
            "DECIDED",
            self.target(),
            &joined(self.summary, &title),
        )];
        for reference in affected {
            operations.push(decided(
                "AFFECTS",
                named_entity(&reference),
                &joined(self.summary, &format!("affects {reference}")),
            ));
        }
        Ok(operations)
    }

    /// A type without a schema of its own keeps its summary.
    fn note(&self) -> Vec<Value> {
        let spec = self.record_type.spec();
        let anchor = spec.anchor_label.spec();
        let predicate = spec
            .emits_predicate
            .map_or("RELATED_TO", |one| one.spec().name);
        let subject = json!({
            "key": key_of(anchor.key_prefix, self.summary),
            "type": anchor.name,
            "description": self.summary,
            "properties": { "record_type": spec.name },
        });
        let subgraph = match spec.reader_include {
            Some("docs") => "knowledge",
            _ => "admin",
        };
        vec![self.claim(
            predicate,
            subgraph,
            "agent_claim",
            subject,
            self.target(),
            self.summary,
        )]
    }

    fn claim(
        &self,
        predicate: &str,
        subgraph: &str,
        truth: &str,
        subject: Value,
        object: Value,
        description: &str,
    ) -> Value {
        let evidence = self.source_refs.iter();
        let evidence: Vec<_> = evidence.map(|one| json!({ "source_ref": one })).collect();
        json!({
            "op": "assert_claim",
            "subgraph": subgraph,
            "predicate": predicate,
            "truth": truth,
            "subject": subject,
            "object": object,
            "description": description,
            "evidence": evidence,
            "extra": self.code_scope(),
        })
    }

    /// What the record is about: its service, repository or project, or else
    /// the pot itself.
    fn target(&self) -> Value {
        if let Some(service) = self.scope_text(&["service"]) {
            return json!({ "key": with_prefix(service, "service"), "type": "Service" });
        }
        if let Some(repository) = self.repository() {
            return json!({ "key": format!("repo:{repository}"), "type": "Repository" });
        }
        if let Some(project) = self.project() {
            return json!({
                "key": format!("code:project:{project}"),
                "type": "CodeAsset",
                "properties": { "project": project },
            });
        }
        json!({ "key": format!("repo:{}", slug(self.pot_id)), "type": "Repository" })
    }

    /// The parts of the scope that readers match code against.
    fn code_scope(&self) -> JsonMap {
        let mut found = JsonMap::new();
        let mut keep = |key: &str, value: Option<String>| {
            if let Some(value) = value {
                found.insert(key.to_owned(), Value::String(value));
            }
        };
        for key in ["language", "framework", "audience", "environment"] {
            keep(key, self.scope_text(&[key]).map(str::to_owned));
        }
        let service = self.scope_text(&["service"]);
        keep(
            "service",
            service.map(|one| without_prefix(one, "service").to_owned()),
        );
        keep("repo", self.repository());
        keep("project", self.project());
        let path = self.scope_text(&["file_path", "path", "folder"]);
        keep("file_path", path.map(str::to_owned));
        found
    }

    fn repository(&self) -> Option<String> {
        let repository = RepositoryIdentity::parse(self.scope_text(&["repo", "repo_name"])?)?;
        Some(repository.key().to_owned())
    }

    fn project(&self) -> Option<String> {
        let project = self.scope_text(&["project"])?;
        Some(slug(without_prefix(project, "project")))
    }

    /// The first of `keys` that has a value, if that value is text.
    fn scope_text(&self, keys: &[&str]) -> Option<&str> {
        let mut values = keys.iter().filter_map(|key| self.scope.get(*key));
        values
            .find(|value| is_truthy(value))?
            .as_str()
            .and_then(stripped)
    }

    /// Names one occurrence of a bug (REC-4).
    fn occurrence(&self) -> String {
        let refs: BTreeSet<_> = self
            .source_refs
            .iter()
            .filter_map(|one| stripped(one))
            .collect();
        let fallback = match self.idempotency_key.and_then(stripped) {
            _ if !refs.is_empty() => Value::Null,
            Some(key) => json!(key),
            None => json!({ "summary": self.summary, "details": self.details }),
        };
        let target = self.target();
        let target = target["key"].as_str().unwrap_or_default();
        let content = json!({
            "pot_id": self.pot_id,
            "target": target,
            "scope": self.code_scope(),
            "source_refs": refs,
            "fallback": fallback,
        });
        let digest = sha256_hex_prefix(reference_json(&content).as_bytes(), 16);
        let name = target.split_once(':').map_or("", |(_, name)| name);
        let readable = slug(if name.is_empty() { target } else { name });
        shortened(&readable, &digest)
    }

    fn invalid(&self, message: impl Into<String>) -> RecordError {
        // A policy is checked as the preference it is.
        let record_type = match self.record_type {
            RecordType::Policy => RecordType::Preference,
            other => other,
        };
        RecordError::Details {
            record_type: record_type.spec().name,
            message: message.into(),
        }
    }

    fn not_one_of(&self, field: &str, allowed: &[&str]) -> RecordError {
        self.invalid(format!(
            "{field} must be one of ['{}']",
            allowed.join("', '")
        ))
    }

    fn truthy(&self, field: &str) -> Option<&Value> {
        self.details.get(field).filter(|value| is_truthy(value))
    }

    fn text(&self, field: &str) -> Result<Option<String>, RecordError> {
        self.details
            .get(field)
            .map_or(Ok(None), |value| self.as_text(field, value))
    }

    fn as_text(&self, field: &str, value: &Value) -> Result<Option<String>, RecordError> {
        let text = match value {
            Value::Null => return Ok(None),
            Value::String(text) => text.clone(),
            Value::Bool(true) => "True".to_owned(),
            Value::Bool(false) => "False".to_owned(),
            Value::Number(_) => reference_json(value),
            Value::Array(_) | Value::Object(_) => {
                return Err(self.invalid(format!("'{field}' must be a string")))
            }
        };
        Ok(stripped(&text).map(str::to_owned))
    }

    fn text_or_summary(&self, field: &str) -> Result<String, RecordError> {
        Ok(self.text(field)?.unwrap_or_else(|| self.summary.to_owned()))
    }

    fn required(&self, field: &str) -> Result<String, RecordError> {
        self.non_blank(field, self.details.get(field))
    }

    fn required_or_summary(&self, field: &str) -> Result<(), RecordError> {
        match self.truthy(field) {
            Some(value) => self.non_blank(field, Some(value)).map(drop),
            None => Ok(()),
        }
    }

    fn optional(&self, field: &str) -> Result<Option<String>, RecordError> {
        match self.details.get(field) {
            None | Some(Value::Null) => Ok(None),
            value => self.non_blank(field, value).map(Some),
        }
    }

    fn non_blank(&self, field: &str, value: Option<&Value>) -> Result<String, RecordError> {
        value
            .and_then(Value::as_str)
            .and_then(stripped)
            .map(str::to_owned)
            .ok_or_else(|| self.invalid(format!("'{field}' must be a non-empty string")))
    }

    /// The entries of a list of text. One string is a list of one.
    fn strings(&self, field: &str) -> Result<Vec<String>, RecordError> {
        let not_text = |item: &Value| {
            let item = match item {
                Value::Null => "None".to_owned(),
                Value::Bool(true) => "True".to_owned(),
                Value::Bool(false) => "False".to_owned(),
                other => reference_json(other),
            };
            self.invalid(format!("'{field}' contains a non-string item: {item}"))
        };
        let kept = |text: &String| stripped(text).map(|_| text.clone());
        match self.details.get(field) {
            None | Some(Value::Null) => Ok(Vec::new()),
            Some(Value::String(text)) => Ok(kept(text).into_iter().collect()),
            Some(Value::Array(items)) => items
                .iter()
                .filter_map(|item| match item {
                    Value::String(text) => kept(text).map(Ok),
                    other => Some(Err(not_text(other))),
                })
                .collect(),
            Some(_) => Err(self.invalid(format!("'{field}' must be a list of strings"))),
        }
    }

    fn one_of(&self, field: &str, default: &str, allowed: &[&str]) -> Result<String, RecordError> {
        match self.truthy(field) {
            None => Ok(default.to_owned()),
            Some(Value::String(value)) if allowed.contains(&value.as_str()) => Ok(value.clone()),
            Some(_) => Err(self.not_one_of(field, allowed)),
        }
    }

    fn check_scope_kind(&self) -> Result<(), RecordError> {
        const KINDS: &[&str] = &[
            "component",
            "feature",
            "framework",
            "global",
            "language",
            "module",
            "service",
        ];
        match self.details.get("scope_kind") {
            None | Some(Value::Null) => Ok(()),
            Some(Value::String(kind)) if kind.is_empty() || KINDS.contains(&kind.as_str()) => {
                Ok(())
            }
            Some(_) => Err(self.not_one_of("scope_kind", KINDS)),
        }
    }
}

fn stripped(text: &str) -> Option<&str> {
    let text = text.trim();
    (!text.is_empty()).then_some(text)
}

fn is_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(value) => *value,
        Value::Number(number) => number.as_f64() != Some(0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(fields) => !fields.is_empty(),
    }
}

fn slug(text: &str) -> String {
    slugify(&text.to_lowercase()).unwrap_or_else(|_| "untitled".to_owned())
}

/// The key of an entity that a text names. A slug that is too long for a key
/// is cut (REC-5).
fn key_of(prefix: &str, text: &str) -> String {
    short_entity_key(&format!("{prefix}:{}", slug(text)))
}

fn joined(first: &str, second: &str) -> String {
    format!("{first} • {second}")
}

fn with_prefix(key: &str, prefix: &str) -> String {
    match key.strip_prefix(prefix) {
        Some(rest) if rest.starts_with(':') => key.to_owned(),
        _ => format!("{prefix}:{key}"),
    }
}

fn without_prefix<'a>(value: &'a str, prefix: &str) -> &'a str {
    match value.split_once(':') {
        Some((found, rest)) if found.eq_ignore_ascii_case(prefix) => rest,
        _ => value,
    }
}

/// An entity that a caller named by its key, or an observation of the name.
fn named_entity(reference: &str) -> Value {
    let reference = reference.trim();
    let label = reference
        .split_once(':')
        .and_then(|(prefix, _)| EntityLabel::from_prefix(prefix));
    match label {
        Some(label) => json!({ "key": reference, "type": label.spec().name }),
        None => json!({
            "key": key_of("observation", reference),
            "type": "Observation",
        }),
    }
}

/// `json.dumps(value, sort_keys=True, separators=(",", ":"))`, byte for byte.
///
/// Saved record IDs hash this form, so it must not change.
fn reference_json(value: &Value) -> String {
    let mut out = String::new();
    write_reference_json(&mut out, value);
    out
}

fn write_reference_json(out: &mut String, value: &Value) {
    match value {
        Value::Number(number) => match number.as_f64().filter(|_| number.is_f64()) {
            Some(float) => write_reference_float(out, float),
            None => out.push_str(&number.to_string()),
        },
        Value::String(text) => write_reference_string(out, text),
        Value::Array(items) => {
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                write_reference_json(out, item);
            }
            out.push(']');
        }
        Value::Object(fields) => {
            let mut fields: Vec<_> = fields.iter().collect();
            fields.sort_unstable_by_key(|(key, _)| *key);
            out.push('{');
            for (index, (key, item)) in fields.into_iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                write_reference_string(out, key);
                out.push(':');
                write_reference_json(out, item);
            }
            out.push('}');
        }
        Value::Null => out.push_str("null"),
        Value::Bool(value) => out.push_str(if *value { "true" } else { "false" }),
    }
}

/// Python writes the shortest digits, with an exponent below 1e-4 and from 1e16.
fn write_reference_float(out: &mut String, float: f64) {
    let scientific = format!("{float:e}");
    let (digits, exponent) = scientific.split_once('e').unwrap_or((&scientific, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let written = if float == 0.0 || (-4..16).contains(&exponent) {
        write!(out, "{float:?}")
    } else {
        let sign = if exponent < 0 { '-' } else { '+' };
        write!(out, "{digits}e{sign}{:02}", exponent.abs())
    };
    written.expect("writing to a String cannot fail");
}

fn write_reference_string(out: &mut String, text: &str) {
    out.push('"');
    for character in text.chars() {
        match character {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            ' '..='~' => out.push(character),
            other => {
                for unit in other.encode_utf16(&mut [0; 2]) {
                    write!(out, "\\u{unit:04x}").expect("writing to a String cannot fail");
                }
            }
        }
    }
    out.push('"');
}
