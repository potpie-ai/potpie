//! Reads the operations of a request and says everything that is wrong with
//! them.
//!
//! Enforces `MUT-2`, `MUT-3` and `MUT-6` to `MUT-9` from
//! `spec/rust-port/core-invariants.md`.

use serde::Serialize;
use serde_json::{Map, Value};

use crate::identity::{
    canonical_entity_key, entity_key_matches_label, entity_key_prefix, normalize_entity_key,
    short_entity_key, short_name, MAX_NAME_BYTES,
};
use crate::mutations::{op_risk, GraphEntityRef, MutationRisk, SemanticMutation};
use crate::ontology::{EdgeType, EntityLabel, SemanticMutationOp, TruthClass};
use crate::workbench::entity_type;

/// Effect of a validation finding on a proposed write.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    /// Reject the proposal.
    Error,
    /// Report the finding without blocking the write.
    Warning,
}

/// One thing that is wrong with a request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Issue {
    /// Stable rule identifier.
    pub code: &'static str,
    /// Explanation of the failed check.
    pub message: String,
    /// Whether the finding blocks the write.
    pub severity: Severity,
    /// Position of the offending operation, if known.
    pub op_index: Option<usize>,
}

impl Issue {
    /// Builds a blocking finding.
    pub fn error(code: &'static str, message: impl Into<String>, op_index: Option<usize>) -> Self {
        Self {
            code,
            message: message.into(),
            severity: Severity::Error,
            op_index,
        }
    }

    /// Returns whether this finding blocks the proposal.
    pub fn is_error(&self) -> bool {
        self.severity == Severity::Error
    }
}

/// The fields that belong to the request when it holds one operation only.
const REQUEST_FIELDS: [&str; 7] = [
    "graph_contract_version",
    "pot_id",
    "idempotency_key",
    "created_by",
    "expected_subgraph_versions",
    "operation",
    "op",
];

/// Other names for a field, in the order in which they count.
const OTHER_NAMES: [(&str, &[&str]); 8] = [
    ("op", &["operation"]),
    ("valid_from", &["valid_at"]),
    ("verb", &["verb_class"]),
    (
        "expected_entity_version",
        &["expected_version", "entity_version"],
    ),
    ("from_state", &["expected_state"]),
    ("to_state", &["state", "lifecycle_state"]),
    ("external_ids", &["identity_records"]),
    ("patch", &["properties", "changes"]),
];

/// The fields that take one value or a list of them.
const LISTS: [&str; 5] = [
    "evidence",
    "targets",
    "mentions",
    "target_claim_keys",
    "target_claim_record_ids",
];

/// Properties of an entity that only the engine writes.
const RESERVED: [&str; 7] = [
    "entity_key",
    "group_id",
    "uuid",
    "record_id",
    "retired",
    "created_at",
    "lifecycle_state",
];
const RESERVED_PREFIXES: [&str; 3] = ["prov_", "actor_", "provenance_"];

/// Reads the operations of `payload`: a list under `operations`, or one
/// operation in the payload itself. Every unreadable one gives an issue.
pub fn parse_operations(payload: &Map<String, Value>) -> Result<Vec<SemanticMutation>, Vec<Issue>> {
    let refuse = |message: &str| {
        Err(vec![Issue::error(
            "invalid_mutation_payload",
            message,
            None,
        )])
    };
    let single;
    let operations = match payload.get("operations").filter(|value| !value.is_null()) {
        Some(Value::Array(operations)) if operations.is_empty() => {
            return refuse("'operations' must not be empty");
        }
        Some(Value::Array(operations)) => operations.as_slice(),
        Some(_) => return refuse("'operations' must be a list"),
        None => {
            let name = ["operation", "op"]
                .iter()
                .find_map(|name| payload.get(*name));
            let Some(name) = name.filter(|name| !name.is_null()) else {
                return refuse(
                    "mutation payload must contain 'operations' (batch) or 'operation' (single)",
                );
            };
            let mut operation = payload.clone();
            operation.retain(|field, _| !REQUEST_FIELDS.contains(&field.as_str()));
            operation.insert("op".to_owned(), name.clone());
            single = [Value::Object(operation)];
            &single
        }
    };
    let mut parsed = Vec::with_capacity(operations.len());
    let mut issues = Vec::new();
    for (index, operation) in operations.iter().enumerate() {
        match parse_operation(operation) {
            Ok(mut operation) => {
                fit_names(&mut operation);
                parsed.push(operation)
            }
            Err(message) => issues.push(Issue::error(
                "invalid_mutation_payload",
                format!("operation {index}: {message}"),
                Some(index),
            )),
        }
    }
    if issues.is_empty() {
        Ok(parsed)
    } else {
        Err(issues)
    }
}

/// `MUT-9`: A name that is too long gets the form that an upgrade gives it
/// (`UPG-13`), so a caller that kept the full name of an older release writes
/// to the same record.
fn fit_names(op: &mut SemanticMutation) {
    let ends = [
        &mut op.subject,
        &mut op.object,
        &mut op.superseded_by,
        &mut op.actor,
    ];
    let ends = ends.into_iter().flatten();
    for one in ends.chain(&mut op.targets).chain(&mut op.mentions) {
        let key = canonical_entity_key(normalize_entity_key(&one.key));
        if key.len() > MAX_NAME_BYTES {
            one.key = short_entity_key(&key);
        }
    }
    for name in [&mut op.environment, &mut op.subgraph]
        .into_iter()
        .flatten()
    {
        if name.len() > MAX_NAME_BYTES {
            *name = short_name(name);
        }
    }
}

fn parse_operation(raw: &Value) -> Result<SemanticMutation, String> {
    let raw = raw.as_object().ok_or("must be an object")?;
    let mut fields: Map<String, Value> = raw
        .iter()
        .filter(|(_, value)| !value.is_null())
        .map(|(field, value)| (field.clone(), value.clone()))
        .collect();
    for (name, others) in OTHER_NAMES {
        for other in others {
            // A patch is under `properties` only when the operation is one.
            let is_other =
                *other != "properties" || fields.get("op") == Some(&Value::from("patch_entity"));
            if !is_other {
                continue;
            }
            if let Some(value) = fields.remove(*other) {
                fields.entry(name).or_insert(value);
            }
        }
    }
    if !fields.contains_key("op") {
        return Err("is missing 'op'".to_owned());
    }
    for list in LISTS {
        if let Some(value) = fields.get_mut(list).filter(|value| !value.is_array()) {
            *value = Value::Array(vec![value.take()]);
        }
    }
    if let Some(Value::Object(extra)) = fields.get("extra") {
        if let Some(field) = extra.keys().find(|field| field.starts_with('_')) {
            return Err(format!("extra key {field:?} is reserved for the engine"));
        }
    }
    serde_json::from_value(Value::Object(fields)).map_err(|error| error.to_string())
}

/// Everything that is wrong with one operation, and its risk (`MUT-6`).
pub fn check_operation(index: usize, op: &SemanticMutation) -> (Vec<Issue>, MutationRisk) {
    let mut check = Check {
        op,
        index,
        issues: Vec::new(),
    };
    check.run();
    (check.issues, op_risk(op.op, op.truth))
}

struct Check<'a> {
    op: &'a SemanticMutation,
    index: usize,
    issues: Vec<Issue>,
}

impl Check<'_> {
    fn err(&mut self, code: &'static str, message: impl Into<String>) {
        self.issues
            .push(Issue::error(code, message, Some(self.index)));
    }

    fn warn(&mut self, code: &'static str, message: impl Into<String>) {
        self.issues.push(Issue {
            severity: Severity::Warning,
            ..Issue::error(code, message, Some(self.index))
        });
    }

    fn run(&mut self) {
        use SemanticMutationOp as Op;
        let op = self.op;
        if op.confidence.is_some_and(|one| !(0.0..=1.0).contains(&one)) {
            self.err("bad_confidence", "confidence must be between 0.0 and 1.0");
        }
        if let Some(field) = op.extra.keys().find(|field| field.starts_with('_')) {
            let message = format!("extra key {field:?} is reserved for the engine");
            self.err("reserved_extra", message);
        }
        for (name, field) in [(&op.environment, "environment"), (&op.subgraph, "subgraph")] {
            self.length(name.as_deref().unwrap_or_default(), field);
        }
        self.entity(op.object.as_ref(), "object");
        self.entity(op.superseded_by.as_ref(), "superseded_by");
        self.entity(op.actor.as_ref(), "actor");
        for one in &op.targets {
            self.entity(Some(one), "targets");
        }
        for one in &op.mentions {
            self.entity(Some(one), "mentions");
        }
        match &op.subject {
            Some(subject) => self.entity(Some(subject), "subject"),
            None if op.op == Op::AppendEvent => {}
            None => self.err("missing_entity", "subject entity is required for this op"),
        }
        match op.op {
            Op::UpsertEntity => {}
            Op::LinkEntities | Op::AssertClaim => self.claim(),
            Op::AppendEvent => self.event(),
            Op::EndRelationValidity | Op::RetractClaim => self.retraction(),
            Op::SupersedeClaim => self.supersession(),
            Op::MergeDuplicateEntities => self.merge(),
            Op::PatchEntity => self.patch(),
            Op::TransitionState => self.transition(),
        }
    }

    /// `MUT-9`.
    fn length(&mut self, name: &str, what: &str) {
        if name.len() > MAX_NAME_BYTES {
            let message = format!(
                "{what} has {} bytes; a name has at most {MAX_NAME_BYTES}",
                name.len()
            );
            self.err("name_too_long", message);
        }
    }

    /// `MUT-3`, and `MUT-7` for the properties.
    fn entity(&mut self, entity: Option<&GraphEntityRef>, role: &str) {
        let Some(entity) = entity else { return };
        let key = normalize_entity_key(&entity.key);
        if key.is_empty() {
            return self.err("missing_entity", format!("{role} entity has no key"));
        }
        self.length(&canonical_entity_key(key), &format!("{role} key"));
        let label = label_of(entity);
        match (entity.entity_type, label) {
            (Some(declared), _) if !entity_key_matches_label(key, declared) => {
                let message =
                    format!("{role} key {key:?} does not have the key prefix of {declared:?}");
                self.err("key_prefix_mismatch", message);
            }
            (None, None) => {
                let message = format!(
                    "{role} key {key:?} does not start with the prefix of an entity type, \
                     such as 'service:'"
                );
                self.err("unknown_entity_type", message);
            }
            _ => {}
        }
        let has_states = label.is_some_and(|label| !Lifecycle::of(label).states.is_empty());
        let reserved: Vec<_> = entity
            .properties
            .keys()
            .filter(|name| {
                RESERVED.contains(&name.as_str())
                    || RESERVED_PREFIXES.iter().any(|one| name.starts_with(one))
                    || (has_states && *name == "status")
            })
            .collect();
        if !reserved.is_empty() {
            let message = format!(
                "{role} properties {reserved:?} are managed by the engine and cannot be written; \
                 lifecycle changes use transition_state"
            );
            self.err("reserved_entity_property", message);
        }
    }

    /// The predicate of the operation, if it names a known one.
    fn predicate(&mut self, is_required: bool) -> Option<EdgeType> {
        let name = self.op.predicate.as_deref().unwrap_or_default().trim();
        if name.is_empty() {
            if is_required {
                self.err("missing_predicate", "this op requires a 'predicate'");
            }
            return None;
        }
        let known = EdgeType::from_name(&name.to_ascii_uppercase());
        if known.is_none() {
            let message = format!("predicate {name:?} is not a known edge type");
            self.err("unknown_predicate", message);
        }
        known
    }

    fn ends(&mut self, edge: EdgeType, from: Option<&GraphEntityRef>, to: Option<&GraphEntityRef>) {
        let label = |entity: Option<&GraphEntityRef>| label_of(entity?);
        if let (Some(from), Some(to)) = (label(from), label(to)) {
            if !edge.allows_endpoints(from, to) {
                let name = edge.spec().name;
                let message = format!("{name} does not allow {from:?} -> {to:?}");
                self.err("invalid_endpoints", message);
            }
        }
    }

    /// `MUT-2`.
    fn evidence(&mut self) {
        let truth = self.op.truth.unwrap_or(TruthClass::AgentClaim);
        if !truth.requires_strong_evidence() {
            return;
        }
        let name = truth.as_str();
        if self.op.evidence.is_empty() {
            let message = format!(
                "a '{name}' claim asserts an objective fact and must carry evidence; use a \
                 low-authority truth class (agent_claim) for an ungrounded claim"
            );
            self.err("missing_evidence", message);
        } else if !crate::mutations::check_evidence_gate(truth, &self.op.evidence) {
            let message = format!(
                "a '{name}' claim should name evidence with a strong authority, such as \
                 repository_metadata or ci_run"
            );
            self.warn("weak_evidence", message);
        }
    }

    fn reason(&mut self) {
        if self.op.reason.is_none() {
            self.err(
                "missing_reason",
                "this op requires a reason for audit history",
            );
        }
    }

    fn description(&mut self) {
        if self.op.description.is_none() {
            self.warn(
                "missing_description",
                "the write has no description; retrieval depends on one written for search",
            );
        }
    }

    fn claim(&mut self) {
        let op = self.op;
        match (&op.object, &op.value) {
            (None, None) => self.err(
                "missing_object",
                "claim op requires an 'object' entity or a 'value'",
            ),
            (Some(_), Some(_)) => self.err(
                "ambiguous_object",
                "claim op accepts either an 'object' entity or a 'value', not both",
            ),
            _ => {}
        }
        if let Some(edge) = self.predicate(true) {
            self.ends(edge, op.subject.as_ref(), op.object.as_ref());
        }
        self.evidence();
        self.description();
    }

    fn event(&mut self) {
        let op = self.op;
        let unnamed = GraphEntityRef::minted("activity:unnamed".to_owned(), EntityLabel::Activity);
        let subject = op.subject.as_ref().unwrap_or(&unnamed);
        if label_of(subject).is_some_and(|label| label != EntityLabel::Activity) {
            self.err(
                "invalid_endpoints",
                "append_event subject must be an Activity",
            );
        } else {
            self.ends(EdgeType::Performed, op.actor.as_ref(), Some(subject));
            for one in &op.targets {
                self.ends(EdgeType::Touched, Some(subject), Some(one));
            }
            for one in &op.mentions {
                self.ends(EdgeType::Mentions, Some(subject), Some(one));
            }
        }
        if op.verb.is_none() {
            self.err(
                "missing_verb",
                "append_event requires a 'verb' (verb_class)",
            );
        }
        if op.actor.is_none() && op.targets.is_empty() && op.mentions.is_empty() {
            self.err(
                "empty_event",
                "append_event requires at least one of 'actor', 'targets', or 'mentions'; an \
                 event with none writes no claim and would never appear on the timeline",
            );
        }
        self.description();
    }

    fn retraction(&mut self) {
        let op = self.op;
        let ends_relation = op.op == SemanticMutationOp::EndRelationValidity;
        let edge = self.predicate(ends_relation);
        if op.object.is_none() && (ends_relation || op.predicate.is_some()) {
            self.err(
                "missing_object",
                "a correction with a 'predicate' requires an 'object' entity",
            );
        }
        if let Some(edge) = edge {
            self.ends(edge, op.subject.as_ref(), op.object.as_ref());
        }
        if op.reason.is_none() {
            self.warn(
                "missing_reason",
                "retraction has no 'reason'; recording one aids audit",
            );
        }
    }

    fn supersession(&mut self) {
        let op = self.op;
        if op.object.is_none() {
            self.err("missing_entity", "object entity is required for this op");
        }
        if op.superseded_by.is_none() {
            let message = "superseded_by entity is required for this op";
            self.err("missing_entity", message);
        }
        if let Some(edge) = self.predicate(true) {
            self.ends(edge, op.subject.as_ref(), op.object.as_ref());
            self.ends(edge, op.subject.as_ref(), op.superseded_by.as_ref());
        }
        if let (Some(from), Some(until)) = (op.valid_from, op.valid_until) {
            if from != until {
                self.err(
                    "claim_lifecycle_conflict",
                    "supersede valid_from and valid_until must name the same cutover; use \
                     separate operations for a gap",
                );
            }
        }
        self.reason();
        self.evidence();
        self.description();
    }

    fn merge(&mut self) {
        let op = self.op;
        match (&op.subject, &op.object) {
            (Some(subject), Some(object)) => {
                if normalize_entity_key(&subject.key) == normalize_entity_key(&object.key) {
                    self.err(
                        "self_merge",
                        "merge_duplicate_entities requires two distinct entity keys",
                    );
                } else if label_of(subject) != label_of(object) {
                    self.err(
                        "merge_type_mismatch",
                        "merge_duplicate_entities requires subject and object to have the same \
                         entity type",
                    );
                }
            }
            (_, None) => self.err("missing_entity", "object entity is required for this op"),
            _ => {}
        }
        if op.merge_ids().is_none() {
            self.err(
                "missing_external_ids",
                "merge_duplicate_entities requires external_ids or extra.external_ids for audit",
            );
        }
        self.reason();
        self.description();
    }

    fn patch(&mut self) {
        let op = self.op;
        let Some(label) = op.subject.as_ref().and_then(label_of) else {
            return;
        };
        if op.patch.is_empty() {
            return self.err(
                "missing_patch",
                "patch_entity requires a non-empty 'patch' object",
            );
        }
        let allowed = names(label, "patchable_properties");
        for (field, value) in &op.patch {
            if ["lifecycle_state", "status", "state"].contains(&field.as_str()) {
                self.err(
                    "state_patch_not_allowed",
                    "state fields must use transition_state so lifecycle history is preserved",
                );
            } else if !allowed.contains(&field.as_str()) {
                let message = format!(
                    "{label:?} does not allow patching field {field:?}; allowed: {}",
                    allowed.join(", ")
                );
                self.err("patch_field_not_allowed", message);
            } else if field == "description" && !is_searchable(value) {
                self.err(
                    "weak_description",
                    "patch_entity description must be written for search: at least six words \
                     and 40 characters",
                );
            }
        }
        self.entity_version();
    }

    fn transition(&mut self) {
        let op = self.op;
        let Some(label) = op.subject.as_ref().and_then(label_of) else {
            return;
        };
        let lifecycle = Lifecycle::of(label);
        if lifecycle.states.is_empty() {
            let message = format!("{label:?} does not declare lifecycle states");
            return self.err("lifecycle_not_declared", message);
        }
        for (state, missing, invalid, field) in [
            (
                &op.from_state,
                "missing_from_state",
                "invalid_from_state",
                "from_state",
            ),
            (
                &op.to_state,
                "missing_to_state",
                "invalid_to_state",
                "to_state",
            ),
        ] {
            match state {
                None => self.err(missing, format!("transition_state requires '{field}'")),
                Some(state) if !lifecycle.states.contains(&state.as_str()) => {
                    let message = format!(
                        "{label:?} state {state:?} is not declared; allowed: {}",
                        lifecycle.states.join(", ")
                    );
                    self.err(invalid, message);
                }
                Some(_) => {}
            }
        }
        if let (Some(from), Some(to)) = (&op.from_state, &op.to_state) {
            let next = lifecycle.after(from);
            if !next.contains(&to.as_str()) {
                let allowed = match next.is_empty() {
                    true => "(none)".to_owned(),
                    false => next.join(", "),
                };
                let message = format!(
                    "{label:?} cannot transition {from:?} -> {to:?}; allowed from {from:?}: \
                     {allowed}"
                );
                self.err("invalid_state_transition", message);
            }
        }
        self.reason();
        self.entity_version();
    }

    fn entity_version(&mut self) {
        if self.op.expected_entity_version.is_none() {
            self.warn(
                "missing_expected_entity_version",
                "the op has no expected_entity_version; commit still checks the version of the pot",
            );
        }
    }
}

/// The type of an entity: the declared one, or the one its key names.
pub(crate) fn label_of(entity: &GraphEntityRef) -> Option<EntityLabel> {
    entity.entity_type.or_else(|| {
        entity_key_prefix(normalize_entity_key(&entity.key)).and_then(EntityLabel::from_prefix)
    })
}

fn is_searchable(description: &Value) -> bool {
    let words: Vec<_> = description
        .as_str()
        .unwrap_or_default()
        .split_whitespace()
        .collect();
    words.len() >= 6 && words.join(" ").chars().count() >= 40
}

fn names(label: EntityLabel, field: &str) -> Vec<&'static str> {
    let listed = entity_type(label.spec().name).and_then(|one| one.get(field)?.as_array());
    let listed = listed.into_iter().flatten();
    listed.filter_map(Value::as_str).collect()
}

/// The states that the contract gives an entity type.
struct Lifecycle {
    label: EntityLabel,
    states: Vec<&'static str>,
}

impl Lifecycle {
    fn of(label: EntityLabel) -> Self {
        Self {
            label,
            states: names(label, "lifecycle_states"),
        }
    }

    fn after(&self, state: &str) -> Vec<&'static str> {
        let next = entity_type(self.label.spec().name)
            .and_then(|one| one.get("lifecycle_transitions")?.get(state)?.as_array());
        let next = next.into_iter().flatten();
        next.filter_map(Value::as_str).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn codes(payload: Value) -> Vec<(&'static str, Option<usize>)> {
        let payload = payload.as_object().unwrap();
        let operations = match parse_operations(payload) {
            Ok(operations) => operations,
            Err(issues) => return issues.iter().map(|one| (one.code, one.op_index)).collect(),
        };
        let checked = operations.iter().enumerate();
        let issues = checked.flat_map(|(index, op)| check_operation(index, op).0);
        issues
            .filter(Issue::is_error)
            .map(|one| (one.code, one.op_index))
            .collect()
    }

    #[test]
    fn one_operation_or_a_list_reads_the_same_with_every_name() {
        let single = json!({
            "pot_id": "p", "operation": "transition_state", "subject": "decision:use-lmdb",
            "expected_state": "proposed", "state": "accepted", "reason": "agreed"
        });
        let listed = json!({"operations": [{
            "op": "transition_state", "subject": {"key": "decision:use-lmdb"},
            "from_state": "proposed", "to_state": "accepted", "reason": "agreed", "object": null
        }]});
        let read = |payload: &Value| parse_operations(payload.as_object().unwrap()).unwrap();
        assert_eq!(read(&single), read(&listed));
        assert_eq!(codes(listed), []);

        let claim = json!({
            "op": "assert_claim", "subject": "service:web", "predicate": "OWNED_BY",
            "object": "team:core", "evidence": "CODEOWNERS", "valid_at": "2026-01-01T00:00:00Z"
        });
        let claim = &read(&claim)[0];
        assert_eq!(claim.evidence[0].source_ref, "CODEOWNERS");
        assert!(claim.valid_from.is_some());
        // Without an offset, nobody knows which moment this is.
        let vague = json!({
            "op": "retract_claim", "subject": "service:web", "valid_until": "2026-01-01T00:00:00"
        });
        assert_eq!(codes(vague), [("invalid_mutation_payload", Some(0))]);
        assert_eq!(codes(json!({})), [("invalid_mutation_payload", None)]);
    }

    #[test]
    fn every_problem_of_every_operation_is_reported() {
        let found = codes(json!({"operations": [
            {"op": "assert_claim", "subject": "team:core", "predicate": "OWNED_BY",
             "object": "service:web", "truth": "authoritative_fact", "confidence": 2},
            {"op": "upsert_entity", "subject": "service:fine"},
            {"op": "upsert_entity", "subject": {"key": "decision:a", "type": "Service",
             "properties": {"record_id": "mine"}}},
            {"op": "append_event", "subject": "service:web"},
            {"op": "merge_duplicate_entities", "subject": "service:a", "object": "team:b"},
            {"op": "patch_entity", "subject": "service:a",
             "patch": {"status": "x", "port": 1, "description": "too short"}},
            {"op": "transition_state", "subject": "decision:a", "from_state": "rejected",
             "to_state": "accepted", "reason": "again"},
        ]}));
        let expected = [
            ("bad_confidence", 0),
            ("invalid_endpoints", 0),
            ("missing_evidence", 0),
            ("key_prefix_mismatch", 2),
            ("reserved_entity_property", 2),
            ("invalid_endpoints", 3),
            ("missing_verb", 3),
            ("empty_event", 3),
            ("merge_type_mismatch", 4),
            ("missing_external_ids", 4),
            ("missing_reason", 4),
            ("weak_description", 5),
            ("patch_field_not_allowed", 5),
            ("state_patch_not_allowed", 5),
            ("invalid_state_transition", 6),
        ];
        assert_eq!(found, expected.map(|(code, index)| (code, Some(index))));
    }
}
