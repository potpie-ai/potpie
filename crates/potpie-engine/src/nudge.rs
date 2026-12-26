//! The `nudge` operation: what an agent should hear at one moment of its work.
//!
//! The rules are `NDG-1` to `NDG-4` in `spec/rust-port/core-invariants.md`.

use std::collections::HashSet;
use std::sync::{Mutex, PoisonError};

use indexmap::IndexMap;
use potpie_core::nudge::{Action, Event};
use potpie_core::ontology::{GRAPH_CONTRACT_VERSION, ONTOLOGY_VERSION};
use potpie_core::protocol::requests::{NudgeRequest, ReadRequest};
use potpie_core::protocol::results::GraphNudgeResult;
use potpie_core::protocol::{BoundaryError, JsonMap};
use serde_json::{json, Value};

use crate::engine::ScopedPot;

const LOOK_ITEMS: i64 = 8;
const MAX_ITEMS: i64 = 50;
/// How many sessions are remembered, and how many items of each.
const MAX_SESSIONS: usize = 256;
const MAX_TOLD: usize = 10_000;

/// Parts of a scope that say where an item holds.
const PLACES: [&str; 7] = [
    "repo",
    "service",
    "file_path",
    "path",
    "environment",
    "language",
    "framework",
];

/// Who was told what since this engine started.
#[derive(Default)]
pub(crate) struct Told(Mutex<IndexMap<[String; 3], HashSet<String>>>);

impl Told {
    /// Takes the first `limit` of `keys` that this session has not heard, and
    /// remembers them.
    fn take_new(&self, session: [String; 3], keys: &[String], limit: usize) -> Vec<usize> {
        let mut sessions = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        // The session that was used last goes to the end.
        let mut told = sessions.shift_remove(&session).unwrap_or_default();
        if told.len() >= MAX_TOLD {
            told.clear();
        }
        let is_new = |at: &usize| !keys[*at].is_empty() && told.insert(keys[*at].clone());
        let taken = (0..keys.len()).filter(is_new).take(limit).collect();
        if sessions.len() >= MAX_SESSIONS {
            sessions.shift_remove_index(0);
        }
        sessions.insert(session, told);
        taken
    }
}

impl ScopedPot {
    pub(crate) fn nudge(&self, request: NudgeRequest) -> Result<GraphNudgeResult, BoundaryError> {
        for (name, value) in [
            ("event", &request.event),
            ("session_id", &request.session_id),
        ] {
            if value.trim().is_empty() {
                let message = format!("{name} is required");
                return Err(BoundaryError::domain("validation_error", message));
            }
        }
        let mut answer = GraphNudgeResult {
            ok: true,
            silent: true,
            event: request.event.clone(),
            pot_id: self.pot_id().as_str().to_owned(),
            inject_context: None,
            instruction: None,
            injected_keys: Vec::new(),
            views_read: Vec::new(),
            detail: None,
            graph_contract_version: GRAPH_CONTRACT_VERSION.to_owned(),
            ontology_version: ONTOLOGY_VERSION.to_owned(),
        };
        let Some(event) = Event::parse(&request.event) else {
            let known = Event::ALL.map(Event::as_str).join(", ");
            answer.ok = false;
            answer.detail = Some(format!(
                "unknown nudge event '{}'; known: {known}",
                request.event
            ));
            return Ok(answer);
        };
        event.as_str().clone_into(&mut answer.event);
        let looks = match event.action() {
            Action::Read(looks) => looks,
            Action::Say(instruction) => {
                answer.silent = false;
                answer.instruction = Some(instruction.to_owned());
                return Ok(answer);
            }
        };

        let mut scope = request.scope;
        if let Some(path) = request.path.filter(|path| !path.trim().is_empty()) {
            scope
                .entry("file_path".to_owned())
                .or_insert_with(|| json!(path));
        }
        let mut found = Vec::new();
        for look in looks {
            let read = self.read_view(ReadRequest {
                view: look.view.to_owned(),
                query: request.query.clone().filter(|_| look.takes_query),
                scope: scope.clone(),
                limit: LOOK_ITEMS,
                ..ReadRequest::default()
            })?;
            answer.views_read.push(look.view.to_owned());
            let items = read.items.into_iter();
            found.extend(items.map(|item| (look.view, item)));
        }
        let score = |item: &JsonMap| item.get("score").and_then(Value::as_f64).unwrap_or(0.0);
        found.sort_by(|(_, a), (_, b)| score(b).total_cmp(&score(a)));

        let keys: Vec<_> = found.iter().map(|(_, item)| item_key(item)).collect();
        let session = [
            answer.pot_id.clone(),
            self.actor().to_owned(),
            request.session_id,
        ];
        let limit = request.limit.clamp(1, MAX_ITEMS) as usize;
        let new = self.told().take_new(session, &keys, limit);
        if new.is_empty() {
            answer.detail = Some("nothing relevant that this session has not seen".to_owned());
            return Ok(answer);
        }
        let mut lines = vec!["Relevant project memory (Potpie graph):".to_owned()];
        lines.extend(new.iter().map(|&at| line(found[at].0, &found[at].1)));
        answer.silent = false;
        answer.inject_context = Some(lines.join("\n"));
        answer.injected_keys = new.into_iter().map(|at| keys[at].clone()).collect();
        Ok(answer)
    }
}

/// The claim behind an item. An entity stands for the first claim that led to
/// it, so the two ends of one claim are told once.
fn item_key(item: &JsonMap) -> String {
    let relations = item.get("relations").and_then(Value::as_array);
    let relations = relations.into_iter().flatten();
    let of_item = item
        .get("claim")
        .into_iter()
        .map(|claim| &claim["claim_key"]);
    let of_relations = relations.flat_map(|one| [&one["claim_key"], &one["claim"]["claim_key"]]);
    let keys = of_item
        .chain(item.get("claim_key"))
        .chain(of_relations)
        .chain(item.get("entity_key"));
    let mut keys = keys.filter_map(Value::as_str).filter(|key| !key.is_empty());
    keys.next().unwrap_or_default().to_owned()
}

/// One line that an agent can read and cite.
fn line(view: &str, item: &JsonMap) -> String {
    let text = |name: &str| {
        let text = item.get(name).and_then(Value::as_str).map(str::trim);
        text.filter(|text| !text.is_empty())
    };
    let shown = ["description", "summary", "fact", "entity_key"];
    let shown = shown.into_iter().find_map(text).unwrap_or_default();
    let places = PLACES.into_iter().filter_map(|name| {
        let nested = item.get("code_scope").and_then(|scope| scope.get(name));
        let place = text(name).or(nested.and_then(Value::as_str))?;
        Some(format!("{name}={place}"))
    });
    let mut about = places.collect::<Vec<_>>().join(", ");
    let source = item.get("source_refs").and_then(|refs| refs[0].as_str());
    if let Some(source) = source {
        if !about.is_empty() {
            about.push_str("; ");
        }
        about.push_str(&format!("src={source}"));
    }
    match about.is_empty() {
        true => format!("- [{view}] {shown}"),
        false => format!("- [{view}] {shown} ({about})"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// NDG-3.
    #[test]
    fn a_session_hears_nothing_twice_and_old_sessions_are_forgotten() {
        let told = Told::default();
        let session = |number: usize| ["pot".into(), "me".into(), number.to_string()];
        let keys = ["a", "", "b", "a", "c"].map(str::to_owned);
        assert_eq!(told.take_new(session(0), &keys, 2), [0, 2]);
        assert_eq!(told.take_new(session(0), &keys, 9), [4]);
        assert_eq!(told.take_new(session(1), &keys, 9), [0, 2, 4]);
        for number in 2..MAX_SESSIONS {
            told.take_new(session(number), &keys, 9);
        }
        // Session 1 was used longest ago, because session 0 came back.
        assert_eq!(told.take_new(session(0), &keys, 9), [0; 0]);
        told.take_new(session(MAX_SESSIONS), &keys, 9);
        assert_eq!(told.take_new(session(0), &keys, 9), [0; 0]);
        assert_eq!(told.take_new(session(1), &keys, 1), [0]);
        assert_eq!(told.0.lock().unwrap().len(), MAX_SESSIONS);
    }
}
