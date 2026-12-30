//! The journal operations: commits, restore previews and the journal's status.
//!
//! The rules are `JRN-4` to `JRN-8` in `spec/rust-port/core-invariants.md`. A
//! refusal is an answer with `ok: false`, a `status` and `reasons`.

use std::collections::{BTreeMap, BTreeSet};

use potpie_core::claims::UtcMicros;
use potpie_core::identity::{entity_record_id, sha256_hex};
use potpie_core::inspection::Walk;
use potpie_core::journal::{
    CommitHeader, JournalError, JournalState, RestoreMode, INVALID_JOURNAL,
};
use potpie_core::mutations::canonical_json_bytes;
use potpie_core::protocol::requests::{CommitShowRequest, CommitsRequest};
use potpie_core::protocol::results::GraphJournalResult;
use potpie_core::protocol::BoundaryError;
use potpie_store::delta::{record_change, Delta};
use potpie_store::restore::{AppliedRestore, CommitFilter, RestoreRequest};
use potpie_store::{GraphEntity, GraphStore, PotId, StoreError};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::engine::{now_utc_micros, store_to_proto, MAX_ANSWER_BYTES};
use crate::graph::ScopedGraph;

/// Names this runtime as the owner of its previews. They are stored with the pot.
const HOST: &str = "local";
const MAX_PREVIEW_CHANGES: usize = 100;

type Answer = Result<GraphJournalResult, BoundaryError>;

/// Turns a refusal into an answer. `code` replaces a refusal's general code.
fn answer(result: Result<Value, StoreError>, code: &str) -> Answer {
    let (code, message) = match result {
        Ok(Value::Object(document)) => return Ok(GraphJournalResult { document }),
        Ok(_) => unreachable!("a journal answer is an object"),
        Err(StoreError::Journal(refusal)) if refusal.code != INVALID_JOURNAL => {
            (refusal.code, refusal.message)
        }
        Err(StoreError::Journal(refusal)) => (code, refusal.message),
        Err(StoreError::Lifecycle(message)) => (code, message),
        Err(error) => return Err(store_to_proto(error)),
    };
    let refusal = json!({
        "ok": false,
        "status": code,
        "reasons": [{ "code": code, "message": message }],
    });
    answer(Ok(refusal), code)
}

fn invalid(message: &str) -> StoreError {
    StoreError::Journal(JournalError::new(INVALID_JOURNAL, message))
}

pub(crate) fn size(value: &impl Serialize) -> usize {
    serde_json::to_vec(value).map_or(usize::MAX, |bytes| bytes.len())
}

fn header(commit: &CommitHeader) -> Value {
    let mut header = json!(commit);
    header["committed_at"] = json!(commit.committed_at.to_iso8601());
    header["header_hash"] = json!(sha256_hex(&canonical_json_bytes(&header)));
    header
}

pub(crate) fn status(graph: &dyn GraphStore, pot_id: &PotId) -> Answer {
    let state = graph.journal_status(pot_id);
    let shown = state.map(|state| {
        json!({
            "ok": true,
            "capability": {
                "journal_supported": true,
                "rollback_supported": state.rollback_enabled,
                "durable": graph.is_durable(),
                "detail": (!graph.is_durable()).then_some("volatile"),
            },
            "state": state,
            "journal_protocol_version": 1,
        })
    });
    answer(shown, INVALID_JOURNAL)
}

pub(crate) fn disable_rollback(graph: &dyn GraphStore, pot_id: &PotId) -> Answer {
    let state = graph.disable_rollback(pot_id);
    let shown =
        state.map(|state| json!({ "ok": true, "state": state, "journal_capture_enabled": true }));
    answer(shown, INVALID_JOURNAL)
}

/// A listing reads the journal itself, so there is no index to make again.
pub(crate) fn rebuild(graph: &dyn GraphStore, pot_id: &PotId) -> Answer {
    let state = graph.journal_status(pot_id);
    let shown = state.map(|state| {
        let max_page_size = state.limits.max_page_size.min(200);
        json!({ "ok": true, "coverage": coverage(&state, max_page_size) })
    });
    answer(shown, INVALID_JOURNAL)
}

/// Where a listing goes on, and what it lists (JRN-8).
#[derive(Debug, PartialEq, Serialize, Deserialize)]
struct Cursor {
    pot: String,
    generation: String,
    filters: String,
    before: u64,
    /// The head when the first page was read.
    ceiling: u64,
    version: u32,
}

impl Cursor {
    fn encode(&self) -> String {
        let bytes = canonical_json_bytes(&json!(self));
        bytes.iter().map(|byte| format!("{byte:02x}")).collect()
    }

    fn decode(text: &str) -> Option<Self> {
        if text.len() > 4_000 || !text.len().is_multiple_of(2) || !text.is_ascii() {
            return None;
        }
        let byte = |at| u8::from_str_radix(&text[at..at + 2], 16).ok();
        let bytes: Option<Vec<_>> = (0..text.len()).step_by(2).map(byte).collect();
        serde_json::from_slice(&bytes?).ok()
    }
}

pub(crate) fn commits(graph: &ScopedGraph<'_>, request: &CommitsRequest) -> Answer {
    answer(list(graph, request), "invalid_history")
}

fn list(graph: &ScopedGraph<'_>, request: &CommitsRequest) -> Result<Value, StoreError> {
    let pot_id = graph.pot_id();
    let state = graph.store.journal_status(pot_id)?;
    let max_page_size = state.limits.max_page_size.min(200);
    let limit = usize::try_from(request.limit).unwrap_or(0);
    if !(1..=max_page_size).contains(&limit) {
        let message = format!("commit page size must be between 1 and {max_page_size}");
        return Err(invalid(&message));
    }
    let filters = json!([request.actor, request.origin, request.logical_key]);
    let mut cursor = Cursor {
        pot: pot_id.0.clone(),
        generation: state.generation.clone(),
        filters: sha256_hex(&canonical_json_bytes(&filters)),
        before: state.sequence + 1,
        ceiling: state.sequence,
        version: 1,
    };
    if let Some(text) = &request.cursor {
        let given = Cursor::decode(text).filter(|given| {
            let same = (&given.pot, &given.generation, &given.filters, given.version)
                == (&cursor.pot, &cursor.generation, &cursor.filters, 1);
            same && given.before <= given.ceiling && given.ceiling <= state.sequence
        });
        let message = "invalid commit cursor or filter/pot/generation mismatch";
        cursor = given.ok_or_else(|| invalid(message))?;
    }
    let page = graph.commits(&CommitFilter {
        before: Some(cursor.before),
        actor: request.actor.as_deref(),
        origin: request.origin.as_deref(),
        logical_key: request.logical_key.as_deref(),
        limit,
    })?;
    let mut next_before = page.next_before;
    let mut headers = Vec::with_capacity(page.commits.len());
    let mut bytes = 0;
    let mut last = None;
    for commit in &page.commits {
        let header = header(commit);
        bytes += size(&header);
        if last.is_some() && bytes > MAX_ANSWER_BYTES {
            next_before = last;
            break;
        }
        last = Some(commit.sequence);
        headers.push(header);
    }
    let next_cursor = next_before.map(|before| Cursor { before, ..cursor }.encode());
    Ok(json!({
        "ok": true,
        "headers": headers,
        "next_cursor": next_cursor,
        "coverage": coverage(&state, max_page_size),
    }))
}

/// A listing reads the journal itself, so nothing lags behind it.
fn coverage(state: &JournalState, max_page_size: usize) -> Value {
    json!({
        "head": state.head,
        "journal_generation": state.generation,
        "native_sequence": state.sequence,
        "coverage_start": state.coverage_start,
        "indexed_through": state.sequence,
        "indexing_lag": 0,
        "complete": true,
        "saved_plans_only": false,
        "resource_generation": state.resource_generation,
        "resource_operation_incomplete": state.resource_guard.is_some(),
        "max_page_size": max_page_size,
    })
}

pub(crate) fn commit_show(graph: &ScopedGraph<'_>, request: &CommitShowRequest) -> Answer {
    answer(detail(graph, request), "invalid_detail")
}

fn detail(graph: &ScopedGraph<'_>, request: &CommitShowRequest) -> Result<Value, StoreError> {
    let limit = usize::try_from(request.limit).unwrap_or(0);
    let offset = usize::try_from(request.offset);
    let (Ok(offset), 1..=200) = (offset, limit) else {
        return Err(invalid("invalid detail pagination"));
    };
    let found = graph.commit(&request.commit_id)?;
    let (commit, delta) =
        found.ok_or_else(|| invalid("commit is unavailable or outside coverage"))?;
    let changes = delta.changes(graph.pot_id(), offset, limit);
    let end = offset.saturating_add(limit);
    let shown = json!({
        "ok": true,
        "header": header(&commit),
        "changes": changes,
        "next_offset": (end < delta.len()).then_some(end),
        "display_context": claim_context(graph, &delta, offset, limit),
        "historical_view": "partial changed fields with recorded context",
    });
    if size(&shown) > MAX_ANSWER_BYTES {
        let message = "detail page exceeds byte limit; request a smaller record page";
        return Err(invalid(message));
    }
    Ok(shown)
}

/// What the claims of a page say. A change to a claim names only its fields.
///
/// The graph explorer draws a claim as an edge between the record IDs of its
/// ends, and names those ends from this context. An entity keeps the record ID
/// that it was stored with, which an upgraded home does not derive from its key.
fn claim_context(
    graph: &ScopedGraph<'_>,
    delta: &Delta,
    offset: usize,
    limit: usize,
) -> Vec<Value> {
    let entities = delta.entities.len();
    let first = offset.saturating_sub(entities);
    let end = offset.saturating_add(limit).saturating_sub(entities);
    let claims: Vec<_> = delta
        .claims
        .iter()
        .take(end)
        .skip(first)
        .filter_map(|change| change.shown())
        .collect();
    let keys: BTreeSet<&str> = claims
        .iter()
        .flat_map(|claim| [claim.subject_key.as_str(), claim.object_key.as_str()])
        .collect();
    let ends: BTreeMap<&str, Option<GraphEntity>> = keys
        .into_iter()
        .map(|key| (key, stored_entity(graph, delta, key)))
        .collect();
    let record_id = |key: &str| match ends.get(key) {
        Some(Some(entity)) => entity.record_id.clone(),
        _ => entity_record_id(graph.pot_id().as_str(), key),
    };
    let mut context = Vec::new();
    for claim in &claims {
        context.push(json!({
            "record_id": claim.record_id,
            "logical_key": claim.claim_key,
            "kind": "claim",
            "labels": [],
            "name": claim.fact.as_deref().unwrap_or_default(),
            "predicate": claim.predicate,
            "endpoint_record_ids": [record_id(&claim.subject_key), record_id(&claim.object_key)],
        }));
    }
    for (key, found) in &ends {
        let labels = found
            .as_ref()
            .map(|one| one.labels.clone())
            .unwrap_or_default();
        let name = found.as_ref().and_then(|one| one.properties.get("name"));
        context.push(json!({
            "record_id": record_id(key),
            "logical_key": key,
            "kind": "entity",
            "labels": labels,
            "name": name.and_then(Value::as_str).unwrap_or(key),
            "endpoint_record_ids": [],
        }));
    }
    context
}

/// The entity with `key` as this commit changed it, or as the pot holds it.
fn stored_entity(graph: &ScopedGraph<'_>, delta: &Delta, key: &str) -> Option<GraphEntity> {
    let mut changed = delta.entities.iter().filter_map(|change| change.shown());
    if let Some(found) = changed.find(|one| one.key.as_str() == key) {
        return Some(found.clone());
    }
    // A walk that follows no claim reaches only the entity itself.
    let walk = Walk::new(key, 1, "none", &[], 1, now_utc_micros());
    let slice = graph.neighborhood(&walk).ok()?;
    slice
        .entities
        .into_iter()
        .find(|one| one.key.as_str() == key)
}

pub(crate) fn preview(
    graph: &dyn GraphStore,
    pot_id: &PotId,
    actor: &str,
    now: UtcMicros,
    mode: RestoreMode,
    target_commit_id: &str,
    expected_head: &str,
) -> Answer {
    if target_commit_id.is_empty() || expected_head.is_empty() {
        let message = "A target commit and expected HEAD are required.";
        let refusal = JournalError::new("invalid_request", message);
        return answer(Err(refusal.into()), INVALID_JOURNAL);
    }
    let request = RestoreRequest {
        preview_id: format!("rollback-preview:{}", uuid::Uuid::new_v4().simple()),
        target_commit_id,
        expected_head,
        mode,
        actor,
        host: HOST,
        now,
    };
    let shown = show_preview(graph, pot_id, &request);
    answer(shown, "preview_rejected")
}

fn show_preview(
    graph: &dyn GraphStore,
    pot_id: &PotId,
    request: &RestoreRequest<'_>,
) -> Result<Value, StoreError> {
    let limits = graph.journal_status(pot_id)?.limits;
    let (preview, plan) = graph.create_restore_preview(pot_id, request)?;
    let affected = plan.patches.len();
    let most = MAX_PREVIEW_CHANGES.min(limits.max_detail_records);
    let patches = plan.patches.into_iter().take(most);
    let mut changes: Vec<_> = patches.map(record_change).collect();
    if size(&changes) > MAX_ANSWER_BYTES {
        changes.clear();
    }
    Ok(json!({
        "ok": true,
        "status": "ready",
        "preview": {
            "preview_id": preview.preview_id,
            "actor": preview.actor,
            "host": preview.host,
            "pot_id": preview.pot_id,
            "journal_generation": preview.journal_generation,
            "resource_generation": preview.resource_generation,
            "expected_head": preview.expected_head,
            "inverse_hash": preview.inverse_hash,
            "target_commit_ids": preview.target_commit_ids,
            "required_access": preview.required_access,
            "expires_at": preview.expires_at.to_iso8601(),
            "conflicts": [],
        },
        "changes": changes,
        "affected_record_count": affected,
        "changes_truncated": changes.len() < affected,
        "limits": limits,
    }))
}

pub(crate) fn apply(
    graph: &dyn GraphStore,
    pot_id: &PotId,
    actor: &str,
    now: UtcMicros,
    preview_id: &str,
) -> Result<AppliedRestore, StoreError> {
    graph.apply_restore_preview(pot_id, preview_id, actor, HOST, now)
}

pub(crate) fn applied(result: Result<AppliedRestore, StoreError>) -> Answer {
    let shown = result.map(|applied| {
        json!({
            "ok": true,
            "status": "committed",
            "commit": header(&applied.commit),
            "replayed": applied.replayed,
        })
    });
    answer(shown, "apply_rejected")
}
