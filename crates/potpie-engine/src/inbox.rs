//! The inbox operations: graph work that waits for an agent.
//!
//! Matches the `inbox_*` methods of `core/workbench_service.py`. The rules on
//! who may change an item are `INB-1` to `INB-4` in
//! `spec/rust-port/core-invariants.md`.

use potpie_core::claims::UtcMicros;
use potpie_core::ontology::ONTOLOGY_VERSION;
use potpie_core::protocol::requests::{
    InboxAddRequest, InboxClaimRequest, InboxCloseRequest, InboxListRequest,
    InboxMarkAppliedRequest, InboxMarkRejectedRequest, InboxShowRequest,
};
use potpie_core::protocol::results::{GraphInboxItem, GraphInboxResult};
use potpie_core::protocol::{BoundaryError, JsonMap, Timestamp};
use potpie_store::{
    InboxChange, InboxFilter, InboxItem, InboxRefusal, InboxStatus, InboxStep, InboxStore, PotId,
};

use crate::engine::{now_utc_micros, store_to_proto};

const WORKBENCH_CONTRACT_VERSION: &str = "v2";
/// How long one worker owns a claimed item before another may take over.
const LEASE_SECS: i64 = 1800;
const MAX_LISTED: i64 = 500;

type Outcome = Result<GraphInboxResult, BoundaryError>;

pub(crate) fn add(store: &dyn InboxStore, pot_id: &PotId, request: InboxAddRequest) -> Outcome {
    let mut created_by = request.created_by;
    if created_by.is_empty() {
        created_by.insert("surface".to_owned(), "cli".into());
    }
    let id = uuid::Uuid::new_v4().simple().to_string();
    let item = InboxItem {
        item_id: format!("graph-inbox:{}", &id[..12]),
        pot_id: pot_id.clone(),
        status: InboxStatus::Pending,
        summary: required(Some(&request.summary), "summary")?,
        details: clean(request.details.as_deref()),
        evidence: clean_all(&request.evidence),
        source_refs: clean_all(&request.source_refs),
        suspected_subgraphs: clean_all(&request.suspected_subgraphs),
        created_by,
        created_at: now_utc_micros(),
        claimed_by: None,
        claimed_at: None,
        claim_expires_at: None,
        closed_by: None,
        closed_at: None,
        linked_plan_id: None,
        linked_mutation_id: None,
        rejection_reason: None,
    };
    store.add_inbox_item(&item).map_err(store_to_proto)?;
    Ok(GraphInboxResult {
        item: Some(wire_item(item)?),
        recommended_next_action: Some(
            "Process with graph catalog/describe/read/search-entities, then \
             graph propose/commit, and close the inbox item."
                .to_owned(),
        ),
        ..answer(pot_id, "add", true)
    })
}

pub(crate) fn list(store: &dyn InboxStore, pot_id: &PotId, request: &InboxListRequest) -> Outcome {
    let filter = InboxFilter {
        statuses: statuses(&request.status)?,
        claimed_by: clean(request.claimed_by.as_deref()),
        suspected_subgraph: clean(request.suspected_subgraph.as_deref()),
        source_ref: clean(request.source_ref.as_deref()),
        since: request.since.map(|at| UtcMicros(at.utc_micros())),
        until: request.until.map(|at| UtcMicros(at.utc_micros())),
    };
    let limit = match request.limit {
        0 => 50,
        limit => limit.clamp(1, MAX_LISTED),
    };

    let mut filters = JsonMap::new();
    filters.insert("limit".to_owned(), limit.into());
    if !filter.statuses.is_empty() {
        let names: Vec<_> = filter.statuses.iter().map(|one| one.as_str()).collect();
        filters.insert("status".to_owned(), names.into());
    }
    for (name, value) in [
        ("claimed_by", filter.claimed_by.clone()),
        ("suspected_subgraph", filter.suspected_subgraph.clone()),
        ("source_ref", filter.source_ref.clone()),
        ("since", request.since.map(iso)),
        ("until", request.until.map(iso)),
    ] {
        if let Some(value) = value {
            filters.insert(name.to_owned(), value.into());
        }
    }

    let items = store
        .list_inbox_items(pot_id, &filter, limit as usize)
        .map_err(store_to_proto)?;
    Ok(GraphInboxResult {
        items: items.into_iter().map(wire_item).collect::<Result<_, _>>()?,
        filters,
        ..answer(pot_id, "list", true)
    })
}

pub(crate) fn show(store: &dyn InboxStore, pot_id: &PotId, request: &InboxShowRequest) -> Outcome {
    let item_id = required(Some(&request.item_id), "item_id")?;
    match store
        .get_inbox_item(pot_id, &item_id)
        .map_err(store_to_proto)?
    {
        Some(item) => Ok(GraphInboxResult {
            item: Some(wire_item(item)?),
            ..answer(pot_id, "show", true)
        }),
        None => Ok(missing(pot_id, "show", &item_id)),
    }
}

pub(crate) fn claim(
    store: &dyn InboxStore,
    pot_id: &PotId,
    request: &InboxClaimRequest,
) -> Outcome {
    let item_id = required(Some(&request.item_id), "item_id")?;
    let actor = required(request.claimed_by.as_deref(), "claimed_by")?;
    let now = now_utc_micros();
    let lease_end = UtcMicros(now.0 + LEASE_SECS * UtcMicros::MICROS_PER_SEC);
    let step = InboxStep::Claim { lease_end };
    let mut result = change(store, pot_id, "claim", &item_id, actor, now, step)?;
    if let (true, Some(item)) = (result.ok, &result.item) {
        result.detail = Some(format!(
            "claim leased to {} until {}",
            item.claimed_by.as_deref().unwrap_or_default(),
            lease_text(item)
        ));
        result.recommended_next_action = Some(
            "Use graph catalog/describe/read/search-entities before proposing a write.".to_owned(),
        );
    }
    Ok(result)
}

pub(crate) fn mark_applied(
    store: &dyn InboxStore,
    pot_id: &PotId,
    request: &InboxMarkAppliedRequest,
) -> Outcome {
    let item_id = required(Some(&request.item_id), "item_id")?;
    let actor = required(request.closed_by.as_deref(), "closed_by")?;
    let plan_id = clean(request.linked_plan_id.as_deref());
    let mutation_id = clean(request.linked_mutation_id.as_deref());
    if plan_id.is_none() && mutation_id.is_none() {
        return Err(invalid("--plan or --mutation is required"));
    }
    let step = InboxStep::Apply {
        plan_id,
        mutation_id,
    };
    let now = now_utc_micros();
    change(store, pot_id, "mark-applied", &item_id, actor, now, step)
}

pub(crate) fn mark_rejected(
    store: &dyn InboxStore,
    pot_id: &PotId,
    request: &InboxMarkRejectedRequest,
) -> Outcome {
    let item_id = required(Some(&request.item_id), "item_id")?;
    let actor = required(request.closed_by.as_deref(), "closed_by")?;
    let reason = required(request.rejection_reason.as_deref(), "rejection_reason")?;
    let step = InboxStep::Reject { reason };
    let now = now_utc_micros();
    change(store, pot_id, "mark-rejected", &item_id, actor, now, step)
}

pub(crate) fn close(
    store: &dyn InboxStore,
    pot_id: &PotId,
    request: &InboxCloseRequest,
) -> Outcome {
    let item_id = required(Some(&request.item_id), "item_id")?;
    let actor = required(request.closed_by.as_deref(), "closed_by")?;
    let plan_id = clean(request.linked_plan_id.as_deref());
    let mutation_id = clean(request.linked_mutation_id.as_deref());
    let reason = clean(request.rejection_reason.as_deref());
    if plan_id.is_none() && mutation_id.is_none() && reason.is_none() {
        return Err(invalid("--plan, --mutation, or --reason is required"));
    }
    let step = InboxStep::Close {
        plan_id,
        mutation_id,
        reason,
    };
    let now = now_utc_micros();
    change(store, pot_id, "close", &item_id, actor, now, step)
}

/// A refused change is an answer with `ok: false`, not an error.
fn change(
    store: &dyn InboxStore,
    pot_id: &PotId,
    action: &str,
    item_id: &str,
    actor: String,
    now: UtcMicros,
    step: InboxStep,
) -> Outcome {
    let change = InboxChange { actor, now, step };
    let Some((item, refusal)) = store
        .change_inbox_item(pot_id, item_id, &change)
        .map_err(store_to_proto)?
    else {
        return Ok(missing(pot_id, action, item_id));
    };
    let item = wire_item(item)?;
    let (detail, next_action) = match refusal {
        None => (None, None),
        Some(InboxRefusal::Final) => (
            Some(format!(
                "inbox item is {} and cannot be changed",
                item.status
            )),
            Some("Create a new inbox item if more graph work remains."),
        ),
        Some(InboxRefusal::Held) => (
            Some(format!(
                "inbox item is already claimed by '{}' until {}",
                item.claimed_by.as_deref().unwrap_or_default(),
                lease_text(&item)
            )),
            Some(
                "Pick another pending item with graph inbox list --status pending --json, \
                 or wait for the lease to expire.",
            ),
        ),
    };
    Ok(GraphInboxResult {
        item: Some(item),
        detail,
        recommended_next_action: next_action.map(str::to_owned),
        ..answer(pot_id, action, refusal.is_none())
    })
}

fn missing(pot_id: &PotId, action: &str, item_id: &str) -> GraphInboxResult {
    GraphInboxResult {
        detail: Some(format!("inbox item '{item_id}' was not found for this pot")),
        recommended_next_action: Some(
            "Run graph inbox list --json and use an item_id from the result.".to_owned(),
        ),
        ..answer(pot_id, action, false)
    }
}

/// A result that says nothing yet.
fn answer(pot_id: &PotId, action: &str, ok: bool) -> GraphInboxResult {
    GraphInboxResult {
        ok,
        pot_id: pot_id.0.clone(),
        action: action.to_owned(),
        item: None,
        items: Vec::new(),
        filters: JsonMap::new(),
        warnings: Vec::new(),
        detail: None,
        recommended_next_action: None,
        graph_contract_version: WORKBENCH_CONTRACT_VERSION.to_owned(),
        ontology_version: ONTOLOGY_VERSION.to_owned(),
    }
}

fn wire_item(item: InboxItem) -> Result<GraphInboxItem, BoundaryError> {
    let wire = |at: UtcMicros| Timestamp::from_utc_micros(at.0);
    Ok(GraphInboxItem {
        item_id: item.item_id,
        pot_id: item.pot_id.0,
        status: item.status.as_str().to_owned(),
        summary: item.summary,
        details: item.details,
        evidence: item.evidence,
        source_refs: item.source_refs,
        suspected_subgraphs: item.suspected_subgraphs,
        created_by: item.created_by,
        created_at: wire(item.created_at)
            .ok_or_else(|| invalid("the inbox item has a creation time out of range"))?,
        claimed_by: item.claimed_by,
        claimed_at: item.claimed_at.and_then(wire),
        claim_expires_at: item.claim_expires_at.and_then(wire),
        closed_by: item.closed_by,
        closed_at: item.closed_at.and_then(wire),
        linked_plan_id: item.linked_plan_id,
        linked_mutation_id: item.linked_mutation_id,
        rejection_reason: item.rejection_reason,
    })
}

fn lease_text(item: &GraphInboxItem) -> String {
    item.claim_expires_at
        .map_or_else(|| "an unbounded lease".to_owned(), iso)
}

/// Text for people and filters has a `T` where a timestamp field has a space.
fn iso(at: Timestamp) -> String {
    at.to_string().replacen(' ', "T", 1)
}

fn invalid(message: impl Into<String>) -> BoundaryError {
    BoundaryError::domain("validation_error", message)
}

/// Reads each value as a comma-separated list of status names.
fn statuses(values: &[String]) -> Result<Vec<InboxStatus>, BoundaryError> {
    let mut found = Vec::new();
    for name in values.iter().flat_map(|value| value.split(',')) {
        let name = name.trim().to_lowercase();
        if name.is_empty() {
            continue;
        }
        let status = InboxStatus::from_name(&name).ok_or_else(|| {
            invalid(format!(
                "unknown inbox status '{name}'; expected one of: {}",
                InboxStatus::ALL.map(InboxStatus::as_str).join(", ")
            ))
        })?;
        if !found.contains(&status) {
            found.push(status);
        }
    }
    Ok(found)
}

fn clean(value: Option<&str>) -> Option<String> {
    value
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_owned)
}

fn required(value: Option<&str>, field: &str) -> Result<String, BoundaryError> {
    clean(value).ok_or_else(|| invalid(format!("{field} is required")))
}

/// Trims each value, and drops the empty and the repeated ones.
fn clean_all(values: &[String]) -> Vec<String> {
    let mut seen = std::collections::HashSet::new();
    values
        .iter()
        .map(|value| value.trim())
        .filter(|value| !value.is_empty() && seen.insert(*value))
        .map(str::to_owned)
        .collect()
}
