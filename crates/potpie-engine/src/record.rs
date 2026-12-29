//! The `record` operation: saves one project learning.
//!
//! Matches `DefaultGraphService.record` and `record_once`. The translation is
//! `REC-1` to `REC-4` in `spec/rust-port/core-invariants.md`.

use std::collections::{BTreeMap, BTreeSet};

use potpie_core::mutations::{
    validate_operation, MutationActor, MutationRisk, SemanticMutation, SemanticMutationRequest,
};
use potpie_core::ontology::{RecordType, GRAPH_CONTRACT_VERSION, ONTOLOGY_VERSION};
use potpie_core::protocol::requests::RecordRequest;
use potpie_core::protocol::results::RecordReceipt;
use potpie_core::protocol::{BoundaryError, JsonMap};
use potpie_core::record::{Record, RecordError, RECORD_APPROVER};
use potpie_store::PotId;
use serde_json::{json, Value};

use crate::plans::{claim_keys, End, Written};

/// A checked record and the write that saves it.
pub(crate) struct Prepared {
    record_id: String,
    /// The ID that it could have from before 2.1.0.
    pub earlier_id: Option<String>,
    record_type: RecordType,
    pub request: SemanticMutationRequest,
}

pub(crate) fn prepare(pot_id: &PotId, request: &RecordRequest) -> Result<Prepared, BoundaryError> {
    for (value, field) in [
        (&request.record_type, "record_type"),
        (&request.summary, "summary"),
    ] {
        if value.trim().is_empty() {
            return Err(invalid(format!("{field} is required")));
        }
    }
    let record_type = RecordType::from_name(&request.record_type).ok_or_else(|| {
        let allowed: BTreeSet<_> = RecordType::ALL.iter().map(|one| one.spec().name).collect();
        let allowed: Vec<_> = allowed.into_iter().collect();
        invalid(format!(
            "unsupported context record type '{}'; use one of: {}",
            request.record_type.trim().to_lowercase(),
            allowed.join(", ")
        ))
    })?;
    let record = Record {
        pot_id: pot_id.as_str(),
        record_type,
        summary: &request.summary,
        details: &request.details,
        scope: &request.scope,
        source_refs: &request.source_refs,
        idempotency_key: request.idempotency_key.as_deref(),
    };
    let operations = record.operations().map_err(|error| {
        let refused = invalid(error.to_string());
        match error {
            RecordError::Details { .. } => refused.next_action(
                "supply the field named above with `potpie record --detail <field>=<value>` \
                 (repeat --detail for more fields)",
            ),
            RecordError::BlankSourceRef => refused,
        }
    })?;
    let operations = operations
        .into_iter()
        .map(serde_json::from_value)
        .collect::<Result<Vec<SemanticMutation>, _>>()
        .map_err(|error| invalid(error.to_string()))?;
    let record_id = record.id();
    let named = |field| {
        let name = request.metadata.get(field).and_then(Value::as_str);
        name.map(str::trim)
            .filter(|name| !name.is_empty())
            .map(str::to_owned)
    };
    Ok(Prepared {
        request: SemanticMutationRequest {
            pot_id: pot_id.as_str().to_owned(),
            graph_contract_version: Some(GRAPH_CONTRACT_VERSION.to_owned()),
            operations,
            idempotency_key: Some(record_id.clone()),
            created_by: MutationActor {
                surface: named("surface").or_else(|| Some("agent".to_owned())),
                harness: named("harness"),
                user: named("user"),
            },
            approved_by: Some(RECORD_APPROVER.to_owned()),
            expected_subgraph_versions: BTreeMap::new(),
        },
        record_id,
        earlier_id: record.earlier_id(),
        record_type,
    })
}

/// The receipt of a write. A refused write is an answer, not an error.
pub(crate) fn receipt(pot_id: &PotId, prepared: &Prepared, written: Written) -> RecordReceipt {
    let (commit, refused, key_reused) = match written {
        Written::Ended(commit) => match commit.end {
            End::Landed { .. } => (Some(commit), None, false),
            End::Refused { detail, .. } => (None, Some(detail), false),
        },
        Written::Refused(refusal) => {
            let key_reused = refusal.code() == "idempotency_key_reused";
            (None, Some(refusal.into_detail()), key_reused)
        }
        // `prepare` approves every record.
        Written::Waiting(_) => (
            None,
            Some("the record waits for approval".to_owned()),
            false,
        ),
    };
    let operations = &prepared.request.operations;
    let subgraphs: BTreeSet<_> = operations
        .iter()
        .filter_map(|one| one.subgraph.as_deref())
        .collect();
    // A reused key is refused before the operations are classified, and an
    // invalid operation has no risk.
    let risk = operations
        .iter()
        .filter(|_| !key_reused)
        .filter_map(|one| validate_operation(0, one).ok())
        .max()
        .unwrap_or(MutationRisk::Low);

    let mut metadata = JsonMap::new();
    let mut put = |field: &str, value: Value| metadata.insert(field.to_owned(), value);
    let write = commit.as_ref();
    put("plan_id", json!(write.map(|one| &one.plan.plan_id)));
    put("mutation_id", json!(write.map(|one| &one.plan.mutation_id)));
    let keys = write.map(|one| claim_keys(&one.change));
    put("claim_keys", json!(keys.unwrap_or_default()));
    put("graph_contract_version", json!(GRAPH_CONTRACT_VERSION));
    put("ontology_version", json!(ONTOLOGY_VERSION));
    put("subgraph", json!(subgraphs.first()));
    put("subgraphs", json!(subgraphs));
    put("truth", json!(operations.first().and_then(|one| one.truth)));
    put("risk", json!(risk));
    put("auto_committed", json!(commit.is_some()));

    let (status, applied) = match &commit {
        Some(commit) if commit.is_new() => ("recorded", operations.len()),
        Some(_) => ("duplicate", 0),
        None => ("rejected", 0),
    };
    RecordReceipt {
        pot_id: pot_id.as_str().to_owned(),
        record_type: prepared.record_type.spec().name.to_owned(),
        accepted: commit.is_some(),
        record_id: Some(prepared.record_id.clone()),
        status: status.to_owned(),
        mutations_applied: applied as i64,
        detail: refused,
        metadata,
    }
}

fn invalid(message: String) -> BoundaryError {
    BoundaryError::domain("validation_error", message)
}
