//! The `record` operation: saves one project learning.
//!
//! Matches `DefaultGraphService.record` and `record_once`. The translation is
//! `REC-1` to `REC-4` in `spec/rust-port/core-invariants.md`.

use std::collections::{BTreeMap, BTreeSet};

use potpie_core::mutations::{
    validate_operation, MutationActor, MutationRisk, SemanticMutation, SemanticMutationRequest,
};
use potpie_core::ontology::{RecordType, GRAPH_CONTRACT_VERSION, ONTOLOGY_VERSION};
use potpie_core::record::{Record, RecordError, RECORD_APPROVER};
use potpie_protocol::requests::RecordRequest;
use potpie_protocol::results::RecordReceipt;
use potpie_protocol::{BoundaryError, JsonMap};
use potpie_store_api::PotId;
use serde_json::{json, Value};

use crate::service::Written;

/// A checked record and the write that saves it.
pub(crate) struct Prepared {
    record_id: String,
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
            allow_review_required: true,
            expected_subgraph_versions: BTreeMap::new(),
        },
        record_id,
        record_type,
    })
}

/// The receipt of a write. A refused write is an answer, not an error.
pub(crate) fn receipt(
    pot_id: &PotId,
    prepared: &Prepared,
    written: Result<Written, BoundaryError>,
) -> Result<RecordReceipt, BoundaryError> {
    let (written, refused) = match written {
        Ok(written) => (Some(written), None),
        Err(error) if matches!(&*error.code, "validation_error" | "idempotency_conflict") => {
            (None, Some(error))
        }
        Err(error) => return Err(error),
    };
    let operations = &prepared.request.operations;
    let subgraphs: BTreeSet<_> = operations
        .iter()
        .filter_map(|one| one.subgraph.as_deref())
        .collect();
    // A reused key is refused before the operations are classified, and an
    // invalid operation has no risk.
    let key_reused = refused
        .as_ref()
        .is_some_and(|error| error.code == "idempotency_conflict");
    let risk = operations
        .iter()
        .filter(|_| !key_reused)
        .filter_map(|one| validate_operation(0, one).ok())
        .max()
        .unwrap_or(MutationRisk::Low);

    let mut metadata = JsonMap::new();
    let mut put = |field: &str, value: Value| metadata.insert(field.to_owned(), value);
    let write = written.as_ref();
    put("plan_id", json!(write.and_then(|one| one.plan_id.as_ref())));
    put(
        "mutation_id",
        json!(write.and_then(|one| one.mutation_id.as_ref())),
    );
    put(
        "claim_keys",
        json!(write.map_or(&[][..], |one| &one.claim_keys)),
    );
    put("graph_contract_version", json!(GRAPH_CONTRACT_VERSION));
    put("ontology_version", json!(ONTOLOGY_VERSION));
    put("subgraph", json!(subgraphs.first()));
    put("subgraphs", json!(subgraphs));
    put("truth", json!(operations.first().and_then(|one| one.truth)));
    put("risk", json!(risk));
    put("auto_committed", json!(written.is_some()));

    let (status, applied) = match &written {
        Some(written) if written.replayed => ("duplicate", 0),
        Some(_) => ("recorded", operations.len()),
        None => ("rejected", 0),
    };
    Ok(RecordReceipt {
        pot_id: pot_id.as_str().to_owned(),
        record_type: prepared.record_type.spec().name.to_owned(),
        accepted: written.is_some(),
        record_id: Some(prepared.record_id.clone()),
        status: status.to_owned(),
        mutations_applied: applied as i64,
        detail: refused.map(|error| error.message),
        metadata,
    })
}

fn invalid(message: String) -> BoundaryError {
    BoundaryError::domain("validation_error", message)
}
