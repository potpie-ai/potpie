//! The `catalog` and `describe` operations: what the graph workbench offers.
//!
//! The contract is `WB-1` and `WB-2` in `spec/rust-port/core-invariants.md`.

use potpie_core::ontology::{GRAPH_CONTRACT_VERSION, ONTOLOGY_VERSION};
use potpie_core::protocol::requests::{CatalogRequest, DescribeRequest};
use potpie_core::protocol::results::{DescribeResult, GraphCatalogResult};
use potpie_core::protocol::BoundaryError;
use potpie_core::workbench::{self, UnknownView};
use serde_json::json;

pub(crate) fn catalog(
    request: &CatalogRequest,
    match_mode: &str,
) -> Result<GraphCatalogResult, BoundaryError> {
    let catalog = workbench::catalog();
    Ok(GraphCatalogResult {
        views: catalog
            .views(request.subgraph.as_deref())
            .map_err(refusal)?,
        graph_contract_version: GRAPH_CONTRACT_VERSION.to_owned(),
        ontology_version: ONTOLOGY_VERSION.to_owned(),
        commands: catalog.commands.clone(),
        truth_classes: catalog.truth_classes.clone(),
        mutation_operations: catalog.mutation_operations.clone(),
        review_required_operations: catalog.review_required_operations.clone(),
        deferred_operations: catalog.deferred_operations.clone(),
        entity_types: catalog.entity_types.clone(),
        predicates: catalog.predicates.clone(),
        match_mode: match_mode.to_owned(),
        source_authorities: catalog.source_authorities.clone(),
        extensions: Default::default(),
    })
}

/// Describes one subgraph or named view, rejecting an empty or unknown selection.
pub fn describe(request: &DescribeRequest) -> Result<DescribeResult, BoundaryError> {
    if request.subgraph.trim().is_empty() {
        let message = "subgraph is required";
        return Err(BoundaryError::domain("validation_error", message));
    }
    let view = request.view.as_deref();
    let document = workbench::describe(&request.subgraph, view, request.include_examples);
    document
        .map(|document| DescribeResult { document })
        .map_err(refusal)
}

pub(crate) fn refusal(unknown: UnknownView) -> BoundaryError {
    let detail = unknown
        .did_you_mean
        .map(|view| json!({ "did_you_mean": view }));
    let mut error =
        BoundaryError::domain("validation_error", unknown.message).detail("detail", detail);
    error.recommended_next_action = unknown.next_action;
    error
}
