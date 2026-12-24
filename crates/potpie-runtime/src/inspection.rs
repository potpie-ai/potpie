//! The `neighborhood`, `inspect` and `graph_slice` operations: the graph as
//! nodes and edges.
//!
//! The bounds and the order are `INS-1` to `INS-5` in
//! `spec/rust-port/core-invariants.md`.

use potpie_core::claims::{ClaimRow, UtcMicros};
use potpie_core::inspection::{Overview, Walk};
use potpie_core::mutations::display_properties;
use potpie_protocol::requests::{GraphSliceRequest, NeighborhoodRequest};
use potpie_protocol::results::{GraphEdge, GraphNode, GraphSlice};
use potpie_protocol::{BoundaryError, JsonMap};
use potpie_store_api::{GraphEntity, GraphInspection, PotId};
use serde_json::{json, Value};

use crate::service::{now_utc_micros, store_to_proto};

type Outcome = Result<GraphSlice, BoundaryError>;

pub(crate) fn neighborhood(
    graph: &impl GraphInspection,
    pot_id: &PotId,
    request: &NeighborhoodRequest,
) -> Outcome {
    if request.entity_key.trim().is_empty() {
        let message = "entity_key is required";
        return Err(BoundaryError::domain("validation_error", message));
    }
    let walk = Walk::new(
        &request.entity_key,
        request.depth,
        &request.direction,
        &request.predicates,
        request.limit,
        now_utc_micros(),
    );
    let slice = graph.neighborhood(pot_id, &walk).map_err(store_to_proto)?;
    Ok(wire_slice(pot_id, slice))
}

pub(crate) fn whole(
    graph: &impl GraphInspection,
    pot_id: &PotId,
    request: &GraphSliceRequest,
) -> Outcome {
    let view = Overview::new(request.include_invalidated, request.limit, now_utc_micros());
    let slice = graph.overview(pot_id, &view).map_err(store_to_proto)?;
    Ok(wire_slice(pot_id, slice))
}

fn wire_slice(pot_id: &PotId, slice: potpie_store_api::GraphSlice) -> GraphSlice {
    GraphSlice {
        pot_id: pot_id.as_str().to_owned(),
        nodes: slice.entities.into_iter().map(node).collect(),
        edges: slice.claims.into_iter().map(edge).collect(),
        truncated: slice.truncated,
    }
}

fn node(entity: GraphEntity) -> GraphNode {
    let properties = display_properties(entity.key.as_str(), &entity.properties);
    GraphNode {
        key: entity.key.0,
        labels: entity
            .labels
            .iter()
            .map(|label| label.spec().name.to_owned())
            .collect(),
        properties: properties.into_iter().collect(),
    }
}

fn edge(claim: ClaimRow) -> GraphEdge {
    let time = |at: Option<UtcMicros>| at.map(UtcMicros::to_iso8601);
    let mut properties: JsonMap = claim.properties.into_iter().collect();
    for (field, value) in [
        ("claim_key", json!(claim.claim_key)),
        ("record_id", json!(claim.record_id)),
        ("subgraph", json!(claim.subgraph)),
        ("truth", json!(claim.truth)),
        ("confidence", json!(claim.confidence)),
        ("description", json!(claim.description)),
        ("environment", json!(claim.environment)),
        ("fact", json!(claim.fact)),
        ("source_system", json!(claim.source_system)),
        ("source_ref", json!(claim.source_ref)),
        ("source_refs", json!(claim.source_refs)),
        ("valid_at", json!(time(claim.interval.valid_at))),
        ("valid_until", json!(time(claim.interval.valid_until))),
        ("observed_at", json!(time(claim.observed_at))),
        ("mutation_id", json!(claim.mutation_id)),
    ] {
        properties.insert(field.to_owned(), value);
    }
    properties.retain(|_, value| *value != Value::Null);
    GraphEdge {
        predicate: claim.predicate,
        from_key: claim.subject_key,
        to_key: claim.object_key,
        properties,
    }
}
