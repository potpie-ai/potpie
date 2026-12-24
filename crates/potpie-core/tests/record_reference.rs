//! The record translation against the answers of the Python engine (REC-1 to
//! REC-4). `tests/contracts/test_record_reference.py` keeps them true.

use potpie_core::claims::UtcMicros;
use potpie_core::mutations::{lower_semantic_request, MutationActor, SemanticMutationRequest};
use potpie_core::ontology::RecordType;
use potpie_core::record::{Record, RECORD_APPROVER};
use serde_json::{json, Map, Value};

/// The entities and claims that the operations write, unless one is invalid.
fn write(record: &Record, operations: &[Value]) -> Value {
    let now = UtcMicros::parse_iso8601("2026-01-02T03:04:05.000006+00:00").unwrap();
    let request = SemanticMutationRequest {
        pot_id: record.pot_id.to_owned(),
        graph_contract_version: None,
        operations: serde_json::from_value(json!(operations)).unwrap(),
        idempotency_key: Some(record.id()),
        created_by: MutationActor {
            surface: Some("agent".to_owned()),
            ..MutationActor::default()
        },
        approved_by: Some(RECORD_APPROVER.to_owned()),
        allow_review_required: true,
        expected_subgraph_versions: Default::default(),
    };
    let Ok(batch) = lower_semantic_request(&request, now) else {
        return Value::Null;
    };
    let entities = batch.entity_upserts.into_iter().map(|one| {
        let entity = json!({ "labels": one.labels, "properties": one.properties });
        (one.entity_key, entity)
    });
    let claims = batch.edge_upserts.into_iter().map(|one| {
        json!({
            "subject": one.from_entity_key,
            "predicate": one.edge_type,
            "object": one.to_entity_key,
            "properties": one.properties,
        })
    });
    json!({ "entities": entities.collect::<Map<_, _>>(), "claims": claims.collect::<Value>() })
}

#[test]
fn records_translate_as_the_reference_does() {
    let cases = include_str!("../../../tests/contracts/record_cases.json");
    let cases: Vec<Value> = serde_json::from_str(cases).unwrap();
    for case in cases {
        let given = &case["given"];
        let source_refs: Vec<String> =
            serde_json::from_value(given["source_refs"].clone()).unwrap();
        let record = Record {
            pot_id: given["pot_id"].as_str().unwrap(),
            record_type: RecordType::from_name(given["record_type"].as_str().unwrap()).unwrap(),
            summary: given["summary"].as_str().unwrap(),
            details: given["details"].as_object().unwrap(),
            scope: given["scope"].as_object().unwrap(),
            source_refs: &source_refs,
            idempotency_key: given["idempotency_key"].as_str(),
        };
        let answer = match record.operations() {
            Ok(operations) => json!({
                "id": record.id(),
                "write": write(&record, &operations),
                "operations": operations,
            }),
            Err(error) => json!({ "id": record.id(), "error": error.to_string() }),
        };
        assert_eq!(answer, case["answer"], "{}", case["name"]);
    }
}
