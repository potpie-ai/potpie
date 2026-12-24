//! The record translation against the answers of the Python engine (REC-1 to
//! REC-4). `tests/contracts/test_record_reference.py` keeps them true.

use potpie_core::ontology::RecordType;
use potpie_core::record::Record;
use serde_json::{json, Value};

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
            Ok(operations) => json!({ "id": record.id(), "operations": operations }),
            Err(error) => json!({ "id": record.id(), "error": error.to_string() }),
        };
        assert_eq!(answer, case["answer"], "{}", case["name"]);
    }
}
