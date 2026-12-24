//! The crate against the frozen contract in `tests/contracts`.
//!
//! Each expected value was recorded from the Python reference or from a
//! released client, so none of them comes from this crate.

use std::path::PathBuf;

use potpie_protocol::{
    decode_request, schema_document, BoundaryError, OperationSet, Request, Served, Timestamp,
    CATALOG_FINGERPRINT,
};
use serde_json::{json, Value};

fn contract(name: &str) -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/contracts")
        .join(name);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|error| panic!("{path:?}: {error}"));
    serde_json::from_str(&text).unwrap()
}

fn served(host_operations: bool) -> Served {
    Served::catalog(if host_operations {
        OperationSet::ENGINE.union(OperationSet::HOST)
    } else {
        OperationSet::ENGINE
    })
}

fn decode(document: &Value, host_operations: bool) -> Result<Request, BoundaryError> {
    decode_request(document.to_string().as_bytes(), &served(host_operations))
}

fn entries(value: &Value) -> impl Iterator<Item = (&String, &Value)> {
    let entries = value.as_object().unwrap();
    assert!(!entries.is_empty());
    entries.iter()
}

#[test]
fn the_catalog_is_the_frozen_one_with_additions() {
    let (mut ours, frozen) = (
        schema_document(),
        contract("operation_schema_baseline.json"),
    );
    // Added after 2.1.0. A released reader ignores it.
    let mut needed = std::collections::BTreeMap::<String, Vec<&str>>::new();
    for (name, _) in entries(&frozen["operations"]) {
        let operation = ours["operations"][name].as_object_mut().unwrap();
        let access = operation.remove("required_access").unwrap();
        let access = access.as_str().unwrap().to_owned();
        needed.entry(access).or_default().push(name);
    }
    assert_eq!(
        needed["admin"],
        [
            "apply_preview",
            "disable_rollback",
            "host.grant_revoke",
            "host.grant_set",
            "import_snapshot",
            "rebuild_commits",
            "repair",
            "reset_context",
        ]
    );
    // A reader may do what changes nothing, and nothing else.
    for (name, operation) in entries(&frozen["operations"]) {
        let is_read = operation["safety"] == "shared_context_read" || name == "nudge";
        assert_eq!(needed["read"].contains(&name.as_str()), is_read, "{name}");
    }
    for section in ["operations", "types"] {
        for (name, expected) in entries(&frozen[section]) {
            assert_eq!(&ours[section][name], expected, "{section}.{name}");
        }
    }
    assert_eq!(ours, frozen);
}

#[test]
fn every_released_request_survives_a_round_trip() {
    for release in ["2.0.1", "2.0.2", "2.1.0"] {
        let recorded = contract(&format!("protocol_requests/potpie-{release}.json"));
        let requests = recorded["requests"].as_array().unwrap();
        assert!(!requests.is_empty());
        for sent in requests {
            let request = decode(sent, true)
                .unwrap_or_else(|error| panic!("{release} {}: {error:?}", sent["request_id"]));
            let written = serde_json::to_value(&request).unwrap();
            assert_eq!(decode(&written, true).unwrap(), request, "{release}");
            // 2.0.1 also sent the fields that equal their default.
            if release != "2.0.1" {
                assert_eq!(&written, sent, "{release}");
            }
        }
    }
    let current = contract("protocol_requests/potpie-2.1.0.json");
    assert_eq!(
        current["operation_catalog_fingerprint"],
        CATALOG_FINGERPRINT
    );
}

#[test]
fn every_request_a_managed_gateway_forwards_survives_a_round_trip() {
    let recorded = contract("protocol_requests/managed-gateway.json");
    let bodies = recorded["bodies"].as_array().unwrap();
    assert!(!bodies.is_empty());
    for body in bodies {
        let body = body.as_str().unwrap();
        let request = decode_request(body.as_bytes(), &served(true))
            .unwrap_or_else(|error| panic!("{body}: {error:?}"));
        assert_eq!(
            serde_json::to_value(&request).unwrap(),
            serde_json::from_str::<Value>(body).unwrap()
        );
    }
}

#[test]
fn every_field_accepts_what_the_reference_accepts() {
    let decisions = contract("protocol_requests/decisions.json");
    let recorded = contract("protocol_requests/potpie-2.1.0.json");
    for (operation, fields) in entries(&decisions["fields"]) {
        let base = recorded["requests"]
            .as_array()
            .unwrap()
            .iter()
            .find(|request| request["request_id"] == format!("{operation}:filled"))
            .unwrap();
        for (field, accepted) in entries(fields) {
            for (probe, value) in entries(&decisions["probes"]) {
                let mut document = base.clone();
                document["payload"][field] = value.clone();
                assert_eq!(
                    decode(&document, true).is_ok(),
                    accepted.as_array().unwrap().contains(&json!(probe)),
                    "{operation}.{field} given {probe}"
                );
            }
        }
    }
}

#[test]
fn every_envelope_gets_the_reference_answer() {
    let decisions = contract("protocol_requests/decisions.json");
    for (name, case) in entries(&decisions["cases"]) {
        let answer = decode(&case["document"], case["host_operations"] == true);
        match answer {
            Ok(request) => assert_eq!(
                serde_json::to_value(&request).unwrap(),
                case["request"],
                "{name}"
            ),
            Err(error) => {
                assert_eq!(
                    serde_json::to_value(&error).unwrap(),
                    case["error"],
                    "{name}"
                )
            }
        }
    }
}

#[test]
fn every_timestamp_reads_and_writes_as_in_the_reference() {
    let decisions = contract("protocol_requests/decisions.json");
    for (text, expected) in entries(&decisions["datetimes"]) {
        let written = Timestamp::parse(text).map(|timestamp| timestamp.to_string());
        assert_eq!(json!(written), *expected, "{text:?}");
    }
}
