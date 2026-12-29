//! Behavior that the recorded reference decisions do not cover.

use std::borrow::Cow;

use potpie_core::protocol::requests::SearchRequest;
use potpie_core::protocol::{
    decode_request, decode_response, encode_failure, encode_success, is_extension_name,
    BoundaryError, Call, ErrorCategory, Operation, OperationRequest, OperationResult, OperationSet,
    Payload, Request, RequestBody, ResponseValue, Selector, Served,
};
use proptest::prelude::*;
use serde_json::{json, Value};

const ENGINE: Served = Served::catalog(OperationSet::ENGINE);

fn body(operation: &str, payload: &str) -> Vec<u8> {
    format!(
        r#"{{"protocol_version":3,"request_id":"r1","operation":"{operation}",
            "selector":{{"kind":"active","value":null}},"payload":{payload},
            "compatibility_ticket":null}}"#
    )
    .into_bytes()
}

fn code(answer: Result<Request, BoundaryError>) -> String {
    answer.expect_err("the request must be refused").code
}

fn request(payload: Payload) -> Request {
    Request::new(
        "r1",
        RequestBody::Operation(OperationRequest {
            selector: Selector::Active,
            call: Call::Catalog(payload),
            destructive_intent: None,
            compatibility_ticket: None,
        }),
    )
}

proptest! {
    #[test]
    fn integers_after_escaped_strings_must_fit_their_field(
        prefix in "(?s:.{0,40})", delta in -1024i128..=1024,
    ) {
        // The wide integer inside the quoted text is data, not a number.
        let text = serde_json::to_string(&format!("{prefix}\"18446744073709551616\\")).unwrap();
        for edge in [i128::from(i64::MIN), i128::from(i64::MAX), i128::from(u64::MAX)] {
            let id = edge + delta;
            let typed = format!(r#"{{"query":{text},"max_items":{id}}}"#);
            let free = format!(r#"{{"scope":{{"ids":[{text},{id}]}}}}"#);
            let signed = i64::try_from(id).is_ok();
            for (payload, fits) in [(typed, signed), (free, signed || u64::try_from(id).is_ok())] {
                let decoded = decode_request(&body("search", &payload), &ENGINE);
                if fits {
                    let encoded = serde_json::to_value(decoded.unwrap()).unwrap();
                    prop_assert_eq!(&encoded["payload"], &serde_json::from_str::<Value>(&payload).unwrap());
                } else {
                    prop_assert_eq!(code(decoded), "operation_payload_malformed");
                }
            }
        }
    }

    #[test]
    fn a_compact_request_round_trips_but_a_truncated_one_does_not(
        query in "(?s:.{0,100})", limit in any::<i64>(), cut in any::<usize>(),
    ) {
        let original = request(Payload::Search(SearchRequest {
            query, max_items: limit, ..Default::default()
        }));
        let encoded = serde_json::to_vec(&original).unwrap();
        prop_assert_eq!(decode_request(&encoded, &ENGINE).unwrap(), original);
        let truncated = &encoded[..cut % encoded.len()];
        prop_assert_eq!(code(decode_request(truncated, &ENGINE)), "request_envelope_malformed");
    }
}

#[test]
fn an_integer_over_64_bits_is_refused_and_never_rounded() {
    let refused = [
        r#"{"max_items": 9223372036854775808}"#,
        r#"{"scope": {"id": 18446744073709551616}}"#,
        r#"{"scope": {"id": [-9223372036854775809]}}"#,
        r#"{"scope": {"id": 1e999}}"#,
    ];
    for payload in refused {
        let answer = decode_request(&body("search", payload), &ENGINE);
        assert_eq!(code(answer), "operation_payload_malformed", "{payload}");
    }
    let kept = [
        r#"{"scope":{"id":18446744073709551615}}"#,
        r#"{"scope":{"id":-9223372036854775808}}"#,
        r#"{"scope":{"id":"99999999999999999999"}}"#,
        r#"{"scope":{"a\"1":"\\","id":0.10000000000000000555}}"#,
    ];
    for payload in kept {
        let request = decode_request(&body("search", payload), &ENGINE).unwrap();
        let written = serde_json::to_value(&request).unwrap();
        assert_eq!(
            written["payload"],
            serde_json::from_str::<Value>(payload).unwrap()
        );
    }
}

#[test]
fn a_body_that_is_not_json_is_a_malformed_envelope() {
    let mut trailing = body("search", "{}");
    trailing.extend_from_slice(b" {}");
    let invalid_utf8 = body("search", r#"{"query":"?"}"#)
        .into_iter()
        .map(|byte| if byte == b'?' { 0xff } else { byte })
        .collect();
    for document in [
        trailing,
        invalid_utf8,
        body("search", r#"{"scope":{"id":NaN}}"#),
        Vec::new(),
    ] {
        assert_eq!(
            code(decode_request(&document, &ENGINE)),
            "request_envelope_malformed"
        );
    }
}

#[test]
fn an_unknown_field_is_reported_before_a_wrong_value() {
    let payload = r#"{"max_items": "ten", "zeta": 1, "scope": {"zeta": 1}, "alpha": 1}"#;
    let error = decode_request(&body("search", payload), &ENGINE).unwrap_err();
    assert_eq!(error.code, "request_fields_unsupported");
    assert_eq!(error.details["fields"], json!(["alpha", "zeta"]));
}

#[test]
fn a_host_answers_only_what_it_serves() {
    let search_only = Served::catalog(OperationSet::EMPTY.with(Operation::Search));
    assert!(decode_request(&body("search", "{}"), &search_only).is_ok());
    assert_eq!(
        code(decode_request(&body("resolve", "{}"), &search_only)),
        "operation_unknown"
    );

    let extension = body("ext.acme.pot_update", r#"{"pot": {"any": "shape"}}"#);
    assert_eq!(
        code(decode_request(&extension, &search_only)),
        "operation_unknown"
    );
    let with_extension = Served {
        extensions: vec![Cow::Borrowed("ext.acme.pot_update")].into(),
        ..search_only
    };
    let decoded = decode_request(&extension, &with_extension).unwrap();
    assert_eq!(decoded.operation(), "ext.acme.pot_update");
    assert_eq!(
        serde_json::to_value(&decoded).unwrap()["payload"],
        json!({"pot": {"any": "shape"}})
    );
}

#[test]
fn extension_names_have_a_vendor_and_an_operation_in_lower_case() {
    for name in ["ext.acme.pot_update", "ext.a.b2"] {
        assert!(is_extension_name(name), "{name}");
    }
    for name in [
        "ext.acme",
        "ext.Acme.x",
        "ext.acme.",
        "ext.acme.a.b",
        "ext.2a.b",
        "host.acme.x",
    ] {
        assert!(!is_extension_name(name), "{name}");
    }
}

#[test]
fn a_reader_ignores_new_result_fields_and_fills_missing_ones() {
    let request = request(Payload::Repair(Default::default()));
    let answer = json!({
        "protocol_version": 3,
        "request_id": "r1",
        "outcome": {"ok": true, "value": {
            "pot_id": "p",
            "targets": ["edges"],
            "findings": [{"target": "edges", "count": 2, "added_later": true}],
            "added_later": {"a": 1},
        }},
    });
    let response = decode_response(answer.to_string().as_bytes(), &request).unwrap();
    let Ok(ResponseValue::Operation(OperationResult::Repair(report))) = response.outcome else {
        panic!("{response:?}");
    };
    assert_eq!((report.ok, report.status.as_str()), (true, "completed"));
    assert_eq!(report.findings[0].count, 2);

    let without_required = json!({
        "protocol_version": 3,
        "request_id": "r1",
        "outcome": {"ok": true, "value": {"pot_id": "p"}},
    });
    let error = decode_response(without_required.to_string().as_bytes(), &request).unwrap_err();
    assert_eq!(error.code, "response_result_malformed");
}

#[test]
fn responses_survive_a_round_trip() {
    let request = request(Payload::Search(SearchRequest {
        query: "why".into(),
        ..Default::default()
    }));
    let refusal = BoundaryError::new(ErrorCategory::Selection, "pot_not_found", "no such pot")
        .detail("pot", "p")
        .next_action("choose a pot");
    let answered = decode_response(&encode_failure(3, "r1", &refusal), &request).unwrap();
    assert_eq!(answered.outcome, Err(refusal));

    let wrong_result = encode_success(3, "r1", &json!({"unrelated": true})).unwrap();
    assert_eq!(
        decode_response(&wrong_result, &request).unwrap_err().code,
        "response_result_malformed"
    );
}
