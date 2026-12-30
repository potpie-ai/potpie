# Graph rules and protocol

Use `potpie_core` to validate data without opening a store or starting an async runtime. The caller supplies timestamps and graph state.

| Input | Where to look |
| --- | --- |
| Entity name, provider ID, or content | `ontology::EntityLabel::spec` selects the identity rule. `identity::mint_entity_key` applies it. |
| Proposed changes | `mutations::validate_semantic_request` checks the request. `lower_semantic_request` produces the operations for a store. Neither persists a write. |
| A fact with history | `claims::ClaimRow` holds one incarnation. `claim_key` groups the history. `record_id` identifies a particular interval. |
| Source restrictions | `visibility::Allowed` checks attribution. The [example](https://github.com/potpie-ai/potpie/blob/main/crates/potpie-core/src/lib.rs) checks two source IDs against the same repository. |
| A snapshot | `snapshot::normalize_snapshot_v2` reads the export. `validate_snapshot_merge` checks it against existing data. |
| A passage citation | `document::ResourceId::parse` separates the document, section, chunk, and optional revision. |

## Protocol version 3

`protocol::Operation` maps each wire name to a request and result. `OperationSet::ENGINE` and `OperationSet::HOST` distinguish which side handles the call. `protocol::schema_document()` describes the catalog for tooling. Control messages such as `Handshake` use `RequestBody` directly.

Use `decode_request` with the operations the endpoint serves. Keep the original `Request` for `decode_response` so it can check the reply against the request. `BoundaryError::code` identifies the failure. Use `retry_posture` to decide whether to repeat the call. The text in `message` is for display.
