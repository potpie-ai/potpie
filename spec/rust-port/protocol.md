# Wire protocol v3

`crates/potpie-protocol` owns this contract for the engine, the daemon, the CLI and managed hosts. The reference is `potpie/runtime/codec.py`. Where this page and a recorded reference decision disagree, the record wins.

## The catalog is frozen at the 2.1.0 release

`tests/contracts/operation_schema_baseline.json` is the catalog: 49 engine operations and 13 host operations. Potpie 2.1.0 publishes the same document. The Rust crate exports its schema in the same format, and a test requires the two to be equal.

The three daemon controls (`daemon.handshake`, `daemon.status`, `daemon.shutdown`) are not catalog entries. Their shape changes only with a protocol version.

An extension is named `ext.<vendor>.<operation>`, in lower case. The crate defines the boundary and no extension. A host registers its own, and their schemas stay with that host.

| Release | Protocol | Engine operations | Host operations |
| --- | --- | --- | --- |
| 2.0.0 | none; it predates `/v1/operations` | | |
| 2.0.1 | 2 | 30 | 0 |
| 2.0.2 | 3 | 49 | 12, without `host.source_remove` |
| 2.1.0 | 3 | 49 | 13 |

2.0.2 also lacks the `code` and `code_roots` request fields and the history cursor fields. So two v3 peers can have different catalogs.

## Decoding rules

- **PRO-1 (Envelope).** An operation request has exactly `protocol_version`, `request_id`, `operation`, `selector`, `payload` and `compatibility_ticket`, and may have `destructive_intent`. Any other set of keys is `request_envelope_malformed`.
- **PRO-2 (Selector).** `explicit` and `repository` need a non-blank value. `active` needs a `null` value. No other kind exists.
- **PRO-3 (Strict requests).** An unknown payload field is `request_fields_unsupported`, and the details list every unknown field by dotted path, sorted. A known field with a wrong value is `operation_payload_malformed`. An unknown field is reported first.
- **PRO-4 (Lenient results).** A reader ignores unknown result fields and gives missing ones their defaults.
- **PRO-5 (Compact requests).** A writer leaves out each field that equals its default, including inside nested objects. A result is written in full.
- **PRO-6 (No coercion).** A boolean is not an integer, `3.0` is not an integer, and an integer is a valid number.
  `import_snapshot` also refuses a blank `mutation_id` as `operation_payload_malformed`.
- **PRO-7 (Unknown operation).** An operation that this host does not serve is `operation_unknown`, whether or not the catalog has it.

## Serving rules

- **PRO-8 (Status by category).** `authentication` is 401, `authorization` 403, `protocol` 400, `protocol_transport` 503 and `daemon_internal` 500. **Every other category is HTTP 200 with `ok: false`.** A managed host's gateway may treat any other status as an outage, so a missing pot must be 200 with `pot_not_found`. The endpoint alone may answer 409 for a compatibility refusal and 413 for an oversized body.
- **PRO-9 (Confirmation).** A destructive operation runs only with an intent that is confirmed and names the same operation, selector and request ID.
- **PRO-10 (Range).** Two peers are compatible when their protocol ranges overlap. An empty or reversed range is malformed.
- **PRO-11 (Ticket scope).** A control ticket allows only `daemon.status` and `daemon.shutdown`. Checkpoint 7 replaces exact catalog equality with capability negotiation. Until then an unequal fingerprint gets a control ticket.
- **PRO-12 (Pot status).** `host.pot_status` answers with the selected pot in `active_pot`. If the caller cannot see the pot, the answer is the same as for a pot that does not exist.

PRO-8 to PRO-11 are pure functions, and Kani proves them on the real code.

## Accepted differences from the reference

- JSON must follow RFC 8259. The reference also accepts `NaN`, `Infinity` and unpaired surrogates.
- Integers must fit in 64 bits. A field that the catalog types as an integer must fit in a signed one.
- The arrays and objects of a payload nest at most 127 levels deep.
- A date is a calendar date. The reference also reads ISO week dates.

A request that uses any of these is refused. It is never read as another value.

## What the draft runtime follows today

The runtime, the daemon, the CLI and the draft wheel use the crate's envelope, selectors, confirmations, statuses, tickets and refusals. Two parts of the contract are still open:

- **Payloads and results.** The seven `inbox_*` operations use their typed payload and result. For the other 34, `EngineRuntime` still reads and writes its own shapes, so the endpoint registers them as untyped ones. `TYPED` in `crates/potpie-runtime/src/protocol.rs` is the list. The endpoint publishes its own catalog fingerprint until every operation is on it. A released client therefore gets a control ticket and can only read the daemon's status and stop it.
- **`repository` selectors.** The daemon refuses one with `context_selection_unavailable`. It must not use the active pot instead, which may belong to another repository.

`potpie-protocol::CATALOG_FINGERPRINT` replaces the draft fingerprint when every operation uses its typed payload and result.

## Evidence

- `tests/contracts/protocol_requests/potpie-*.json` holds what each released client sends, recorded by `scripts/capture_protocol_requests.py`.
- `tests/contracts/protocol_requests/managed-gateway.json` holds request bodies as a managed host's gateway forwards them.
- `tests/contracts/protocol_requests/decisions.json` holds the reference's decision for every request field and for malformed envelopes. `tests/contracts/test_protocol_reference.py` keeps it true.
- `crates/potpie-protocol/tests/reference.rs` replays all of these files and compares the exported schema with the catalog.
