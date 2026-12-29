# Wire protocol v3

`potpie_core::protocol` (`crates/potpie-core/src/protocol/`) owns this contract for the engine, the daemon, the CLI and managed hosts. The reference is `potpie/runtime/codec.py`. Where this page and a recorded reference decision disagree, the record wins.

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
- **PRO-11 (Ticket).** A local daemon runs an operation, `daemon.status` or `daemon.shutdown` only with a ticket from a handshake with the same boot. Its signing key lives in memory, so a restart ends every ticket. A bad ticket is `compatibility_ticket_invalid` with HTTP 409, and nothing ran. A restart also ends the token, so a client that kept both gets `daemon_authentication_failed`. Nothing ran then either. A managed host needs no ticket, and refuses `daemon.shutdown`.
  A 2.0.1 daemon gives a ticket only to a client that names protocol 2 and that release's own catalog. `potpie daemon stop` and `restart` do that, only to stop it, because `setup` asks for a stopped daemon.
- **PRO-12 (Pot status).** `host.pot_status` answers with the selected pot in `active_pot`. If the caller cannot see the pot, the answer is the same as for a pot that does not exist.
- **PRO-13 (Mixed catalogs).** Peers with overlapping ranges work together although their catalogs differ. The catalog fingerprint is information for released clients and decides nothing. A host refuses an operation (PRO-7) or a field (PRO-3) that it does not know, by name and before it runs anything. A client does not send an operation that the handshake does not list in `capabilities`. In each of these cases it reports `not_implemented` with exit code 2 and names what the host lacks.
- **PRO-14 (Lost reply).** A client sends a request once. After a lost reply, a request that may have changed something is **unknown**, and the client never sends it again by itself. Only `compatibility_ticket_invalid`, `daemon_authentication_failed` and a connection that never opened prove that nothing ran, so only then may a client handshake and send again. HTTP 413 also proves that nothing ran, and the client reports `request_too_large` without a second attempt.

`protocol/policy.rs` tests the status categories (PRO-8) and every operation pair with matching and mismatched intents (PRO-9). Kani checks range overlap (PRO-10). `HostTicket.tla` checks PRO-11, PRO-13 and PRO-14 while the daemon restarts as another version.

## Pot selection

A host selects the pot after it authenticates the caller, and before it checks the confirmation. `potpie/runtime/selection.py` is the reference, except for SEL-1, SEL-7 and SEL-8, where it can choose the wrong pot.

- **SEL-1 (Explicit).** The value is an exact pot ID or name. An ID wins over a name, and among pots with one name the live one wins. No pot can get the ID of a pot as its name, also not from `setup`. A name that only an archived pot has is `pot_archived`. No match is `pot_not_found`.
- **SEL-2 (Active).** This is the active pot. Without one the answer is `no_active_pot`.
- **SEL-3 (Repository).** The first of these that applies decides: the repository's default pot if it is live, the only live pot with a matching repository source, the active pot if several match and it is one of them, and `ambiguous_pot` if several match and it is not. Only when no pot matches is the active pot used.
- **SEL-4 (No guess).** If the catalog cannot be read, or a URL names no repository, the answer is `context_selection_unavailable`. A host never falls back to the active pot then, because a write could go to the wrong pot.
- **SEL-5 (Archived pot).** The exact ID of an archived pot selects it, but it serves only `reset_context`. Any other operation is `pot_archived` with category `authorization`.
- **SEL-6 (Repository identity).** An absolute path of any system is no remote, also if it contains `@` or `:`. It keeps its root and its case, and no managed host gets it. Spellings of one remote are equal: `https://host/o/r.git`, `git@host:o/r` and `host/o/r`. Credentials never enter an identity. A URL drops its scheme's default port and keeps any other. Sources that older releases stored with the default port still match. A selector without a scheme matches a source only if it is already in the `host/o/r` form.

- **SEL-7 (Archiving).** `pot archive` marks the pot as archived first, and removes its data then. The engine looks at the mark again in the turn of each operation, so one that waited while the pot was archived is refused, and one that had started ends before the data is removed. The mark `clearing` stays in `pots.json` until the data is gone. The next start of the daemon, or the same command, goes on from there.
- **SEL-8 (Named repository).** The fallback of SEL-3 to the active pot is for a checkout that a program found by itself. The CLI resolves a checkout on this machine and sends its pot, so whoever sends a repository to the local daemon has named it. Without a live pot for it, the answer is `repository_not_registered`. `potpie-sdk` asks a managed host for the default pot of the repository first, and gives the same answer without one.

The choice in SEL-3 is one pure function, `route_repository` in `potpie-core`, and Kani proves it.

`pots.json` is shared with the Python release. A writer holds the lock on `pots.json.lock` from before it reads the file until after it replaces it. It keeps every field it does not know, and the order of the pots.

## Accepted differences from the reference

- JSON must follow RFC 8259. The reference also accepts `NaN`, `Infinity` and unpaired surrogates.
- Integers must fit in 64 bits. A field that the catalog types as an integer must fit in a signed one.
- The arrays and objects of a payload nest at most 127 levels deep.
- A date is a calendar date. The reference also reads ISO week dates.

A request that uses any of these is refused. It is never read as another value.

## What the draft runtime follows today

The runtime, the daemon and the CLI use the crate's envelope, selectors, confirmations, statuses, tickets and refusals. Two parts of the contract are still open:

- **Every operation.** All 49 engine operations use their typed payload and result, and the endpoint publishes the catalog fingerprint of Potpie 2.1.0. A local host does not process events, so it answers `submit_event`, `submit_artifact` and `processing_status` with the dependency error `unavailable`, as the reference does.
- **Host operations.** The local daemon answers `operation_unknown` to every `host.*` operation, as the reference does. Managed hosts serve them.

## What has to match the Python engine

Three things are contracts, and Rust keeps them:

- **The wire.** Operation names, payload and result types, error categories, statuses, selectors, tickets and confirmations. Released clients and managed hosts depend on them.
- **Stored data.** The snapshot format, entity keys, claim keys and record IDs, and the files in a user's home. A pot from an older release has to load, and a repeated record has to find the first one.
- **The CLI and the SDK.** Commands, flags, exit codes, and the values that scripts read.

Everything else is Rust's own design: how a reader finds, ranks, groups and limits its items, which free-form metadata an answer carries, and how a store works inside. The invariants in `core-invariants.md` describe that behavior for its own sake. Another answer from the Python engine is not a defect. Checkpoint 5 designs retrieval from questions that agents ask, and measures it, rather than from the Python readers.

These parts are still missing, whatever the design:

- **Code.** The `code` family is empty and says `match_mode: disabled`.

- **Documents and snapshots in the CLI.** `resource discover` and `resource parse` do not exist yet, `resource import` takes only a chunk directory, and `graph export` writes a JSON file and no folder. Checkpoint 6 brings the parser, and checkpoint 7 the rest.

## Evidence

- `tests/contracts/protocol_requests/potpie-*.json` holds what each released client sends, recorded by `scripts/capture_protocol_requests.py`.
- `tests/contracts/protocol_requests/managed-gateway.json` holds request bodies as a managed host's gateway forwards them.
- `tests/contracts/protocol_requests/decisions.json` holds the reference's decision for every request field and for malformed envelopes. `tests/contracts/test_protocol_reference.py` keeps it true.
- `crates/potpie-core/src/workbench.json` holds the contract that `catalog` and `describe` return. `tests/contracts/test_workbench_reference.py` keeps it true.
- `crates/potpie-core/tests/protocol_reference.rs` replays all of these files and compares the exported schema with the catalog.
