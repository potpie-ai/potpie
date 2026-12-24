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

## Pot selection

A host selects the pot after it authenticates the caller, and before it checks the confirmation. `potpie/runtime/selection.py` is the reference.

- **SEL-1 (Explicit).** The value is an exact pot ID or name. A live pot wins over an archived one, and in each group an ID wins over a name. A name that only an archived pot has is `pot_archived`. No match is `pot_not_found`.
- **SEL-2 (Active).** This is the active pot. Without one the answer is `no_active_pot`.
- **SEL-3 (Repository).** The first of these that applies decides: the repository's default pot if it is live, the only live pot with a matching repository source, the active pot if several match and it is one of them, and `ambiguous_pot` if several match and it is not. Only when no pot matches is the active pot used.
- **SEL-4 (No guess).** If the catalog cannot be read, or a URL names no repository, the answer is `context_selection_unavailable`. A host never falls back to the active pot then, because a write could go to the wrong pot.
- **SEL-5 (Archived pot).** The exact ID of an archived pot selects it, but it serves only `reset_context`. Any other operation is `pot_archived` with category `authorization`.
- **SEL-6 (Repository identity).** Spellings of one remote are equal: `https://host/o/r.git`, `git@host:o/r` and `host/o/r`. Credentials never enter an identity. A URL drops its scheme's default port and keeps any other. Sources that older releases stored with the default port still match. A selector without a scheme matches a source only if it is already in the `host/o/r` form.

The choice in SEL-3 is one pure function, `route_repository` in `potpie-core`, and Kani proves it.

`pots.json` is shared with the Python release. A writer holds the lock on `pots.json.lock` from before it reads the file until after it replaces it. It keeps every field it does not know, and the order of the pots.

## Accepted differences from the reference

- JSON must follow RFC 8259. The reference also accepts `NaN`, `Infinity` and unpaired surrogates.
- Integers must fit in 64 bits. A field that the catalog types as an integer must fit in a signed one.
- The arrays and objects of a payload nest at most 127 levels deep.
- A date is a calendar date. The reference also reads ISO week dates.

A request that uses any of these is refused. It is never read as another value.

## What the draft runtime follows today

The runtime, the daemon, the CLI and the draft wheel use the crate's envelope, selectors, confirmations, statuses, tickets and refusals. Two parts of the contract are still open:

- **Payloads and results.** `catalog`, `data_plane_status`, `describe`, `graph_slice`, `inspect`, `neighborhood`, `quality`, `read`, `record`, `resolve`, `search`, `search_entities` and the seven `inbox_*` operations use their typed payload and result. For the other 23, `EngineRuntime` still reads and writes its own shapes, so the endpoint registers them as untyped ones. `TYPED` in `crates/potpie-runtime/src/protocol.rs` is the list. The endpoint publishes its own catalog fingerprint until every operation is on it. A released client therefore gets a control ticket and can only read the daemon's status and stop it.
- **Host operations.** The local daemon answers `operation_unknown` to every `host.*` operation, as the reference does. Managed hosts serve them.

`data_plane_status` answers as the reference does.

`catalog` and `describe` answer as the reference does (WB-1, WB-2). `describe` reads no pot, so it needs no selected one.

`neighborhood`, `inspect` and `graph_slice` return the same entities and claims as the reference (INS-1 to INS-5). The reference's stores differ in which stored fields an edge shows. The draft shows every field of the claim, as FalkorDB does, with lists and objects as JSON values and not as text. FalkorDB also lists `Entity` among the labels of every node. The draft leaves it out, as the in-memory reference does.

`quality` answers as the reference does (QLT-1 to QLT-5), with the differences that the invariants list. Its `integrity` report is `partial`, as with the in-memory reference: the stores check a pot when they write and have no separate check yet. That check belongs with `repair`, in checkpoint 6.

`search_entities` answers as the reference does (FND-1 to FND-5), with the three differences that the invariants list. With an embedder it scores a claim by the stored vectors, and checkpoint 5 replaces those.

`resolve` and `search` answer in the reference's envelope, with the same families, coverage and budget (INC-1 to INC-3). Checkpoint 5 replaces how a family finds and ranks its items, so these parts wait for it:

- **Rules of one family.** The reference shows one bug for several claims, follows a decision to its siblings, and drops weak matches from `docs` and `resources`. The draft ranks every claim that a family reads, in the same way.
- **Exact identifiers.** The reference answers `PR #12` with that pull request or with `no_exact_match`. The draft ranks it like other text.
- **Hints and limits.** `follow_up_commands`, `details`, `best_relevance`, `search_profile` and the 32 KB cap on the answer are missing.
- **Code.** The `code` family is empty and says `match_mode: disabled`, as in a reference host without a code index.

`read` answers as the reference does (VW-1 to VW-6). It finds and ranks its items as `resolve` does, so the parts above are also open in a view. These are the ones that a reader of a view sees most:

- **Rules for a scope.** The reference finds the shared rules and the rules for a file with `--scope repo:...`. The draft finds only the rules that name the repository or the service itself.
- **Activities.** The reference shows an activity once, with its own time. The draft shows each of its claims, by the time of the claim.
- **A bug and its fix.** With `--scope service:...`, the reference goes from the service to the bug and then to its fix. The draft stops at the bug.
- **Other parts of a scope.** The draft does not narrow by a path, a project, a language, a framework or an audience. It says so in `warnings`.
- **A threshold for passages.** The draft's index only orders passages, so a threshold gives a partial read.

`searched_families` leaves out a name that is no family. The reference lists it there and in `unsupported_includes`.

`record` answers as the reference does, with these gaps. Checkpoint 3 closes them, because each one is a choice that a durable plan has to freeze:

- **A claim that is already stored.** The reference extends the stored claim when a new record makes the same claim from the same source. The draft stores refuse it with `overlapping logical claim history for scope`.
- **Records from before 2.1.0.** The reference also looks for the older record ID, which left out the details. The draft does not, so it can save such a record a second time.
- **A plan that expired or lost a race.** The reference plans the write again under a derived key. The draft refuses it.

`potpie-protocol::CATALOG_FINGERPRINT` replaces the draft fingerprint when every operation uses its typed payload and result.

## Evidence

- `tests/contracts/protocol_requests/potpie-*.json` holds what each released client sends, recorded by `scripts/capture_protocol_requests.py`.
- `tests/contracts/protocol_requests/managed-gateway.json` holds request bodies as a managed host's gateway forwards them.
- `tests/contracts/protocol_requests/decisions.json` holds the reference's decision for every request field and for malformed envelopes. `tests/contracts/test_protocol_reference.py` keeps it true.
- `crates/potpie-core/src/workbench.json` holds the contract that `catalog` and `describe` return. `tests/contracts/test_workbench_reference.py` keeps it true.
- `crates/potpie-protocol/tests/reference.rs` replays all of these files and compares the exported schema with the catalog.
