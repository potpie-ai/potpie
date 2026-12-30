# `potpie-core` Formal Invariant Specification (Phase 0)

Every invariant below MUST be enforced by `#![forbid(unsafe_code)]` Rust code in `potpie-core` and verified by Kani harnesses (`cargo kani`) and `proptest` suites before moving to Phase 2.

## 1. Ontology Coherence (`potpie_core::ontology`)

The catalog defines exactly 25 `EntityLabel`s, 28 `EdgeType`s (27 public plus private `RELATED_TO`, with 2 singletons: `OWNED_BY` and `SECTION_OF`), and 15 `RecordType`s matching `potpie_context_engine/core/ontology.py`.

- **ONT-1 (Unique Prefixes):** Every `EntityLabel` maps to a unique, non-empty, ASCII lowercase `key_prefix` containing only `[a-z0-9_]`. Verified at compile time (`const fn` assertion) and Kani.
- **ONT-2 (Endpoint Totality):** Every `allowed_pairs` entry on every `EdgeType` references either a valid `EntityLabel`, `@Scope` (resolving to the 6 scope-flagged entities: `Repository`, `Service`, `Environment`, `DataStore`, `Cluster`, `DeploymentTarget`), `@Activity` (resolving to `Activity`), or `*`.
- **ONT-3 (Record Coherence):** Every `RecordType` maps to a valid `anchor_label: EntityLabel` and, when `emits_predicate` is `Some(p)`, `p` is a valid public `EdgeType` whose allowed subjects include `anchor_label`.
- **ONT-4 (Truth-to-Strength Totality):** Every `TruthClass` maps deterministically to an `EvidenceStrength`:
  - `authoritative_fact`, `source_observation` -> `deterministic` (1.00)
  - `user_decision`, `preference`, `timeline_event` -> `attested` (0.80)
  - `agent_claim` -> `stated` (0.60)
  - `quality_finding` -> `inferred` (0.45)

## 2. Entity Identity & Path Safety (`potpie_core::identity`)

- **ID-1 (Strict Slug Grammar):** `is_valid_slug_body(s)` returns `true` iff `s` is non-empty ASCII matching `^[a-z0-9]([a-z0-9-]*[a-z0-9])?$` with NO trailing newline (`\n` / `\r`).
- **ID-2 (Slugify Idempotency & Validity):** For any byte/string input `s`, if `slugify(s) == Ok(slug)`, then:
  1. `is_valid_slug_body(&slug) == true`
  2. `slugify(&slug) == Ok(slug)` (idempotent)
  3. `slug` contains no leading hyphen, trailing hyphen, consecutive `--`, uppercase ASCII, or whitespace.
- **ID-3 (External-ID Normalization):** `normalize_external_id(s)` trims, lowercases, replaces `' '` with `'-'`, preserves `[a-z0-9._/-]` when every byte is in that set, and falls back to `slugify` otherwise. Never returns empty or whitespace.
- **ID-4 (Mint-Validate Round-Trip):** For every `EntityLabel` and valid input, `validate_entity_key(label, &mint_entity_key(label, input)?) == true`.
- **ID-5 (Path-Safe `pot_dir_name`):** For any non-empty `pot_id`, `pot_dir_name(pot_id)` produces `<sanitized-body>-<sha256-16hex>` containing ONLY `[a-z0-9-]`, never empty, never containing `/`, `\`, `\0`, or `..`, and bounded in length (`<= 48 + 1 + 16 = 65` bytes).
- **ID-6 (Deterministic `make_claim_key`):** `make_claim_key` produces a deterministic string prefixed with `claim:<pot>:<subgraph>:<subject>:<PREDICATE>:...` where `environment`, when non-empty, is lowercased and folded as `@<env>` so cross-environment claims never collide.
- **ID-7 (Canonical Stored Key):** An entity is stored under its key in lowercase, with `_` for each run of whitespace. `service:Web` and `service:web` are therefore one entity. A claim key keeps the spelling it was given, as in the reference.

## 3. Claim Lifecycle, Intervals & Frozen Closures (`potpie_core::claims`)

Timestamps are represented as UTC epoch microseconds (`UtcMicros(i64)`), avoiding timezone ambiguity and floating-point drift.

- **CLM-1 (Positive Interval Duration):** For any valid `ClaimInterval { valid_at, invalid_at, valid_until }`, whenever `valid_at = Some(start)`, every present bound `end` in `{invalid_at, valid_until}` satisfies `end > start`. `interval_end` is `min(invalid_at, valid_until)` over present bounds.
- **CLM-2 (No Self-Supersession or Duplicate Predecessors):** A `ClaimWriteResolution` MUST have a non-empty `record_id`, unique `superseded_record_ids`, `record_id ∉ superseded_record_ids`, and when `existing == false`, `valid_at == Some(effective_at)`.
- **CLM-3 (Overlap Symmetry & Correctness):** Two intervals `A` and `B` overlap iff NOT (`end(A) <= start(B)` or `end(B) <= start(A)`). Half-open `[start, end)` semantics: touching intervals (`end(A) == start(B)`) do NOT overlap. Proven symmetric (`overlaps(A, B) == overlaps(B, A)`).
- **CLM-4 (Soft Closure Safety):** `close_claim_at(row, point, anchor)`:
  - If `row.retired` or `interval_end(row) <= Some(point)` -> returns `row` unchanged (idempotent).
  - If `interval_end(row) <= Some(anchor)` -> returns `Err(AlreadyClosedRequiresCorrection)`.
  - If `row.valid_at >= Some(point)` -> returns `Err(ClosureBeforeStart)`.
  - Otherwise sets `invalid_at = Some(point)`, preserving `valid_at` and guaranteeing CLM-1 on the result.
- **CLM-5 (Non-Overlapping History):** `validate_incarnation_history` rejects any pair of rows sharing logical claim identity with overlapping intervals, and rejects any pair of active different-object deterministic/stable-source singleton claims in the same scope with overlapping intervals.
- **CLM-6 (A Claim Said Again):** A claim that is stored and still open is extended when the same source makes it again. It keeps its record and its interval, and it takes the new evidence. An earlier start, another end or another meaning (fact, description, truth, confidence, or a field that readers rank) needs an explicit correction. So does a claim about a time that has already ended.
- **CLM-7 (One Value at a Time):** A deterministic claim with a singleton predicate ends every other open value from the same source at its own start. A claim that was said before starts where its record does. It is refused if such a value started at the same time or later.
- **CLM-8 (Settled Once):** The record and the superseded claims are chosen while the write is prepared. A chosen write keeps the history valid by `CLM-5`. It never changes the start of a stored claim, or a claim that has ended.
- **CLM-9 (An End Counts Once It Has Come):** A claim holds at a moment from its start until the earlier of `invalid_at` and `valid_until`. `search`, `resolve` and `read` answer with the claims that hold now, or at the `as_of` of the request, unless they include invalidated ones. A claim whose end is still ahead is open: a retraction can end it earlier, and an import can mark it (DOC-5). A retraction never moves an `invalid_at` that has come. A store that is asked without a moment has no clock, so it leaves out exactly the claims with an `invalid_at`.

## 4. Semantic Mutation Validation & Lowering (`potpie_core::mutations`)

- **MUT-1 (Closed Contract Version):** Only `""` / `None` (defaulting to `"v1.5"`) and `"v1.5"` are accepted; any other version returns `Err(UnsupportedContractVersion)`.
- **MUT-2 (Evidence Gate):** A claim with truth `authoritative_fact` or `source_observation` is refused without evidence. If none of its evidence has a strong authority (`repository_metadata`, `authoritative_code`, `external_system`, `ci_run`, `user_statement`), the answer warns about it. The other truth classes do not need evidence.
- **MUT-3 (Entity Prefix Check):** `upsert_entity` / `patch_entity` / `link_entities` / `assert_claim` enforce that an entity's key prefix matches its declared `EntityLabel`'s canonical `key_prefix`.
- **MUT-4 (Deterministic Fingerprints):** `request_fingerprint` hashes the canonical request payload excluding `expected_subgraph_versions`; `batch_fingerprint` hashes the lowered `MutationBatch`. Identical logical inputs always produce identical 64-hex SHA-256 digests.
- **MUT-5 (One Entity, One Claim):** A lowered batch holds one entity per canonical key and one claim per claim key, endpoints and source ref. The first operation to set an entity's property wins. The last operation to make a claim wins. An entity never makes a claim about itself.
- **MUT-6 (Every Problem at Once):** A check names every problem of every operation, with its position in the request. An error refuses the whole request. A warning never does.
- **MUT-7 (Engine Properties):** A caller cannot write a property that the engine manages: identities, provenance, and the state of an entity type that has states. A state changes only by `transition_state`, along the transitions of the contract.
- **MUT-8 (Events Are Claims):** An event gives one claim for its actor and one for each target and mention. A merge and a change of state each give one claim, which keeps their reason, and mark the entity itself. A correction ends only the claims that fit its environment, subgraph and source. If it names a predicate, it must fit exactly one open claim or give the record IDs.
- **MUT-9 (Names Fit):** An entity key in its stored form, an environment and a subgraph have at most 511 bytes, because the local store uses them as LMDB keys. A longer entity key is replaced by its short form (REC-5), and a longer environment or subgraph by the short form of UPG-13, before a plan is stored, whatever the store, so a write that names a record by the full name that a Python release gave it reaches the record that the upgrade made. A store that gets such a name another way, as from a snapshot or a document import, refuses the whole write as a validation error.

## 5. Uniform Ranker & Weighted RRF (`potpie_core::ranking`)

Matches `potpie_context_engine/domain/ranking.py` exactly:

- Weights:
  - Standing (`query` empty): `semantic_similarity=1.3, strength=1.2, scope_overlap=1.1, corroboration=0.8, coverage_quality=0.5` (sum = `4.9`).
  - Query-driven (`query` non-empty): `semantic_similarity=2.5, scope_overlap=1.1, strength=0.6, coverage_quality=0.5, corroboration=0.3` (sum = `5.0`).
  - `freshness_preference == Fresh` adds `recency` weight `1.0` (standing) or `0.3` (query-driven).
- Constants: `RECENCY_STRENGTH_FLOOR = 0.85`, `INVALIDATED_SCORE_FACTOR = 0.5`, `FUTURE_SKEW_SECS = 300`, `DEFAULT_HALF_LIFE_SECS = 30 * 86400`.
- **RNK-1 (Finite Bounded Output):** For EVERY finite or non-finite (`NaN`, `±Inf`) input factor and ANY timestamp `valid_at`, `invalid_at`, `now`, `score` is finite (`!score.is_nan() && !score.is_infinite()`) and strictly `0.0 <= score <= 1.0`.
- **RNK-2 (Strength Tier Monotonicity):** Because `RECENCY_STRENGTH_FLOOR = 0.85` removes at most 15% of strength while adjacent tiers differ by at least 20% (`1.00 * 0.85 = 0.85 > 0.80`; `0.80 * 0.85 = 0.68 > 0.60`; `0.60 * 0.85 = 0.51 > 0.45`; `0.45 * 0.85 = 0.3825 > 0.20`), at equal confidence `c > 0` and equal non-strength factors under `Balanced` or `Historical` freshness, the oldest possible claim (`recency = 0.0`) of a higher tier strictly outscores the newest possible claim (`recency = 1.0`) of the tier immediately below it.
- **RNK-3 (Invalidated Discount):** An invalidated claim (`invalid_at <= now`) receives exactly `0.5 * active_score`, staying strictly `<= 0.5` and below an identical active claim.
- **RNK-4 (Unscored Similarity Cap):** In a pool with measured finite similarities, `unscored_similarity = clamp(min(measured), 0.0, 0.5)`; when no candidate has a measured similarity, `unscored_similarity = 0.5`.
- **RNK-5 (Total Deterministic Ordering):** Ranking breaks equal scores lexicographically by `candidate_key` ascending (never by hash-map or scan order).
- **RNK-6 (Family Share Cap & RRF):** `weighted_rrf` and `family_max_share` enforce that no capped family exceeds `floor(max_items * share)` (when other families also contribute) and all fused scores remain finite and non-negative.

## 6. Snapshot v2 & Journal Inverse (`potpie_core::snapshot`, `potpie_core::journal`)

- **SNP-1 (Format & Referential Integrity):** `normalize_snapshot_v2` accepts only `format_version == "2"`, rejects unknown top-level/entity/claim fields, rejects reserved internal property keys, rejects duplicate conflicting entity keys or claim identities, and rejects any claim referencing a `subject_key` or `object_key` absent from `entities`.
- **SNP-2 (Merge Safety):** `validate_snapshot_merge` rejects any reassigned claim `record_id`, any modified existing entity/claim incarnation, and any overlapping claim incarnation history across existing + incoming rows (CLM-5).
- **SNP-3 (Entities by Key):** A merge knows an entity by its key and never by its record ID, because pots and snapshots of earlier versions number their entities from `ent-1`. An entity that the pot has keeps its record ID, and the ID in the snapshot does not count as a difference. A new entity gets an ID made from the pot and its key, and an imported claim without an ID gets one made from the pot and its content.
- **JRN-1 (Server-Only Restore Types):** `RestorePlan` and `RestoreRecord` are constructed solely from verified journal hashes and do not implement `serde::Deserialize` on wire request envelopes.
- **JRN-2 (Canonical Inverse Hash):** Computing `inverse_hash` over a `RestorePlan`'s records is deterministic and sensitive to any field/key/record change.
- **JRN-3 (Cost of a Write):** A write reads and stores only the records that it names, and the claims that share a subject and a predicate with a claim it makes. Its cost does not depend on the size of the pot. `potpie_store::delta` works out the change for every store.
- **JRN-4 (Undo from Changes):** The journal keeps each record that a commit changed, as it was before and after. A restore undoes the selected commits, newest first. It is refused if a later commit changed one of their records again, if a later claim uses an entity that would go, or if a claim would come back without its entities or beside the claim that superseded it. The pot is then equal to the target, also in its indexes.
- **JRN-5 (Bound Preview):** A preview belongs to one pot, one host and one actor, and it writes only within 10 minutes. It is made for the head that the caller names, and it is refused if that is not the head. Applying it works the restore out again, and writes only if the head, both generations and the inverse hash are the ones shown.
- **JRN-6 (Replayed Restore):** A restore stores its commit ID with its preview, in the transaction that writes the graph. If its owner applies the preview again, the answer is that commit. This holds after the head has moved, after the deadline, and after rollback was disabled. Nothing is written twice.
- **JRN-7 (Disabled for Good):** Once rollback is disabled for a pot, it stays disabled. The journal still records every commit.
- **JRN-8 (Stable Pages):** A commit has a small header, stored apart from the records that it changed, and a page of commits reads headers only. Commits are listed newest first. A cursor is bound to the pot, the journal generation, the filters and the head of the first page. Commits that are made while a caller pages through the list do not repeat or move a line. A page looks at no more than 10,000 commits, so a page with a filter can be short while more follow. A page for a restricted reader (VIS-6) looks at up to eight such pages of the store, so it can be short or empty too. Its cursor then goes on at the first commit that it did not look at.
- **JRN-9 (Named Encoding):** The local store compresses the commit headers, the changes of the commits and the changes of the plans, each value on its own. The first byte of a value names its encoding: `{` starts plain JSON, and `1` comes before a zstd frame. A reader takes both and refuses any other. The hash in a header is over the JSON, so it does not depend on the encoding.
- **JRN-10 (Whole History):** The journal keeps the header and the changes of every commit for as long as the pot exists. No write and no upgrade drops one, and no option does, so `coverage_start` stays 1 and every commit can be shown. How old a commit is never decides whether it can be reverted (JRN-4).

`JournalRestore.tla` checks JRN-5 to JRN-7. Three weakened versions, without the owner, the deadline or the replay, must fail.

## 7. Inbox Claims (`potpie_core::inbox`)

An inbox item is graph work that waits for an agent. A claim is a lease: it keeps other agents off the item until it ends. `core/workbench_service.py` is the reference.

- **INB-1 (Final):** An applied, rejected or closed item never changes again.
- **INB-2 (Exclusive Lease):** While a claim's lease runs, only its holder may renew the claim or close the item. A lease has ended when `claim_expires_at <= now`. A claim without an end never lapses.
- **INB-3 (No Stranded Item):** Any actor may claim or close an item that is pending, or whose lease has ended.
- **INB-4 (One Winner):** The store reads the item, applies INB-1 to INB-3 and writes it in one transaction. Of any number of competing claims, exactly one succeeds.

Kani proves INB-1 to INB-3 on `refuse_change`, which every store calls. The store conformance suite checks INB-4 with competing threads. It needs no TLA+ model, because one transaction leaves no step to interleave.

## 8. Record Translation (`potpie_core::record`)

`record` takes a record type, a summary, details and a scope. It turns them into `assert_claim` operations. `core/record_to_semantic.py`, `core/context_records.py` and `core/agent_context_port.py` are the reference.

- **REC-1 (Stable Identity):** The record ID is the caller's idempotency key, or `context_record:<type>:<24 hex digits>`. The digits are a SHA-256 over the type, summary, scope, source refs and details in the reference's own JSON form. A record therefore has the same ID here as in Potpie 2.1.0. Earlier releases left the details out. If a plan has that earlier ID as its key and the same content, the record keeps the earlier ID and is a duplicate of it. A key is used without the space around it, and a blank key is no key.
- **REC-2 (Checked Details):** `fix`, `bug_pattern`, `preference`, `policy`, `decision` and `verification` check their details before anything is written. The other nine types store the summary only.
- **REC-3 (Same Operations):** The operations equal the reference's, field by field. Entity keys come from the content and never from a clock or a random value, so a retry names the same entities. The entities and claims that they write are equal too.
- **REC-4 (Occurrences):** Two bugs with one summary are two entities if their target, scope or source refs differ. The order and the repetition of source refs do not matter.
- **REC-5 (Long Texts):** If the slug of a text would make an entity key longer than 511 bytes, the key has the first 48 characters of the slug and 16 hex digits of the SHA-256 over all of it. A shorter key stays as REC-3 says. The reference has no such limit.

`tests/contracts/record_cases.json` holds inputs with the reference's operations and writes. A Python test keeps the answers true, and a Rust test reads the same file. The rules build strings and JSON, which Kani cannot bound usefully, so random comparison with the reference covers them instead of a proof.

Two differences are deliberate:

- Where the reference expects text and gets a list or an object, it stores Python's `repr` of it. The Rust translation refuses it.
- The reference stores a retry key with the space around it, and a blank key as it is. The Rust translation follows REC-1.

## 9. Reading by Family (`potpie_core::include`)

`search` and `resolve` answer from include families, such as `decisions` and `timeline`. Each family names the predicates that it reads. `core/agent_context_port.py`, `application/services/envelope_builder.py` and `application/readers/` are the reference.

- **INC-1 (No Silent Family):** A request names families or takes the default ones of its intent. An unknown intent is `unknown`, and reads everything (RET-1). A name that is no family comes back in `unsupported_includes`. It is never dropped.
- **INC-2 (Coverage):** A family that found `n` of `max_items` items is `empty` for none, `complete` for at least `max_items`, `partial` for at least half, and otherwise `sparse`. The overall confidence is that of the worst family.
- **INC-3 (One Budget):** All families together return at most `max_items` items. They compete by score times the weight of the family, and equal scores order by family and key. The answer counts what each family left out.

Kani proves the coverage of INC-2 for every count. `tests/contracts/include_families.json` holds the reference's families, defaults and weights. A Python test keeps it true, and a Rust test reads the same file.

## 10. Drawing the Graph (`potpie_core::inspection`)

`neighborhood` and `inspect` walk out from one entity. `graph_slice` draws the whole pot. `adapters/outbound/graph/backends/in_memory_backend.py` is the reference for the walk, and `falkordb_inspection.py` is the reference for the whole pot.

- **INS-1 (Current Claims):** A walk follows a claim only if it is neither retired nor invalidated and applies now. The whole pot shows the same claims, or every claim that is not retired when the request includes invalidated ones.
- **INS-2 (Bounds):** An answer holds at most 2,000 entities and 4,000 claims, and a walk takes 1 to 4 hops, for every number that a request can hold.
- **INS-3 (No Dangling Claim):** A claim is in the answer only with both its ends.
- **INS-4 (Honest Cut):** `truncated` is true exactly when a bound or the limit left out something that the request asked for. A walk that the 4-hop bound stopped is truncated only if one more hop would add a claim.
- **INS-5 (Stable Cut):** Claims order by subject, object, predicate, claim key and record ID, so the same cut keeps the same claims on every store. A walk applies the order within each hop. The whole pot puts the sections of documents after everything else.

Kani proves INS-2 for every depth and limit. The store conformance suite checks the other rules on each store, and random comparison with the reference covers both drawings. FalkorDB reads the outgoing claims of a hop before the incoming ones, so a limited walk in both directions can keep other claims there than the in-memory reference and the Rust stores do.

## 11. The Workbench Contract (`potpie_core::workbench`)

`catalog` lists the views, types and operations of the graph workbench. `describe` explains one subgraph. Both answer from `crates/potpie-core/src/workbench.json`, which is the contract of `core/graph_workbench_ontology.py` and `core/graph_views.py`.

- **WB-1 (One Contract):** The file is equal to the reference's contract. It names exactly the entity types and predicates of `potpie_core::ontology`, with the same prefixes, categories and singletons. Each context family of `potpie_core::include` has the one view that the family names.
- **WB-2 (Helpful Refusal):** An unknown subgraph or view is refused with the known names. If the caller gave the name of a context family, or a view of another subgraph, the refusal names the right view and a command that works. A known subgraph is never read as a family.

A Python test compares the file with the reference, and Rust tests compare it with the Rust tables. The file is data, so it needs no proof.

## 12. Finding Entities (`potpie_core::search`)

`search_entities` resolves what a caller calls an entity to its key, before a write. `application/search_identity.py` and `DefaultGraphService.search_entities` are the reference.

- **FND-1 (Exact Reference):** A query that names a pull request or an issue anywhere, or that is a ticket key and nothing else, is an exact lookup. It returns only entities with that identity. An identity in an entity's key decides alone. Otherwise its properties and the source refs of its claims decide. The text of a claim never does.
- **FND-2 (Whole Numbers):** An exact lookup compares whole numbers and whole ticket keys, so `PR 107` never finds `PR 1073`.
- **FND-3 (Exact Key):** A query that is the key of an entity puts that entity first with score 1, even if no claim names it.
- **FND-4 (Bounded Pool):** Any other query considers the best `max(10 * limit, 100)` claims that pass every filter, without overflow for any `limit`. Claims order by similarity, or by newest start without a query. Equal claims order by claim key, predicate, subject, object and record ID.
- **FND-5 (Honest Status):** `match_status` is `exact_match`, `no_exact_match` or `ambiguous_exact_match` for an exact lookup, and it is ambiguous if the matches name more than one repository. For any other query it is `exact_match` for FND-3, and otherwise `possible_matches` or `no_matches`.

Kani proves the pool of FND-4 for every limit. Tests with near-miss numbers and keys check the matcher, and random comparison with the reference covers whole answers.

Three differences from the reference are deliberate:

- The reference cuts the pool before it applies the scope and the source family, so claims outside the scope can hide a match. Rust applies every filter first.
- The reference compares repository names with their case, and calls `Acme/web` and `acme/web` two repositories. Rust folds the case, as pot selection does (SEL-6).
- The reference reads a negative `limit` as a Python slice that drops the last entities. Rust reads it as 0.

## 13. Quality Reports (`potpie_core::quality`)

`quality` looks for claims and entities that need a person or an agent. It never writes. `core/workbench_service.py` and `core/graph_quality.py` are the reference.

- **QLT-1 (Bounded Report):** A report lists 1 to 500 findings. It scans the newest `max(20 * limit, 100)` claims, and at most 5,000. Both hold for every `limit` that a request can hold.
- **QLT-2 (Stable Finding):** The ID of a finding is a hash of its kind, entities, claims, predicates, subgraph and summary. The same problem has the same ID in every report, and the same ID as in Potpie 2.1.0.
- **QLT-3 (Conflicts):** A subject has one owner, and a section has one document. Two live claims that name different ones conflict. If they start at the same time, the conflict is an error that a person must settle. If one is newer, it is a warning, and the newer claim should supersede the older one. If a start is unknown, it is a warning for a person.
- **QLT-4 (Honest Status):** A report is `degraded` with an error, `watch` with only warnings, `partial` if it could not check something, and otherwise `ok`. The summary of an empty pot is `empty`.
- **QLT-5 (One Read):** The summary runs its seven reports over one read of the claims. It counts from the start of each stored row, and reads a whole row only if that claim can be among the newest ones.

Kani proves the bounds of QLT-1 for every limit, and that the outcome of QLT-3 does not depend on the order of the two claims. Random comparison with the reference covers the reports.

Two differences from the reference are deliberate. The reference reports `projection-drift` for a claim that is due to end later, because it leaves that claim out on one side of the comparison. The Rust stores draw the graph from the claims themselves, so this report checks only the types of both ends. The reference also reads a subgraph name with the space around it, and finds nothing. Rust trims the name.

## 14. Hidden Credentials (`potpie_core::redaction`)

A claim can carry the settings or the payload that someone pasted into a record. `core/resource_projection.py` is the reference.

- **RED-1 (Hidden Value):** In an answer to `search`, `resolve` or `read`, `[redacted]` replaces the value of every field whose name is a credential's, at any depth. The name has `token`, `password`, `passwd`, `secret`, `cookie`, `api_key` or `private_key` as whole words, in any case and in `snake_case`, `kebab-case` or `camelCase`.
- **RED-2 (JSON in Text):** The same holds for JSON inside a text, even if the text holds only a fragment of it.
- **RED-3 (Untouched Prose):** Any other text is unchanged, so documentation about tokens stays readable. The stored claim never changes. JSON that fills a whole text is written again without spaces if it held a credential.

The rules match the reference on 60,000 random texts.

## 15. Reading a View (`potpie_engine::view`)

`read` answers from one named view, which reads one family. The contract of a view says which filters it takes and which it needs.

- **VW-1 (Exact Selector):** A view answers to its own name in any case, to `<subgraph>.<view>`, and to the name of its family if every name in the request fits that one view. A qualified name that disagrees with the subgraph is refused. Any other name is refused as in WB-2.
- **VW-2 (Bounds):** A limit below one, a threshold outside 0 to 1, a start after the end, and an unknown detail or relation level are refused.
- **VW-3 (No Ignored Filter):** A read runs only if the view takes every filter in the request and has the scope that it needs. Otherwise the answer has `ok: false` and the status `unsupported_filter` or `missing_required_scope`, and names what the view takes. It is never an empty page, which would look like a miss.
- **VW-4 (Partial Read):** Two filters are the exception, if the request also has a query or a scope: a similarity threshold that the view cannot measure, and a time window on earlier bugs. The answer then has the status `partial` and no items. What the read finds without the filter is in `fallback_context`, with a label that says so.
- **VW-5 (Entities First):** A view with inline relations returns entities, best first. Each has the relations that the read found, and a claim shows under both its ends. The page holds at most `limit` entities.
- **VW-6 (Bounded Walk):** `infra_topology` walks from its anchors along claims in the asked direction, two steps by default and at most four. It leaves out claims of another environment before it takes a step, so no path runs through one.

A claim whose source changed is marked in every view.

## 16. History (`potpie_engine::history`)

`history` lists what changed in a pot: the plans of writes, and the claims. The wire types are the contract. The rules are Potpie's own.

- **HST-1 (Newest First):** Plans and claims share one list, newest first, of at most `limit` entries. The limit follows QLT-1. A plan has the time of its commit, or of its creation if it was not committed. A claim has the time when it ended, or else started, or else was observed.
- **HST-2 (Every Filter Counts):** An entry passes every filter of the request. A plan is about the claims that its commit made. It is in the window if it was created or committed in it, and a claim if it started in it.
- **HST-3 (Planned Changes):** A plan that was not committed is about the entities, claims and subgraphs that its frozen change would write or end. A filter finds it by those.
- **HST-4 (Resume):** With `until` and `until_plan_id` from the last plan of a page, the next page starts at the plan after it. No plan repeats or is lost, even if several have the same time.

## 17. Matching a Scope (`potpie_core::scope`)

A request can name a repository, a service, a project, a path, a language, a framework, an audience and an environment. A claim says where it holds through its two ends and its `code_scope`. `search`, `resolve` and `read` match the two in the same way.

- **SCP-1 (No Contradiction):** A claim is left out if the request and the claim both name a value of one kind and no two of those values agree. A claim that says nothing about a kind is never left out for it.
- **SCP-2 (Shared Place):** If the request names a repository, a service, a project or a path, a claim must share at least one of them. A rule (`POLICY_APPLIES_TO`) is the exception: it also holds if it names no place, or if only one of the two names a repository, a service or a project.
- **SCP-3 (Rules for Everything):** A rule on `scope:any` names no place. Neither does a rule on the pot itself, which is where `record` puts a preference without a repository, a service or a project. A rule on something else that is no code place, such as a data store, is left out when the request names a repository, a service or a project.
- **SCP-4 (Paths by Containment):** Two paths agree if one holds the other, by whole segments and in any case. A pattern counts as the folder before its first wildcard. An explicit `file_path` wins over the path in the key of a code asset, which can be relative to a package.
- **SCP-5 (Repository Spellings):** Two spellings of one remote agree. `owner/name` agrees with the same repository on any host. The key of a GitHub pull request, `activity:github:pr:<owner>/<name>:<number>`, names its repository, because a slug such as `repo:acme-web` cannot.
- **SCP-6 (Fit):** The fit is between 0.5 and 1. It grows with the share of the named kinds on which both agree. An audience and an environment only filter, and an audience of `global` agrees with every audience.
- **SCP-7 (A Bug and Its Fixes):** If a claim about a bug fits, so do the fixes of that bug and the checks of those fixes, with the fit of the bug.

A stored claim keeps the project only in the key of its end. So a rule that was recorded with a repository and a project holds for the whole repository.

Kani proves SCP-1, SCP-2 and the bounds of SCP-6 for every combination of kinds.

## 18. Durable Plans (`potpie_engine::plans`)

`propose` stores a plan, and `commit` writes it. `mutate` does both in one call. A plan holds its frozen change and the revision of the pot that the change was made against.

- **PLN-1 (Frozen Change):** `propose` settles everything that the write needs: the operations, the risk, the record ID of each claim, and the claims that each one closes. `commit` writes exactly that. It never reads the request again and never settles anything anew.
- **PLN-2 (Approval):** A plan of medium or high risk lands only after someone approved it, at `propose` or at `commit`.
- **PLN-3 (Lands Once):** One transaction in the graph store looks for the receipt of the plan, compares the revision, and writes the change, the new revision and the receipt. A plan therefore lands at most once, for any number of callers and crashes. A caller that finds the receipt gets the answer of the first write.
- **PLN-4 (Deadline):** The deadline stops a plan that no caller has started. A started plan does not expire, because its change can be in the graph already. Any caller can take over a started plan at once.
- **PLN-5 (Conflict):** A plan whose pot has a newer revision ends as `conflict`, also when it still waits for an approval. A plan that ended as `conflict` or `expired` never lands.
- **PLN-6 (Final):** A plan that ended never changes its status again, with one exception. If a reset, a revert or a rollback took back what a committed plan wrote, the plan is `undone`. Whoever meets it next marks it, and it never lands again. A claim that the plan made tells this, because only an undo removes a claim. For a plan that made none, the commits after it in the journal tell it. A later write that replaced or ended what the plan wrote is no undo.
- **PLN-7 (One Request, One Key):** An idempotency key finds the plan of the first request, before anything is settled again. Another request with that key is refused. A plan that ended as `conflict`, `expired` or `undone` gives its key to the next plan of the same request (`IdempotencyKeyV2.tla`). A request that is refused stores no plan, so its key stays free.

- **PLN-8 (Unknown Outcome):** If the store fails during a write and the receipt is not there, the answer is `write_outcome_unknown` with the plan ID and the retry posture `unknown`. The write can still have landed. Nobody sends the request again. A commit of the same plan is the safe way on, because it lands at most once. If the receipt is there, the write has landed, and a later failure to update the plan does not turn it into an error. Every other write that fails inside a store has an unknown outcome too. A store that refuses a write has not failed (PLN-11).
- **PLN-9 (Grants of Now):** The grants of the caller who commits decide, and not those of whoever proposed. A plan that this caller may not see (VIS-6) does not exist for them.
- **PLN-10 (Approved Content):** The plan names the fingerprint of its frozen change. A change that does not have it is never written, so an approval always means the content that was approved.
- **PLN-11 (Refused by the Store):** A validation or lifecycle error of the store means that nothing was written, now or earlier, because the store looks for the receipt first. The caller gets that error, and the plan ends as `conflict`, which frees its key.
- **PLN-12 (At Once):** If one store keeps the graph and the plans, `mutate` and `record` add the plan, do what PLN-3 says and mark the plan as committed in one transaction. If that transaction does not land, for whatever reason, nothing of it is stored, and the separate steps start with the same plan. They give every answer other than a success, so a conflict, a refusal and an unknown outcome are the same in both ways. If the transaction landed and only its answer was lost, the steps find the plan by its key or the write by its receipt, and write nothing again.

`mutate` and `record` plan again, up to three times, if another write comes first. In separate steps they store their plan as started, which saves one transaction.

The status and the change of a plan are separate records. The change is written once, so a step of the status costs the same for every size of change.

`tla/DurablePlan.tla` checks PLN-2 to PLN-6, PLN-8 and PLN-9 with callers that can stop at every step, lose the answer of the store and lose their grant. Five weaker versions must fail: a started plan that expires, a revision that is compared before the receipt, a comparison outside the transaction of the write, a caller who sends the request again after an unknown outcome, and a grant that only the proposal checks.

## 19. Documents (`potpie_core::document`)

A document is a set of sections, and a section is a list of numbered chunks of text. The files of an import and of a snapshot are the contract. How a store keeps the texts is its own choice.

- **DOC-1 (One Spelling):** A chunk ID is `potpie://res/<doc>/<section>/<seq>`, with a sequence of at least four digits, and `@rev<n>` for one revision. Every other spelling is refused, so equal chunks have equal IDs. An ID without a revision is refused as ambiguous once the document has had more than one, because the reader cannot know which text the ID was written for.
- **DOC-2 (Checked First):** An import is checked as a whole before anything is stored: names, sizes, slugs, labels, and one text for every chunk that the manifest names.
- **DOC-3 (New Revision for New Content):** An import with the same content is the same revision. A summary that an agent wrote survives an import that has none.
- **DOC-4 (Never Back):** The revisions of a slug only go up, also after the document was deleted. A chunk ID therefore never comes to mean another text.
- **DOC-5 (Review):** If a new revision changes or removes a section, the graph write of that import marks every open claim that cites a chunk of the section. The claim stays open. A stored revision names the sections that still wait for this, so an import that was interrupted marks them when it is repeated.
- **DOC-6 (Checked Snapshot):** A snapshot of documents is stored only if each file belongs to a manifest and each manifest has its files, for every revision. A document that is stored already must be identical.

## 20. Two Stores, One Call (`potpie_engine::documents`)

The texts and the graph are in two stores that share no transaction.

- **DOC-7 (Order):** An import stores the texts first and then writes the graph, so a claim never cites a text that is not there. A deletion, a reset and a snapshot import write the graph first. If the process stops between the two halves, the same call again completes them. The graph half lands once: an import and a deletion have a key made from the document and its revision, and a reset and a snapshot import have the caller's mutation ID.
- **DOC-8 (Late Half):** The texts carry the graph revision at which they last changed. The second half of a reset or a snapshot import that landed at revision `R` acts only on documents that last changed before `R`, and stamps them with `R`, also if they are already as it wants them. A late retry therefore never removes a newer import and never brings back a document that was deleted since.
- **DOC-9 (Index in the Same Write):** The word index changes in the transaction that stores the texts, so a search never misses a stored text and never finds a deleted one. Only changed chunks are indexed again. Vectors follow after it. A window without a vector is pending, and a failure to embed never fails an import.
- **DOC-10 (One State):** A read of the texts of a pot sees one state of the store, also while another process deletes or imports a document. It never gives a text of one document for another.

`tla/DocumentHalf.tla` checks DOC-7 and DOC-8 with two resets, two snapshot imports and a caller that can stop between the halves. Three weaker versions must fail: a retry that compares no revision, one that also acts on documents of its own revision, and one that stamps only what it changes.

## 21. Readers and Sources (`potpie_core::visibility`)

A host can fill a pot from several repositories, or from other sources that it numbers, and let a reader see only some of them. The laptop has one reader who sees everything, so there the checks cost nothing. The properties `prov_sources` and `prov_repositories` are stored data from Python releases.

- **VIS-1 (Every Writer Is Kept):** A write by a host that names its origin adds the origin to every entity and claim that it writes. The list replaces whatever the payload says. A write without an origin adds `NONE`, which means known outside of all sources. So does the first write to a record that was stored before origins were kept.
- **VIS-2 (Shown):** A restricted reader sees a record if it is marked `NONE`, or if every source that it keeps is allowed. A record without any source is from before origins were kept, and is shown. A record whose sources cannot be read is hidden. An empty allow-list allows no source.
- **VIS-3 (Only Narrower):** Two restrictions together allow exactly what each of them allows. No request can widen what its host allows.
- **VIS-4 (Inside the Store):** The store applies VIS-2 before a limit, on every step of a walk, and to every count. A cut page is a page of visible records, and a hidden record never makes an answer `truncated`. Vectors are compared only for claims that passed.
- **VIS-5 (Documents):** A restricted reader sees a document if they see its `Document` entity. A document without one is hidden, and so is every chunk ID of it in a shown claim or entity, also in the raw properties. A hidden document reads as one that is not stored. An import cannot take the name of a hidden document, and is refused with `scope_restricted`.
- **VIS-6 (History):** A restricted reader sees a commit only if allowed sources alone knew each record that it changed, before and after it. They see a plan if its origin is allowed and they see every claim that it ends. A hidden plan reads as one that does not exist. The revision and the head of the pot are always shown, because a write has to expect them.
- **VIS-7 (Whole Pot):** An export, an import, a reset, a restore and its preview, the end of rollback, and the index of the documents act on records of every source. An inbox item names no source, so nobody can tell who may read it. All of these are refused for a restricted reader with `scope_restricted`. Adding an inbox item is allowed.
- **VIS-8 (Writes):** A write is checked against all claims, because a hidden claim can conflict with it or be the same claim. A write that would end a hidden claim is refused with `scope_restricted`, because nobody should overrule what they cannot read. The refusal names no hidden record. A document's own structure is the exception: an import or a delete ends all of it (DOC-3), and its answer names only claims that the reader sees.

The conformance suite in `potpie-store` runs VIS-4 against each store: the answer for a restricted reader must equal the answer from a pot that never had the hidden records.

## 22. Claim Vectors (`potpie_store::ClaimIndex`)

The claims of a pot are in LMDB. Their vectors are in files beside it, because a scan over dense files is faster and the files can be made again from the claims. The two share no transaction, and the agent's process and the daemon can use one pot at the same time.

- **IDX-1 (Marked in the Commit):** The transaction that writes a claim marks it as pending if its text is new or changed, or if the claim is gone. The delta, the revision, the journal, the receipt and the marks land together or not at all.
- **IDX-2 (Never the Answer of a Write):** Embedding starts after the commit. If it fails, the write has still landed, its answer says so, and the marks stay for the next drain.
- **IDX-3 (Only Current Vectors):** A search measures only claims that are not pending. A pending claim is still found by its words. A read never embeds a stored claim.
- **IDX-4 (Order of a Drain):** A drain embeds without a lock. Then it locks the files, skips every claim whose mark changed meanwhile, writes the vectors, syncs the files, and clears the marks that are still the same. If it stops anywhere, the marks are still there and the next drain does the work again.
- **IDX-5 (One Writer, Many Readers):** A drain holds the file lock alone, and searches share it. The system releases the lock of a dead process. Every writer raises the generation of the files before it changes them. A process that finds another generation reads the slots and maps the vectors again before it uses them.
- **IDX-6 (Lock Order):** Nobody waits for the file lock inside an LMDB transaction. A drain that holds the file lock may have to grow the map, and growing waits for the readers of its process.
- **IDX-7 (Turnstile):** A search passes a second lock before it shares the files, and a waiting drain holds that lock. Searches that overlap can therefore not keep a drain waiting forever.
- **IDX-8 (One Embedder):** The files name their embedder. Another embedder is refused until the index is made again, which marks every claim before it empties the files.
- **IDX-9 (Catching Up):** A daemon that starts with another embedder makes the index of each pot again before it is ready, by marking and without embedding. After that it embeds, in small steps beside the searches, whatever waits from that, from an upgrade or from a crash. Until then a claim is found by its words.

A vector has the ordinal of its claim in LMDB, which no other claim ever gets. A vector that is left behind is therefore never measured.

`tla/ClaimIndex.tla` checks IDX-1 and IDX-3 to IDX-7 with two processes, a claim that changes, processes that die at every step and a power failure. Seven weaker versions must fail: a mark that is set after the commit, a drain that does not look again under the lock, one that clears every mark, one that does not sync, a process that keeps its old slots, a search that waits inside its LMDB read, and a lock without the turnstile.

### Two processes on one pot

- **MAP-1 (Growth):** A process that needs more room grows the map of the pot. Another process that finds the map larger than its own takes over the new size and runs its transaction again. The caller of either sees no error.
- **MAP-2 (Cached Bitmaps):** A cached bitmap belongs to the revision of the transaction that reads it. A write that changes a bitmap always changes the revision, so a process never answers from a bitmap that another process has replaced.
- **MAP-3 (Claim Ends):** `claim_ends` lists every claim that has an end, in the order of the ends, with its start. The transaction that writes a claim moves its entry. A question at a moment reads only the ends after it, and finds the claims that CLM-9 allows. If that takes longer than to read the claims it asks about, it reads those. The mark `ends_revision` equals the revision of the pot while the table is complete. A build that does not know the table moves the revision and not the mark. From then on every question reads the claims, until a process opens the pot again and makes the table from them. If a claim cannot be read then, the pot still opens, and its questions go on reading the claims.
- **MAP-4 (Exact Retrieval):** LMDB keeps the starts, service memberships and ranking fields of claims in the same transaction as the claims. They are derived indexes, not part of a snapshot. The step to format 5 makes them (UPG-15). Only a complete set at the revision of the read can answer a question. An older writer leaves the mark behind. The first exact read that needs the indexes after opening a pot can rebuild them together from the claims. A stale or unfinished set cannot replace a full read.
- **MAP-5 (Kept Pages):** For a question without a query or a scope, a process keeps the 128 best records of each large family, how many claims there are, and two bounds for all other records: their highest score at that moment, and their highest score without any recency. It keeps no score of an answer. A later question scores the records again at its own moment. It uses them only at the same revision and indexes, for the same filter, families, freshness and limit, not before the moment of the scan, and before the next claim starts or ends. The last score of the page must also be above the bound for every record that is not kept, among them other records of the claims on the page. On a tie, or if any of this does not hold, the question reads every record again.

### Stored rows

A claim and an entity are stored as binary records (`potpie_store_local::codec`). A record is about an eighth of the JSON of its row, and its first bytes answer what a filter or a count asks.

- **ROW-1 (Two Kinds):** The first byte of a stored row says what it is. A row that a build before format 5 wrote is JSON and starts with `{`. A read accepts both in one table. A write stores a record.
- **ROW-2 (Exact):** A record reads back as the row that was written, down to the bytes of its JSON. A property is left out only after a comparison with what the read makes from the fields. A property that says the same in another way stays in the record.
- **ROW-3 (Codes Never Move):** Records hold places in lists of well-known names, of truth classes, evidence strengths, entity labels and repeated properties. These lists only grow at their end. The same holds for the texts that a read makes from the fields. A change that gives a stored byte another meaning needs a new tag.

### What a write costs

A commit syncs LMDB once, with its plan (PLN-12), and its drain syncs the vector files once and LMDB once more. A commit writes each bitmap that it changes once, however many claims it has. On the development machine, with the hash embedder and strict durability:

| Claims in the pot | Import in one batch | Embed all of them | One more claim | The same with its vector |
| --- | --- | --- | --- | --- |
| 1,000 | 30 ms | 49 ms | 0.9 ms | 1.6 ms |
| 5,000 | 160 ms | 249 ms | 1.1 ms | 1.8 ms |
| 20,000 | 1.4 s | 0.9 s | 0.6 ms | 1.9 ms |

Bulk mode leaves the syncs to `sync_pot`. It makes one more claim cost 0.1 ms, but an import in one batch is only a fifth faster, because it syncs once in both modes. Strict is therefore the default for imports too.

## 23. Finding Evidence (`potpie_engine::read`)

An agent that saves something must be able to find it with a plain `search`, without knowing how the engine files it.

- **RET-1 (Everything by Default):** A `search` or `resolve` that names no family and no known intent reads every family except `code`, and also the claims that no family reads. For those, `raw_graph` is the family that the answer names, and a scope narrows them as it narrows decisions. The confidence of such an answer comes from how full the page is, because nobody expects every family to have something.
- **RET-2 (Once):** One piece of evidence is in an answer once, under the family where it ranks best, also if several families read it.
- **RET-3 (Exact Words First):** Evidence that contains every word of the query comes before evidence that does not. Inside each of the two groups the score decides. A word is whole, so `PR 12` is not in `PR 123`, and case does not matter. `has_every_word` in the breakdown says to which group an item belongs.
- **RET-4 (Bounded Candidates):** If the filter of a question allows more than 1,000 claims, the store picks candidates and decodes only those. It takes up to 128 claims with the words of the query, first those with every word and then those with the rarest one, up to 128 that are nearest in meaning, and the 64 newest. A page of more than 64 items takes twice its length instead of 128. Every candidate gets its similarity, however it was found, unless its vector is pending. The families that read claims then say `bounded` instead of claiming that they saw everything, and `claims_not_read` counts the rest. This shortlist does not check starts. A claim that starts later can take the place of a candidate and is counted in `claims_not_read`, but it is never shown.
- **RET-5 (Exact Answers):** A question without a query, or with a scope, a citation, a time or a least similarity, gives the same answer as reading every claim that its filter allows. So does one by a restricted reader. The 500 closest claims are chosen before the service scope applies. The scope includes global rules, code scopes, walks and linked fixes (SCP-1 to SCP-7). Each family counts every match, keeps the highest scoring record per claim key, then puts whole words first. An index may skip decoding the other records only if the order, scores and coverage stay the same. The store chooses the claims of every family in one snapshot before it compares vectors. If no family has any, it compares none, because a similarity only ranks claims. It still refuses the vectors of another embedder.
- **RET-6 (One Moment):** The claims of an answer come from one LMDB transaction, which applies the filter and the reader's sources again. A candidate that no longer passes is dropped, and one that is pending by then loses its similarity. The passages of a document that a restricted reader stopped seeing during the search are dropped too. A question never waits for a lock inside a transaction (IDX-6), so a claim that is changed and embedded again between the scan and the fetch can keep the similarity of its other text. That can change its place, and never what is shown.
- **RET-7 (Size):** The items of one answer hold at most 1,000,000 bytes of JSON. The rest of the page is left out from the end, and `omitted_by_size` counts it. One item is always returned, so a larger one is not lost. Only the items of the page get their payload.
- **RET-8 (Lag Is Said):** `vectors_pending` counts the claims of the pot that wait for their vectors. Their words and their age can still find them. A read never embeds a stored claim.

`tla/Retrieval.tla` checks RET-4 and RET-6 while claims change, end and lose their readers. Three weaker versions must fail: one that filters after it picked, one that does not filter again, and one that fetches each claim in its own transaction. Kani proves for every score, also NaN, that the order of the evidence is total and that only equal keys tie. A page is therefore the start of one full sort of its pool.

### What a question costs

A plain `search` with the hash embedder, a release build and strict durability, on the development machine:

| Claims in the pot | All claims read | Candidates (RET-4) |
| --- | --- | --- |
| 1,000 | 10 ms | 7 ms, all of them are read |
| 10,000 | 139 to 153 ms | 3 to 4 ms |
| 100,000 | 1.8 s | 17 to 19 ms |

`crates/potpie-cli/tests/retrieval.rs` asks 30 questions of 4,000 claims and compares the first five items with those of an engine that reads every claim. It found 149 of 150. The claims are synthetic, so this says little about real pots.

`crates/potpie-engine/tests/recall.rs` records one item of each of the 15 types and asks for a word of each. Before these rules, a plain `search` had 1 of the 15 in first place.

## 24. Repair (`potpie_engine::repair`)

- **FIX-1 (Indexes):** `check_indexes` checks the indexes of a pot against its claims in one transaction. It counts the keys that differ, including claim ends (MAP-3) and the exact retrieval indexes (MAP-4). A repair replaces the damaged entries and moves the revision on, because a cached bitmap belongs to its revision (MAP-2). It changes no claim, so it is no commit. The `integrity` report runs the same check and writes nothing.
- **FIX-2 (Types):** The prefix of a key says what an entity is. A write to an entity leaves only that type on it. A repair writes to each entity that has another one, as one commit that can be undone.
- **FIX-3 (Summaries):** A reader makes a missing name or summary from what is stored (INS-5), and the store keeps only what someone wrote. There is nothing to repair, and the count is 0.
- **FIX-4 (Vectors):** A repair embeds every claim that waits. If the caller names `semantic_index`, or if the vectors are from another embedder, it makes all of them again. A failure is a finding in the answer, because everything else is repaired.

A repair without targets does all four. An unknown target is refused.

## 25. Checking a Commit (`potpie_engine::verify`)

- **VFY-1 (Never Writes the Plan):** `verify_commit` looks for the receipt first. A plan without one is `not_committed`, and the check does not try to commit it.
- **VFY-2 (Matching, Changed Later or Wrong):** The check reads every record that the frozen change names: the claims it wrote, the ones it ended, and its entities. If all of them are as the plan left them, the outcome is `matching`. If one differs and the pot has moved on, a later commit did that, and the outcome is `superseded_retracted`. If the pot has not moved on, nothing can explain the difference, and the outcome is `mismatched`. That is the only outcome of a completed check that is not `ok`.
- **VFY-3 (One Revision):** The revision is the same before and after the read. If another write comes in between, the check starts again, and after three times it is `inconclusive`.
- **VFY-4 (With the Commit):** `commit` with `verify` runs the same check and returns it with its answer. A check that fails to run never changes whether the commit landed.

## 26. Nudges (`potpie_core::nudge`, `potpie_engine::nudge`)

- **NDG-1 (Fixed Policy):** An event has one action: it reads at most two views, or it says one instruction. No model decides. An unknown event is silent and `ok: false`.
- **NDG-2 (A Read Like Any Other):** A nudge reads through `read`, with the same scope rules, limits and visibility. A view that does not take the scope adds nothing.
- **NDG-3 (Told Once):** One session of one actor hears about a claim once. The engine remembers the 256 sessions that were used last, in memory. After a restart it can say something a second time, which costs a line and loses nothing.
- **NDG-4 (Bounded):** A nudge names 1 to 50 items, and its first line says where they come from.

## 27. Following a Ledger (`potpie_cli::runtime::ledger`)

A ledger is another service that keeps the deliveries of a provider such as GitHub. The daemon can follow one stream of it and record each public merge in one pot. It does so only if `LEDGER_POT_ID`, `LEDGER_SOURCE`, `POTPIE_LEDGER_URL` and `POTPIE_LEDGER_TOKEN` are set. `POTPIE_LEDGER_FEED_ID` names the feed, and is the pot if it is missing. A URL without TLS is refused, except on the machine itself.

The journal in `<home>/ledger-sync/<stream>/work.sqlite3` is stored data. Its place and its tables are those of the Python follower, so either of the two goes on where the other stopped.

- **LED-1 (One Follower):** A follower holds the lock file of its stream. Another one waits for it.
- **LED-2 (Page and Cursor):** One transaction saves the deliveries of a page and the cursor after them. Progress therefore never passes a delivery that the journal does not have. A page that does not fit its stream or that does not move the cursor on is refused as a whole.
- **LED-3 (Work or a Skip):** One transaction turns each delivery into work or marks it as routed without work. Only a merge in a public repository is work. A delivery that revokes access keeps none of its contents.
- **LED-4 (Grant of Now):** Saved work is published only after the ledger has answered a request for the next page. If the ledger refuses the token, the work stays where it is.
- **LED-5 (Once):** A merge always asks for its plan with its own idempotency key, also after a replay and with a new journal. The journal saves the ID of the plan before the commit. PLN-3 and PLN-7 do the rest. If a plan ended without a write, if a reset or a restore took back what it wrote, or if the pot does not have it, the merge asks for another one, and does so once in a pass. Work that has its receipt stays done, also after a reset.
- **LED-6 (Receipt):** Work is done when its commit has landed and its check is `ok`. Until then it is tried again in every pass. A merge that the engine refuses does not hold up the others.
- **LED-7 (New Stream):** If the ledger starts again under another identity, the follower reads it from the start. Work without a receipt is dropped with the old stream, because the replay brings it back if the grant still covers it. Receipts stay.
- **LED-8 (Gap):** If the ledger no longer has what comes after the cursor, the follower stops and says so. It never skips deliveries by itself. An operator can accept the gap, and the follower then reads from the earliest delivery that is left.
- **LED-9 (Pauses):** A follower waits 30 s after an empty page and twice as long after each further one, up to 300 s. A failure waits as long, on its own count. It stops if the ledger refuses the token (401 and 403), until the daemon starts again.
- **LED-10 (Drain):** A daemon that stops gives up a request to the ledger at once, and finishes the merge that it is writing.

`tla/LedgerFollow.tla` checks LED-2, LED-3 and LED-5 to LED-8 with a follower that stops at every step, a ledger that drops old deliveries and starts again, plans that end without a write, and resets that take one back. It also checks that all work ends. Five weaker versions must fail: a cursor that is saved before its page, a gap that is skipped in silence, a new key for each attempt, a receipt before the commit, and a merge that waits for a plan that was undone.

## 28. Reading a Checkout (`parsing_rs`, `potpie-cli`)

The CLI parses documents and reads code on the machine where it runs. The daemon and the engine never open a file that a request names, so a document travels as its chunks (DOC-1). The parser is a Rust library, and its Python module is optional.

- **PAR-1 (By Content):** The bytes say what a document is, and the name decides only between plain text formats. If the two disagree, the document is refused.
- **PAR-2 (Whole or Not at All):** A chunk directory appears under its name when it is complete. An existing one is never changed.
- **PAR-3 (Missing Pages Are Said):** Pages of a PDF that need OCR are named. Without `--allow-degraded` such a document is refused.
- **PAR-4 (Origin):** The parser hashes the bytes that it read. A citation names a commit only if the file in that commit has exactly those bytes. Otherwise it names the worktree. The URL of a remote loses its credentials.
- **PAR-5 (Damaged Files):** A document that cannot be read gives an error with a code. A defect in a parser gives the same error and never ends the command without an answer.
- **PAR-6 (Ignored Files):** Discovery and code search follow the ignore files of the checkout and no links. They read nothing under `.git`.
- **PAR-7 (Fixed Limits):** These limits hold on every platform:

| What | Limit |
| --- | --- |
| Source file, and all staged text of one document | 64 MiB |
| One chunk | 8,000 characters, with 4,000 as the target |
| Pages of a PDF, slides of a presentation | 2,000 |
| Entries of a zipped document | 10,000 |
| Unpacked size of a zipped document, and of one entry | 256 MiB, 64 MiB |
| HTML | 8 MiB, 128 levels |
| A file in code search or symbol search | 1 MiB |
| Answers of `resource discover`, `code symbols` and `code search` | 2,000, 200 and 200 |

`resource parse` is the preview of an import: it writes the chunk directory that `resource import` reads, so a person or an agent can check it and add summaries. An import of the document itself takes the same path without the stop.

`crates/potpie-parsing/tests/mutations.rs` damages every fixture and samples of source code and expects an answer within 20 s. `POTPIE_FUZZ_ROUNDS` and `POTPIE_FUZZ_SEED` make a longer run from the same test.

## 29. Upgrading a Home (`potpie_cli::runtime::upgrade`)

Python releases wrote homes in format 1, 2 and 3. The first native releases wrote format 4: the graphs and documents are in `<home>/stores`, a name that no Python release uses. This release writes format 5, which has the same folders and other rows, vectors and documents in them. `format.json` names the format. Data without that file is in format 1. UPG-3, UPG-5, UPG-7, UPG-12 to UPG-14 and UPG-17 are about homes of a Python release, and UPG-15 and UPG-16 about homes in format 4.

- **UPG-1 (Asked For):** Only `potpie setup` upgrades a home. Whatever else opens the stores of an older home refuses with `home_needs_upgrade`, and refuses a newer format too. It never makes empty stores beside old data.
- **UPG-2 (Alone):** An upgrade holds `migration.lock` and `daemon.runtime.lock`, the locks of the Python releases. A native daemon holds the second one too. The upgrade refuses while a daemon or a graph server has the old stores open.
- **UPG-3 (Copies):** The upgrade never opens an old store to write. JSON, SQLite and document files are read as they are, also through a symbolic link. A link whose target is not there stops the upgrade with `old_home_unreadable`. The backup gets the link and not its target, with a full path if the relative one left the folder that moved, and the target is never deleted. FalkorDB Lite and Ladybug files are copied first, and the Python environment that wrote them reads the copy, because only it has the matching engine. Without such an environment the upgrade stops and says how to name one. A graph on a FalkorDB server is read over the network and stays there. A FalkorDB Lite server that ended without saving stops the upgrade: it deletes its process file as its last step, so a file that is left, or a folder that is gone, says that writes can be missing. It also stops the upgrade of a copy of a home while the server of the first home runs, because that server saves there. A copy that somebody made before that server saved looks whole once the server has ended, and nobody can tell.
- **UPG-4 (One Switch):** The new stores are complete and synced before `format.json` is replaced. That one rename switches the home. Before it the old home is whole, and after it the new one is. What a stopped attempt left is dropped.
- **UPG-5 (Late Writes):** Just before the switch the old files are compared with what was read, and a difference stops the upgrade. After the switch the old stores move to `<home>/backups/<time>-f<from>-to-f5`, and something that an old release cannot open takes their place. They are then compared once more. If a write came in between, also the first one to a file that the upgrade would have read, nobody has opened the new stores yet, so the upgrade converts the backup again with the backend settings of the first conversion, reads a graph that a variable names in a folder that moved from its new place, and puts the result in place of the first stores. It does so up to three times, and refuses with `home_in_use` while writes still come. If an old release made a file again after it moved, the backup has two versions of it, and the upgrade refuses with `home_in_use` until somebody merges them. The second conversion is compared like the first (UPG-6), and the upgrade looks again for what only the backup has (UPG-17). No store opens until the report of the late writes is on the disk.
- **UPG-6 (Complete or Refused):** Pot and record IDs, revisions, ended, retired and parallel claims, receipts, plans with their idempotency keys, inbox items, and every revision of a document are kept, except as UPG-13 says, and what the new records cannot hold is kept as UPG-14 says. After the sync and before the switch, the upgrade writes the same pots into a second set of new stores. It reads each pot of that set back and compares its records, its legacy records, its documents and the highest revision of each document with what it read. Then it compares each file of the first set with the second, byte for byte. This covers every table and index, also those that no read shows, such as the number of a claim by its ID, the plan that owns a key, and the word index of the documents. It covers the pots of UPG-14 that `pots.json` does not list, and a file more or less. Only `lock.mdb` is left out, which names processes and holds no data. A difference stops the upgrade with `upgrade_incomplete`, and the home stays as it was. After a late write (UPG-5) the home has switched already, so the backup stays and no store opens until a later setup passes. So a write of a pot must give the same bytes each time: it uses no clock, no chance and no order of a hash map. The second set needs as much free space as the first, and goes before the switch. The comparison does not find an index that the code makes wrong in the same way twice. It reads through the page cache, so it does not show what the disk itself holds. A record that the upgrade cannot read, such as a plan or inbox item without an ID, stops it with `old_home_unreadable`, and none is skipped. A home with journal entries is refused, because no release could make them and the upgrade cannot convert them. Vectors and other indexes are made again, except as UPG-15 says.
- **UPG-7 (Old Plans):** A plan with a receipt is committed, and a retry with its key finds it, because its fingerprint is worked out again from the stored request. Any other plan becomes a `conflict`: its frozen change cannot be proven here, so its key is free and the caller asks for a new proposal. The status that the plan had, such as `invalid` or `abandoned`, and its original request stay in its legacy record (UPG-14).
- **UPG-8 (Going Back):** `potpie setup --restore-backup` puts the home of a Python release back, `format.json` last, if its upgrade kept a backup (UPG-17). This also works if the home went through format 4 since. There is no way back to format 4 (UPG-16), and without a backup the answer is `no_backup`. It refuses once the new stores have a write, because the old ones do not have it. A plan that nobody started to commit, such as that of a dry run, is no write. After that a problem is repaired in the new home. The folders of the stores say which pots there are. If the catalog does not name one of them, or lost a pot of the old catalog, nobody can say whether it has a write, and the restore refuses with `catalog_incomplete`.
- **UPG-9 (Which Program):** A native install leaves the programs of an older release alone, because their Python can be the only reader of an old graph. `setup` says which `potpie` and `potpie-daemon` a terminal starts, and how to remove an older one.

- **UPG-10 (Lost Files):** New stores contain the file `unused` until the upgrade is over, and again when a restore is about to end. Only stores with that file are ever removed. If `format.json` is gone or older while other stores or the placeholders of UPG-5 are there, every command refuses with `home_format_lost` and changes nothing. This holds too for a home that no Python release wrote. The upgrade saves the hash of each file of a backup that stays. A restore compares all of them before its first change, and again before it replaces `format.json`, and refuses a missing or changed one with `backup_damaged`. It also refuses a file that came to the backup later, but not the `-shm` file or the empty `-wal` file that SQLite makes when somebody opens a database there. A restore that stopped finds the files that it moved in the home.
- **UPG-11 (Settings and Pots):** A restore puts `config.json` and `pots.json` back with the graph that they belong to. If the new ones differ, they stay in the backup as `<name>.format5`, and the answer names them.

- **UPG-12 (Which Graph):** The settings of an old home say where its graph is, so no command changes them before the upgrade. The upgrade reads both layouts of `config.json`. If the graph that they name is not there and another one is, it stops with `old_graph_unclear`, and `CONTEXT_ENGINE_BACKEND` names the right one.
- **UPG-13 (Long Names):** Python releases allowed names longer than 511 bytes (MUT-9). The upgrade shortens long entity keys as REC-5 does so that a repeated record finds its entity. For a long environment or subgraph, it keeps up to 48 bytes of the lowercase name and appends the digest from REC-5. Claims, claim keys and plans use the new names. The upgrade keeps each full name in `legacy_key`, `legacy_environment` or `legacy_subgraph`, and each claim key that changed in `legacy_claim_key`, and reports how many names changed. A write with a full name reaches the shortened record (MUT-9). A landed plan no longer reserves an overlong idempotency key because no new request can supply it.

  After the upgrade, these lookups accept the full names:

  - `read`, `search` and `resolve` accept full entity keys and environment names in their scopes. `read` also accepts the full `environment` outside the scope.
  - `inspect` and `neighborhood` accept the full entity key.
  - `search_entities` accepts a full entity key as the query or in the scope. Its environment and subgraph filters accept full names.
  - `history` accepts the full entity key, the full subgraph name or both.
  - `quality` accepts the full subgraph name when filtering claims. This filter does not change the summary's pot counts or the integrity check.

  Record IDs and plan IDs still require exact matches. The `claim_key` filter in `history` accepts the claim key stored after the upgrade and, through `legacy_claim_key`, the one that a Python release stored.

- **UPG-14 (Legacy Records):** Each pot has a `legacy` table that only the upgrade writes. It keeps, as JSON, the original of every plan under `plan/<plan_id>`, every receipt under `receipt/<mutation_id>` and every inbox item under `inbox/<item_id>`, with fields that the new records drop, such as a receipt's commit ID. Under `claim/<record_id>` and `entity/<record_id>` it keeps what a claim or entity had that its new row cannot hold: other IDs, times in their original text, source references that are not text, and fields that a property of the same name hid. Two entities can share a record ID, and then this table has one entry for both (UPG-17). Records of an old graph that no pot of the old release showed, such as a FalkorDB record without a pot or what a pot left in the shared graph when it got its own, are kept as they were stored under `stray/<n>` in the table of the pot `records-of-no-pot`. Documents under `resources/` whose folder belongs to no pot of the old home become a pot named after that folder, because the folder name is all that is left of the pot's ID. The upgrade refuses with `old_home_unreadable` if such a name is already a pot, and names each of these pots in its answer. `pots.json` does not list them. A restore does not read it.

- **UPG-15 (Format 4 to 5):** The step reads the old stores and writes new ones in `<home>/stores.partial`. It writes each table of a pot in the order of its keys, so that the pages are full, and each claim and entity as a record. It decodes each record in memory before it stores it, and compares it with the row. A row that no record can stand for keeps its bytes. Before the switch, and after the sync, the new files are opened again and compared with the old ones: every table of a graph key by key, with claims, entities and commits as a read gives them, every row, text revision and indexed word of the documents, every vector, and all other files by their bytes. The first difference stops the step with `upgrade_incomplete`, which names the pot, the table and the key, and the old stores stay as they are. The files in format 5 hold a rounded vector, so each number of one has to come back within half a step, less than 0.000016. What the step makes itself is compared with the claims of the new pot: the retrieval indexes, and the ends of claims where the old pot had not marked them as complete. A pot with a claim that nobody can read has no retrieval indexes, and still upgrades. It reads through the page cache, so it does not show what the disk itself holds. The retrieval indexes of MAP-4 are made here, because a pot of format 4 can lack them and the first question would wait for them. Vectors are converted, and no text is embedded again. The step needs free space for a second copy of `stores`, and for a third one of the documents. It accepts stores that are in format 5 already, and leaves their data as it was. It does not change `config.json` or `pots.json`.

  The step takes every home that a killed release 2.2.0 leaves. That release makes the files of a new pot one by one, and the tables of its documents too, and finishes them when it opens the pot the next time. The step does the same on copies, for the conversion and again for the comparison, and never in the old stores:

  - a document database without all of its tables gets the missing ones, empty. What it has is converted and compared as in any other. SQLite takes a change back that `documents.sqlite-journal` says is not finished, and the new stores have no such journal.
  - an empty `data.mdb` is a pot without a record. LMDB makes the file before its first write.
  - vector files without `vectors.slots` have no vector, because a vector counts only once its slot is written. A vector file that is missing counts as an empty one, in the conversion and in the comparison, whichever it is.
  - `vectors.meta.json.tmp` is left out of the copy and of the comparison. It is a write of the embedder's name that did not finish, and no release reads it. It can be old and beside a `vectors.meta.json` that is in use, because a release writes the name again only when the embedder changes or its vectors are cleared. The name in `vectors.meta.json` is the one that counts.

  A power failure can also leave a part of a slot at the end of `vectors.slots`, or a slot without all of its numbers. The step converts and compares the numbers that both old files hold. Taken slots without the name of their embedder stop the step, because nobody can say which embedder made them. A kill cannot leave them. Release 2.2.0 names its own embedder there the next time it writes a vector.
- **UPG-16 (Same Name):** Both formats call their folder `stores`, so the new stores get that name after `format.json` switched the home. First the old folder becomes `stores.replaced`, and then `stores.partial` gets its name. The step then removes the file `unused` and deletes `stores.replaced`, so it keeps no backup. Until all of this is over, `format.json` contains `replacing`, and whoever opens or restores the home next does what is left. No command takes data from `stores.replaced`. If the new stores are missing, it is not deleted. A native release takes `daemon.runtime.lock` before it opens a store, so format 4 has no late writes. An older backup of a Python release stays, and `format.json` still names it. If `format.json` is lost, `{"format": 4}` and `potpie setup` go on with the data of either format.
- **UPG-17 (Nothing Only in a Backup):** The upgrade from a Python release deletes its backup once the new stores passed the comparison of UPG-6, unless the backup has something that the new stores do not have. Before the switch, and again after a late write (UPG-5), the upgrade looks for:

  - a graph that the settings do not name and that is not empty: that of another backend, or one with another name in the same FalkorDB Lite file. Revisions, receipts, journal entries, and nodes and relations of a kind that no release writes count too. A graph that nobody can read, such as a damaged `graph.json`, counts as one that is not empty.
  - rows in `graph_commits.sqlite` or `rollback_previews.sqlite`, which the upgrade does not convert
  - `ladybug.db.wal` or `graph_plans.sqlite-wal` without its database, because such a log can hold all that is left of it
  - a file in `context_graph/` or `resources/`, also behind a link, that the upgrade did not read, a file under `resources/.locks/` that is not a lock, a file in `index/` that is not part of the index, a revision counter under `resources/.revision-counters/` that is not a number of at most 32 bits, and a revision of a document whose number another one has too
  - a record that the new stores do not have in full: one of two different versions of a plan or an entity, what each of two entities with the same record ID had besides it, an old property whose name the upgrade uses for its own, and an integer that does not fit in 64 bits, of which the new stores have the nearest float
  - nodes and relations of a kind that no release writes in the graph of the settings, and a second revision node of a pot. They do not count if the graph is on a server, because they stay there, and `setup` names them.
  - a committed plan while the graph that the settings name is not there. A variable of the old daemon can name another place, and only the old home can be upgraded again with it.

  If it finds one, the backup stays, and `setup` names what it found then and each time after that. A file whose name ends in `.lock`, `.sock`, `.pid`, `.settings` or `.DS_Store` does not count, wherever it is. These are locks, sockets, process files, the settings of the graph server and what the Finder leaves. The index in `index/` and `nudge_sessions.json` do not count either. The upgrade does not look into these two, because a release makes the index again and the other says only which hints a session saw. The counters of a pot or document that is gone are in the new stores, so they do not count. What an import left beside its document, or as `<slug>.tmp.<id>` beside its counter, does not count either: 2.0.2 and later put the revision that they replace into the new one before they move the old folder to `.<slug>.trash.<id>`, and they never showed a `.<slug>.staging.<id>` folder. If the document itself is gone, its newest trash folder is the document, and the upgrade reads it. In the `.versions` folder of a document each folder is a revision, and one without a manifest stops the upgrade. A file there is no revision, so it counts as one that the upgrade did not read, unless its name exempts it.

  `format.json` contains `deleting` from the write that ends the upgrade until the backup is gone. From then on nobody can go back. Whoever opens, upgrades or restores the home next deletes what is left. A backup that an earlier native release made stays, because that release promised it and did not say what only the backup has. A process of an old release that still has a file open after the last comparison can write to it, and nobody sees that write.

A home can hold the data of several backends. The upgrade converts the one that its settings name. The others go to the backup, and each that has data keeps it there (UPG-17).

`tla/HomeUpgrade.tla` checks UPG-4, UPG-5, UPG-8, UPG-10 and UPG-17 for the homes of Python releases with an old writer that takes no lock, an upgrade that stops at every step, power failures, and files that get lost. It also checks that the backup goes only when the new stores were compared and nothing is only there (UPG-17). It has one flag for what only the backup has, and not the rule that finds it, and no write to an open file after the last comparison. Ten weaker versions must fail: a switch before the sync, a switch without the comparison, old stores that move before the switch, a restore after a new write, an upgrade that removes stores in use, a restore from a damaged backup, a restore that trusts the catalog, an upgrade that leaves a late write in the backup, an upgrade that deletes the backup without comparing the new stores, and one that deletes a backup that has something of its own.

## 30. Embedding Model Files (`potpie_engine::embed`, `potpie-cli/src/model.rs`)

The built-in hashing embedder needs no file. Real embeddings need the library of ONNX Runtime and the files of `all-MiniLM-L6-v2`, together about 110 MB. They are in `<home>/models/onnx`, or in the folder that `embedding_cache` names.

- **EMB-1 (Only Setup):** Only `potpie setup` downloads them, unless the mode is `local` or `none`. The daemon and all other commands never use the network for a model.
- **EMB-2 (Pinned):** The program contains the address, the size and the SHA-256 of each file. A file gets its name only after its content matches. Setup checks them again on each run and replaces a damaged one. Another `embedding_model` has no pinned files, so the user puts them there.
- **EMB-3 (Which Library):** ONNX Runtime comes from `ORT_DYLIB_PATH` or from the pinned file, and never from the search path of the system. Windows has an old one there.
- **EMB-4 (Without Files):** `auto` goes on with hashing, and setup says why. `onnx` refuses to start.
