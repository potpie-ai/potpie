# Pot graph write models

Two small [TLA+](https://lamport.azurewebsites.net/tla/tla.html) models cover how a write reaches a pot's graph. [TLC](https://lamport.azurewebsites.net/tla/tools.html) checks every interleaving inside the bounds below. You can read a failure as a sequence of calls. You do not need to write TLA+ to act on one.

- `GraphWrite.tla` models the backend write door: a write either lands as a whole at the revision it was prepared on, or it does not land.
- `PlanCommit.tla` models the plan bookkeeping above the door: the stored plan row tells the truth about whether the plan's write is in the graph.

`GraphWrite.tla` describes the code at commit `ee4a246fe89a05cf57cdaddf242670a6247f38b5`. `PlanCommit.tla` describes the code at commit `8391eff0fae63faff58947aa9f672b54182b683d`. The models are not a second design. Paths below are under `potpie/context-engine/src/potpie_context_engine/`.

## How to run the checks

From the repo root:

```bash
make check-graph-write
```

That is `scripts/check-graph-write.sh`. It needs Java. It uses `$JAVA` if you set it, then `java` on `PATH`, then Homebrew's `openjdk`, and takes the first one that runs. On first run it downloads `tla2tools.jar` from the TLA+ `v1.7.4` release into `spec/graph-write/.tools/` and checks sha256 `936a262061c914694dfd669a543be24573c45d5aa0ff20a8b96b23d01e050e88`. The jar reports itself as TLC `2.19`. Nothing else is installed.

The pin is `v1.7.4` because the `v1.8.0` release is rebuilt from `master`, and its jar changes without notice. To move the pin, pick a release that is not rebuilt, and update the URL and the checksum in the script together.

The script runs two checks and takes about 30 seconds:

| Check | Config | Must |
| --- | --- | --- |
| graph write contract | `GraphWrite.cfg` | pass |
| plan commit contract | `PlanCommit.cfg` | pass |

A failure means that the code breaks a property or that the model and the code have diverged. The script exits non-zero.

`-deadlock` is set because a state at the revision bound has no next step. That state is the bound, not a stuck protocol.

## How to read a counterexample

TLC prints `State 1`, `State 2`, and so on. The angle brackets name the action. Read the trace as calls, in order, against the tables below. If the code cannot take one of the steps, the model is wrong. If the code can take every step, the code breaks the property named at the top of the error.

A trace that ends in `Stuttering` is a liveness failure: the system can stay in the last state forever although the property says that something must still happen.

## Graph write model

### What the model represents

One pot. Two writers. A writer either prepares a write and runs it, or requests a reset and runs it.

The pot has a revision, the set of live claim keys, a slot that names the body that last landed, and a receipt for each mutation id. A receipt stores the body fingerprint. `c1` is the claim whose closure a correction froze when it was prepared. `c2` is another live claim on the same edge that preparation did not select.

A step is one indivisible critical section in the code:

- In memory: `apply_transaction` holds `state_lock` from the receipt lookup to the publication of the new store, revision, and receipt.
- Embedded JSON and Ladybug: `EmbeddedGraphBackend._apply_once` holds the store lock across load, apply, persist, and adopt.
- FalkorDB and FalkorDB Lite: `_apply_watched` reads the revision and the receipt of its own mutation id under `WATCH`, and publishes the batch, the revision bump, and the receipt in one `GRAPH.QUERY`. A `WatchError` restarts the whole bracket.
- Neo4j: `apply_atomic` runs inside one transaction that locks the `PotpieRevision` node first.

TLC does not interleave inside those sections.

### How each action maps to code

| Action | Code |
| --- | --- |
| `Prepare` | `propose_mutation` in `core/mutation_preparation.py`. It reads `current_version`, lowers the request, freezes correction closures, and stores a `PreparedMutation` with `mutation_id`, `batch_fingerprint`, and `expected_version`. `GraphWorkbenchService.commit`, `GraphService.mutate` (through `mutate_prepared`), and `GraphService.record` (through `record_once`) all prepare this way. |
| `CompareAndApply` | `compare_and_apply` with the prepared mutation in `provenance_context`. The receipt lookup comes first. The same mutation id and the same body returns the stored result and does not write. The same id and a different body raises `MutationExecutionReuseError`. A new id commits only when the pot revision equals `prepared.expected_version`, then bumps the revision and stores the receipt. `SkipRevisionCheck` deletes that comparison. `SkipReceiptLookup` deletes the lookup. Both constants are `FALSE` in the checked model. |
| `RequestReset` | `reset_context` in `application/services/context_reset.py`, or `hard_reset_pot`. The caller reads no graph state, so the request has no planned revision. The caller can pass a mutation id. If it does not, the backend generates one (`gen` in the model). |
| `ResetApply` | `mutation.reset_pot`, which is `mutation.apply` of `MutationBatch(reset_pot=True)` with no prepared mutation. The receipt lookup comes first. No revision is compared: FalkorDB retries at the revision it reads, and the other backends do not compare. The reset deletes the pot's entities and claims, adds one to the revision, and keeps every receipt. |

Backend functions behind `CompareAndApply` and `ResetApply`:

- In memory: `_Mutation.compare_and_apply`, `_Mutation.apply`, `_Mutation.reset_pot`, all through `memory_transaction.apply_transaction`. The reset effect is `memory_admin.apply_reset`.
- Embedded JSON and Ladybug: `EmbeddedGraphBackend._apply_once`, which runs the in-memory transaction on the loaded state and then `_persist`.
- FalkorDB and FalkorDB Lite: `falkordb_atomic.apply_atomic` and `_apply_watched`, reached from `FalkorDBGraphBackend._compare_and_apply_sync`. The reset effect is `falkordb_admin.compile_administration`.
- Neo4j: `neo4j_atomic.apply_atomic`. The reset effect is `neo4j_snapshot_write.reset_graph`.

The revision check on a prepared write has two homes, and both must go for the check to disappear: the comparison inside each door, and `complete_execution` in `adapters/outbound/graph/_mutation_execution.py`.

A correction's effect is the frozen closure list. `prepare_claim_closures` in `core/claim_corrections.py` freezes the selected incarnations when the plan is prepared. At apply time `_Mutation._apply_closures`, `cypher_claim_writes.close_claims`, and `falkordb_claim_candidates.prepare_native_claims` close exactly those records and do not select again.

### Properties

`GraphWrite.cfg` checks seven properties. The code keeps all of them.

- `StaleCompareRejected`. A prepared write whose receipt is absent commits only at the revision it was prepared on.
- `FreshWriteLands`. A prepared write whose receipt is absent, at the revision it was prepared on, lands: it adds one to the revision and stores its receipt. A commit puts its body in the slot. A correction closes every claim that it froze.
- `ReplayIsStable`. The same mutation id and body returns the stored receipt and writes nothing. A reset that is sent again does not wipe the pot again.
- `DifferentBodyRejected`. The same mutation id and a different body is rejected and writes nothing.
- `ReceiptsStick`. A stored fingerprint is not replaced or deleted, not even by a reset.
- `ResetShape`. A reset whose receipt is absent lands: it adds one to the revision, clears live claims, and stores its own receipt and no other. A reset with a generated id has no tracked receipt.
- `CorrectionPrecision`. A correction that lands closes only the claims that were frozen when it was prepared.

Bounds: revision `0..2`, writers `{w1, w2}`, mutation ids `{m1, m2}` plus one generated id, bodies `{A, B}` plus the reset body, claims `{c1, c2}`. The search visits 72546 distinct states and finishes in about a second.

### How to show that a property can fail

Set `SkipRevisionCheck` to `TRUE` in `GraphWrite.cfg`: TLC violates `StaleCompareRejected`. Set `SkipReceiptLookup` to `TRUE`: TLC stops at the first violation, which is `DifferentBodyRejected`. `ReplayIsStable` and `ReceiptsStick` also fail when a config lists one of them alone. Put the constants back.

`CorrectionPrecision`, `FreshWriteLands`, and `ResetShape` have no constant. Edit a scratch copy of the model, one change at a time:

- `CorrectionPrecision`: change `live \ Frozen` to `live \ Claims` in `CompareAndApply`.
- `FreshWriteLands`: in the branch of `CompareAndApply` that writes, change `revision + 1` to `revision`, change `StoreReceipt(w)` to `receipts' = receipts`, or change `live \ Frozen` to `live`.
- `ResetShape`: in the branch of `ResetApply` that writes, change `revision + 1` to `revision`, change `live' = {}` to `live' = live`, or change `StoreReceipt(w)` to `receipts' = receipts`.

### What the graph write model does not cover

- An active graph journal: `FalkorJournal`, `MemoryJournal`, and `EmbeddedJournal`, including restore and the resource guard. A reset refuses while a journal is active.
- `mutation.invalidate`. It applies an unprepared invalidation batch with no planned revision. No product code calls it at this commit. `testing/conformance.py` does.
- Snapshot import and the repair paths (`memory_admin`, `falkordb_repair`, `falkordb_snapshot`). They call `compare_and_apply` with the revision that they read.
- A FalkorDB pot whose stored revision is missing or below its receipts, or whose receipts are malformed or duplicated. A write checks its own receipt only (`read_revision` in `adapters/outbound/graph/falkordb_revision.py`). `read_revision(complete=True)` checks the whole pot for doctor, repair, and snapshots. In the model the revision only goes up.
- A prepared batch with no work. The door stores its receipt and does not move the revision (`batch_has_work` in `core/mutation_execution.py`). Every body in the model has work.
- The contents of a batch beyond "the fresh body lands" and "a correction closes only the frozen claims".
- A FalkorDB or Neo4j writer without native atomic execution (`atomic_mutations_supported` false). `_apply_if_current` refuses such a backend.
- Anything past revision 2, or more than two writers, two mutation ids, or two claim keys. A pass covers this model inside those bounds.

## Plan commit model

### What the model represents

One plan, prepared at revision 0. Two callers, `a` and `b`, that each run `commit` for that plan as often as they like. A caller is a thread, a process, or a retry. `commit_status` and `verify_commit` enter the same way and stop after the receipt lookup.

The code is `commit_mutation`, `_complete_execution`, `_fail_unsafe_recovery`, `_refuse_unresolved`, `_answer_unless_absent`, and `commit_status` in `core/mutation_execution_service.py`. `GraphWorkbenchService.commit` in `core/workbench_service.py` calls `commit_mutation`.

The plan row has a status and a commit attempt id. The row changes only through `plan_store.compare_and_set`, which replaces the row when the stored row equals the row that the caller read. `LocalSqliteGraphPlanStore` compares the whole stored record and writes the replacement inside one `BEGIN IMMEDIATE` transaction. `InMemoryGraphPlanStore` does both under one lock. The pot has a revision and, for the plan's mutation id, a receipt or none. Two clocks can pass: the claim timeout (`commit_claim_timeout_seconds`, 300 seconds by default) and the plan's `expires_at`.

A step is one plan-store call or one backend call. The code between two calls reads only local values, so the model folds that code into the step before it. `compare_and_apply` is one step, because the graph write model shows that the door is one critical section.

A caller can stop between any two steps. The backend call can raise before it writes. The backend call can also write and then raise: the reply is lost, the `on_change` callback raises, or the embedded store fails after the file replace.

### How each action maps to code

| Action | Code |
| --- | --- |
| `Start` | `commit_mutation` reads `now`, then `plan_store.get`. |
| `LookupAnswers` | `_lookup_mutation_execution`, which calls `mutation.lookup_execution`. It runs for every row, before `commit_mutation` looks at the row's status, its claim, or its expiry. A receipt sends the caller to `_complete_execution`. Without a receipt, the row decides (`FromRow` in the model). A `committed`, `conflict`, or `expired` row is refused. A `committing` row is refused unless `recover_stale` is true and `_commit_attempt_is_stale` is true. `recover_stale` is `True` by default in `commit`, `CommitRequest`, and the CLI. |
| `LookupFails` | The lookup on entry or a second lookup raises or returns `ambiguous`: `_fail_unsafe_recovery`. It stores `error` only when the caller was taking over a stale claim. |
| `Complete`, `Finalize` | `_complete_execution`, with the receipt from a lookup or with the result from the door. It swaps the row to `committed`. |
| `MarkExpired` | The swap to `expired` in the `record.is_expired(now=now)` branch. A row that never reserved a commit attempt goes straight to it. A `committing` or `error` row (`_ATTEMPTED_PLAN_STATUSES`) reaches it only through `ExpiredVersion` and `Recheck`. The result says "plan expired before commit". |
| `ExpiredVersion` | `_subgraph_versions` and `_version_conflict` in that branch, for a `committing` or `error` row. |
| `ExpiredUnresolved` | The revision is still the planned one, so the earlier attempt may still land: `_refuse_unresolved` with `plan_expired_unresolved`. A stale `committing` row becomes `error`. An `error` row stays as it is. The result does not say whether the write landed. |
| `Version` | `_subgraph_versions` and `_version_conflict` before the reservation. |
| `Recheck` | `_answer_unless_absent`: the second `_lookup_mutation_execution`, which runs after `Version` or `ExpiredVersion` saw a moved revision. A receipt sends the caller to `_complete_execution`. |
| `MarkConflict` | The swap to `conflict` after the second lookup found no receipt. The result says "nothing from this plan was applied". |
| `Reserve` | The swap to `committing` with a new `commit_attempt_id` and `commit_attempt_started_at`. |
| `Apply` | `_apply_if_current` in `core/mutation_state.py`, which calls `mutation.compare_and_apply` with the prepared mutation. |
| `ApplyConflict` | The `result is None` branch. The result of that swap is ignored. |
| `ApplyError` | The `except Exception` branch and the `not result.ok` branch. |
| `Crash` | The process stops, or the call returns without a further store or backend call. |
| `OtherWrite` | Any other write to the pot: another plan, a record, a reset. |
| `ClaimTimeoutPasses` | `_commit_attempt_is_stale` in `core/mutation_state.py` compares `now` with `commit_attempt_started_at`. It cannot tell whether the owner of the claim still runs. |
| `PlanTtlPasses` | `GraphMutationPlanRecord.is_expired` in `core/graph_plans.py`. |

The model keeps three fields of `GraphMutationPlanRecord`. Two real rows that differ only in other fields are one row in the model. For `error` rows that is what the code does: `commit_mutation` builds the `error` row from the reserved row, clears the attempt fields, and sets a fixed `detail`, so the `error` row after a second failed attempt equals the `error` row after the first.

### Properties

`PlanCommit.cfg` must pass. It checks five properties:

- `AppliedAtMostOnce`. The plan's batch is written to the graph at most once.
- `CommittedMeansLanded`. A plan stored as `committed` has a backend receipt under its mutation id.
- `FailedMeansNotLanded`. A plan is stored as `conflict` or `expired`, and its caller told that nothing was applied, only when the plan wrote nothing.
- `ExpiredPlanStartsNoAttempt`. A call that saw the plan expired on entry reserves no commit attempt. An attempt that was reserved before the plan expired can still finish.
- `LandedGetsCommitted`. Once the write is in the graph, callers that keep asking get the row to `committed`, whatever the row said before, and the row stays `committed`.

`LandedGetsCommitted` is a liveness property. It holds under three assumptions, written as `FairSpec`: somebody keeps calling `commit`, `commit_status`, or `verify_commit`, the receipt lookup answers now and then, and a caller that holds the receipt is not killed every time before it stores the result.

Bounds: two callers, one plan, revision `0..2`, three commit attempts. The search visits 206097 distinct states and finishes in about 25 seconds. The liveness check takes most of that time.

### Why a failed plan wrote nothing

`conflict` and `expired` both tell the caller that nothing from the plan was applied. `commit_mutation` proves that before it stores either status:

- `conflict` before the reservation. The revision moved, and a lookup made after that read found no receipt. `compare_and_apply` refuses a prepared mutation when the revision is not the planned one, and the revision never goes back. No attempt for this plan can land after that lookup.
- `conflict` from the door. `compare_and_apply` itself refused the write.
- `expired` for a row that never reserved a commit attempt. The swap succeeds only when the row is still that row, so no attempt started.
- `expired` for a row that reserved one. The same proof as for `conflict`: the revision moved, and a lookup made after that read found no receipt.

A plan can expire after a commit attempt started while the revision is still the planned one. That attempt may still write, so `commit` refuses the plan with status `error` and detail `plan_expired_unresolved`, and the result does not say that nothing was applied. No new write starts for the plan. A later call stores `committed` when it finds the receipt, or `expired` when the revision has moved and no receipt exists.

History: before commit `7f16d757`, `commit_mutation` stored `conflict` from the lookup that it made on entry, and stored `expired` for any row. `FailedMeansNotLanded` failed by three routes, and each route was replayed on the real `GraphWorkbenchService` with the in-memory backend:

- A caller took over a stale claim while the owner of the claim still ran. The owner's write landed between the caller's lookup and its revision read. The caller stored `conflict`.
- The same takeover, with the plan's `expires_at` in the past. The caller stored `expired`, and the owner wrote afterwards.
- No takeover. A backend call raised before it wrote, then two retries overlapped. One retry wrote and then got an exception, which left an `error` row equal to the row that the other retry had read. The other retry stored `conflict`.

The regression tests are in `potpie/context-engine/tests/unit/durability/test_mutation_recovery_contract.py`.

### How to show that a property can fail

Six constants turn a property red. All are `TRUE` in the checked model.

- `ChecksExpiry = FALSE` mirrors a `commit_mutation` without the `record.is_expired(now=now)` branch. `ExpiredPlanStartsNoAttempt` fails: a call that saw the plan expired reserves it.
- `RecheckReceipt = FALSE` mirrors a `commit_mutation` that stores `conflict` or `expired` for a moved revision without the second lookup. `FailedMeansNotLanded` fails.
- `ExpiryNeedsProof = FALSE` mirrors a `commit_mutation` that stores `expired` for a `committing` or `error` row as it does for a row without an attempt. `FailedMeansNotLanded` fails.
- `LookupFirst = FALSE` mirrors a `commit_mutation` and a `commit_status` that answer from the row's status, claim, and expiry before the receipt lookup. `LandedGetsCommitted` fails. One route: the caller that wrote stops while its claim is live, and every later caller is refused for that claim without a lookup.
- `DoorStoresReceipt = FALSE` mirrors a door that writes the batch without its receipt. `CommittedMeansLanded` fails after one commit.
- `DoorKeepsContract = FALSE` mirrors a door that checks neither the receipt nor the revision. `AppliedAtMostOnce` fails: both callers write.

`OwnerDiesBeforeTimeout` is `FALSE` in the checked model: a claim can go stale while its owner still runs. `TRUE` allows a takeover only after the owner stopped. `RecheckReceipt = FALSE` still fails with it, by the route without a takeover.

The comparison in `compare_and_set` has no constant. In a scratch copy of the model, remove `plan = rec[c]` from `SwapAndReturn` and from `Reserve`: `FailedMeansNotLanded` fails.

### What the plan commit model does not cover

- A plan whose batch has no work. The door stores a receipt and does not move the revision.
- A plan without a current `PreparedMutation`, and the `invalid` and `abandoned` statuses. `commit_mutation` refuses them before any write.
- Approval, `verify`, the quality snapshot, and the verification that follows `_complete_execution`.
- `propose`, `reserve_idempotency`, and plans that share an idempotency key.
- An `in_flight` lookup result, from the first or the second lookup. `commit_mutation` then returns without a write, which is the same as a caller that stops.
- Whether a plan that expired after a commit attempt started, and that never wrote, reaches `expired`. Its row stays `error` until another write moves the revision and somebody asks about the plan again.
- A receipt that is lost. In-memory receipts do not survive the process (`durable_receipts` is false there).
- Anything past two callers, three commit attempts, or revision 2. A pass covers this model inside those bounds.

## How to add a property

Add the formula next to the others in the model. In `GraphWrite.tla` the properties are action properties: `[][P]_vars` means that every real step satisfies `P`, and primed variables are the values after the step. In `PlanCommit.tla` the safety properties are state predicates, listed under `INVARIANT`.

List the property in the model's config. Then run `make check-graph-write`. Show that the new property can fail before you trust it. If the code breaks the property, report the trace as a finding. Do not weaken the property to make the check pass.
