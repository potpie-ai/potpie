# Pot graph write models

Two small [TLA+](https://lamport.azurewebsites.net/tla/tla.html) models cover how a write reaches a pot's graph. [TLC](https://lamport.azurewebsites.net/tla/tools.html) checks every interleaving inside the bounds below. You can read a failure as a sequence of calls. You do not need to write TLA+ to act on one.

- `GraphWrite.tla` models the backend write door: a write either lands as a whole at the revision it was prepared on, or it does not land.
- `PlanCommit.tla` models the plan bookkeeping above the door: the stored plan row tells the truth about whether the plan's write is in the graph.

Both models describe the code at commit `55f096e80009b1a9ac6e1a333467ffd9baf991dd`. They are not a second design. Paths below are under `potpie/context-engine/src/potpie_context_engine/`.

## How to run the checks

From the repo root:

```bash
make check-graph-write
```

That is `scripts/check-graph-write.sh`. It needs Java. It uses `$JAVA` if you set it, then `java` on `PATH`, then Homebrew's `openjdk`, and takes the first one that runs. On first run it downloads `tla2tools.jar` from the TLA+ `v1.8.0` release into `spec/graph-write/.tools/` and checks sha256 `15d103b7e5617780bcc904c0af12f1ad242e2b345c0301136c5be4588f17edac`. The jar reports itself as TLC `2026.10.15.145915`. Nothing else is installed.

The script runs four checks and takes about 25 seconds:

| Check | Config | Must |
| --- | --- | --- |
| graph write contract | `GraphWrite.cfg` | pass |
| plan commit contract | `PlanCommit.cfg` | pass |
| plan commit promise | `PlanCommitPromise.cfg` | fail on `FailedMeansNotLanded` |
| plan commit promise without takeover | `PlanCommitPromiseNoTakeover.cfg` | fail on `FailedMeansNotLanded` |

The two failures are one recorded finding about `commit`. A contract failure, or a promise check that passes, means that the model and the code have diverged, and the script exits non-zero.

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
- FalkorDB and FalkorDB Lite: `_apply_watched` reads under `WATCH` and publishes the batch, the revision bump, and the receipt in one `GRAPH.QUERY`. A `WatchError` restarts the whole bracket.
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

`GraphWrite.cfg` checks six properties. The code keeps all of them.

- `StaleCompareRejected`. A prepared write whose receipt is absent commits only at the revision it was prepared on.
- `ReplayIsStable`. The same mutation id and body returns the stored receipt and writes nothing. A reset that is sent again does not wipe the pot again.
- `DifferentBodyRejected`. The same mutation id and a different body is rejected and writes nothing.
- `ReceiptsStick`. A stored fingerprint is not replaced or deleted, not even by a reset.
- `ResetShape`. A reset that lands adds one to the revision, clears live claims, and stores no receipt but its own.
- `CorrectionPrecision`. A correction that lands closes only the claims that were frozen when it was prepared.

Bounds: revision `0..2`, writers `{w1, w2}`, mutation ids `{m1, m2}` plus one generated id, bodies `{A, B}` plus the reset body, claims `{c1, c2}`. The search visits 72546 distinct states and finishes in about a second.

### How to show that a property can fail

Set `SkipRevisionCheck` to `TRUE` in `GraphWrite.cfg`: TLC violates `StaleCompareRejected`. Set `SkipReceiptLookup` to `TRUE`: TLC stops at the first violation, which is `DifferentBodyRejected`. `ReplayIsStable` and `ReceiptsStick` also fail when a config lists one of them alone. Put the constants back.

`CorrectionPrecision` and `ResetShape` have no constant. Edit a scratch copy of the model: change `live \ Frozen` to `live \ Claims` in `CompareAndApply`, or change `live' = {}` to `live' = live` in `ResetApply`.

### What the graph write model does not cover

- An active graph journal: `FalkorJournal`, `MemoryJournal`, and `EmbeddedJournal`, including restore and the resource guard. A reset refuses while a journal is active.
- `mutation.invalidate`. It applies an unprepared invalidation batch with no planned revision. No product code calls it at this commit. `testing/conformance.py` does.
- Snapshot import and the repair paths (`memory_admin`, `falkordb_repair`, `falkordb_snapshot`). They call `compare_and_apply` with the revision that they read.
- The contents of a batch beyond "the fresh body lands" and "a correction closes only the frozen claims".
- A FalkorDB or Neo4j writer without native atomic execution (`atomic_mutations_supported` false). `_apply_if_current` refuses such a backend.
- Anything past revision 2, or more than two writers, two mutation ids, or two claim keys. A pass covers this model inside those bounds.

## Plan commit model

### What the model represents

One plan, prepared at revision 0. Two callers, `a` and `b`, that each run `commit` for that plan as often as they like. A caller is a thread, a process, or a retry. `commit_status` and `verify_commit` enter the same way and stop after the receipt lookup.

The code is `commit_mutation`, `_complete_execution`, `_fail_unsafe_recovery`, and `commit_status` in `core/mutation_execution_service.py`. `GraphWorkbenchService.commit` in `core/workbench_service.py` calls `commit_mutation`.

The plan row has a status and a commit attempt id. The row changes only through `plan_store.compare_and_set`, which replaces the row when the stored row equals the row that the caller read. The pot has a revision and, for the plan's mutation id, a receipt or none. Two clocks can pass: the claim timeout (`commit_claim_timeout_seconds`, 300 seconds by default) and the plan's `expires_at`.

A step is one plan-store call or one backend call. The code between two calls reads only local values, so the model folds that code into the step before it. `compare_and_apply` is one step, because the graph write model shows that the door is one critical section.

A caller can stop between any two steps. The backend call can raise before it writes. The backend call can also write and then raise: the reply is lost, the `on_change` callback raises, or the embedded store fails after the file replace.

### How each action maps to code

| Action | Code |
| --- | --- |
| `Start` | `commit_mutation` reads `now`, then `plan_store.get`. |
| `LookupAnswers` | `_lookup_mutation_execution`, which calls `mutation.lookup_execution`. It runs for every row, before `commit_mutation` looks at the row's status. A receipt sends the caller to `_complete_execution`. Without a receipt, a `committed`, `conflict`, or `expired` row is refused, and a `committing` row is refused unless `recover_stale` is true and `_commit_attempt_is_stale` is true. `recover_stale` is `True` by default in `commit`, `CommitRequest`, and the CLI. |
| `LookupFails` | The lookup raises or returns `ambiguous`: `_fail_unsafe_recovery`. It stores `error` only when the caller was taking over a stale claim. |
| `Complete`, `Finalize` | `_complete_execution`, with the receipt from the lookup or with the result from the door. It swaps the row to `committed`. |
| `MarkExpired` | The `record.is_expired(now=now)` branch. The swap keeps `commit_attempt_id`. |
| `Version`, `MarkConflict` | `_subgraph_versions` and `_version_conflict` before the reservation, then the swap to `conflict`. The result says "nothing from this plan was applied". |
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

`PlanCommit.cfg` must pass. It checks three properties:

- `AppliedAtMostOnce`. The plan's batch is written to the graph at most once.
- `CommittedMeansLanded`. A plan stored as `committed` has a backend receipt under its mutation id.
- `LandedGetsCommitted`. Once the write is in the graph, callers that keep asking get the row to `committed`, whatever the row said before, and the row stays `committed`.

`LandedGetsCommitted` is a liveness property. It holds under three assumptions, written as `FairSpec`: somebody keeps calling `commit`, `commit_status`, or `verify_commit`, the receipt lookup answers now and then, and a caller that holds the receipt is not killed every time before it stores the result.

`PlanCommitPromise.cfg` and `PlanCommitPromiseNoTakeover.cfg` must fail. They check one property:

- `FailedMeansNotLanded`. A plan is stored as `conflict` or `expired`, and its caller told that nothing was applied, only when the plan wrote nothing.

Bounds: two callers, one plan, revision `0..2`, three commit attempts. The contract search visits 177164 distinct states and finishes in about 20 seconds. The liveness check takes most of that time.

### Finding

`FailedMeansNotLanded` fails on the code as it is. Do not edit the actions or the property to make the check pass.

`commit_mutation` decides that a plan failed from a lookup and a revision that it read earlier. Nothing ties that decision to the backend write. The swap to `conflict` or `expired` succeeds when the plan row has not changed, and a commit attempt that still runs does not change the row until its last step.

`PlanCommitPromise.cfg` fails with this trace:

1. `Start(a)`, `LookupAnswers(a)`, `Version(a)`, `Reserve(a)`. Caller `a` reserves the plan. The row is `committing`.
2. `ClaimTimeoutPasses`. Caller `a` still runs, but the claim is older than `commit_claim_timeout_seconds`.
3. `Start(b)`, `LookupAnswers(b)`. Caller `b` runs `commit`. The backend has no receipt, and the claim is stale, so `b` goes on.
4. `Apply(a)`. The write of caller `a` lands. The revision is 1.
5. `Version(b)`, `MarkConflict(b)`. Caller `b` reads revision 1, which is not the planned revision 0. The swap to `conflict` succeeds, because the row is still the row that `b` read.

The graph holds the write and the backend holds its receipt. Caller `b` is told "nothing from this plan was applied" and to propose again with a fresh idempotency key. Caller `a` is told that the plan state changed to `conflict`. `graph history` lists the stored row.

A second route marks the plan `expired`. Caller `b` finds no receipt, the plan's `expires_at` has passed, and the swap to `expired` succeeds. Caller `a` writes afterwards.

`PlanCommitPromiseNoTakeover.cfg` allows a takeover only after the owner of the claim stopped. The property still fails, with two backend faults:

1. Caller `a` reserves the plan. The backend call raises before it writes. The row is `error`.
2. Caller `a` and caller `b` both retry. Both read the `error` row. Both lookups find no receipt.
3. Caller `a` reserves the plan again. The backend call writes and then raises. The row is `error` again, and equals the row that `b` read.
4. Caller `b` reads revision 1. The swap to `conflict` succeeds.

All three routes were replayed on the real `GraphWorkbenchService` with the in-memory backend. Each run ended with one live claim in the graph, a `completed` backend receipt, and a plan row of `conflict` or `expired`.

The wrong row does not last. `LandedGetsCommitted` passes: the next `commit`, `commit_status`, or `verify_commit` for the plan finds the receipt and swaps the row to `committed`. In each replay, one `commit_status` call did that. `record_once` and `mutate_prepared` make such a call when the same request is sent again.

Harm: one answer is wrong. An agent or a person is told that nothing was written while the write is in the graph, and is told to propose the change again. Until somebody asks about the plan again, `graph history` shows a failed plan for that write.

History: commit `72fb6d11` (#1094) moved the receipt lookup in front of the status checks. Before that commit the wrong row was permanent, because `commit` refused a `conflict` or `expired` plan without a lookup.

### How to show that a property can fail

Three constants turn a contract property red. All are `TRUE` in the checked model.

- `LookupFirst = FALSE` mirrors a `commit_mutation` and a `commit_status` that answer a `committed`, `conflict`, or `expired` row before the receipt lookup. `LandedGetsCommitted` fails.
- `DoorStoresReceipt = FALSE` mirrors a door that writes the batch without its receipt. `CommittedMeansLanded` fails after one commit.
- `DoorKeepsContract = FALSE` mirrors a door that checks neither the receipt nor the revision. `AppliedAtMostOnce` fails: both callers write.

### What the plan commit model does not cover

- A plan whose batch has no work. The door stores a receipt and does not move the revision.
- A plan without a current `PreparedMutation`, and the `invalid` and `abandoned` statuses. `commit_mutation` refuses them before any write.
- Approval, `verify`, the quality snapshot, and the verification that follows `_complete_execution`.
- `propose`, `reserve_idempotency`, and plans that share an idempotency key.
- An `in_flight` lookup result. `commit_mutation` then returns without a write, which is the same as a caller that stops.
- A receipt that is lost. In-memory receipts do not survive the process (`durable_receipts` is false there).
- Anything past two callers, three commit attempts, or revision 2. A pass covers this model inside those bounds.

## How to add a property

Add the formula next to the others in the model. In `GraphWrite.tla` the properties are action properties: `[][P]_vars` means that every real step satisfies `P`, and primed variables are the values after the step. In `PlanCommit.tla` the safety properties are state predicates, listed under `INVARIANT`.

List the property in the contract config if the code keeps it, or in a promise config if you record a promise that the code breaks. Then run `make check-graph-write`. Show that the new property can fail before you trust it.
