---
name: verify-plan-commit
description: "Checks the graph plan commit state machine with TLC after a change to GraphWorkbenchService.commit, commit_mutation, commit_status, stale commit recovery (recover_stale), mutation receipt lookup, plan statuses, or the plan store compare_and_set. Use when those change, when a PlanCommit counterexample needs reading, or when the model may no longer match the code."
---

# Verify the plan commit state machine

`spec/graph-write/PlanCommit.tla` models `GraphWorkbenchService.commit` for one plan and two concurrent callers. It checks that the stored plan row tells the truth about whether the plan's write is in the graph. A passing contract run covers every interleaving inside the bounds in `spec/graph-write/README.md`, section "Plan commit model". It does not cover the rest of the workbench.

Read that README section before you edit the model. It maps each action to code and lists what the model leaves out.

The backend door below `commit` (`compare_and_apply`, `mutation.apply`, `reset_pot`) has its own model, `spec/graph-write/GraphWrite.tla`, and its own skill, `.agents/skills/verify-graph-write/SKILL.md`. Use that skill for a change to the door.

`propose` and the idempotency key that binds a retried request to one plan have their own model, `spec/graph-write/IdempotencyKey.tla`, and their own skill, `.agents/skills/verify-idempotency-key/SKILL.md`. That model treats `commit` as one step, so a change to what `commit` does for a row as a whole (which statuses it refuses, when it stores `conflict` or `expired`) needs that skill too.

If covered code changed in commits that nobody checked with this skill, use `/maintain-formal-verification-skill` first.

## When a change touches this model

A change touches the model when it edits a function in the coverage record below, or when it adds a writer of the plan row's `status`, `commit_attempt_id`, or `commit_attempt_started_at`. A change to result text, logging, approval, or `verify` does not, unless it moves a plan-store call or a backend call.

Ask of every such change: does it add, remove, or reorder a `plan_store.get`, a `plan_store.compare_and_set`, a `lookup_execution`, a `current_version` read, or a `compare_and_apply` inside `commit_mutation` or `commit_status`? Each of those calls is one action in the model. Four orders must stay:

- The receipt lookup runs before every check of the row's status, its claim, and its expiry.
- A swap to `conflict` follows a receipt lookup that ran after the revision read.
- The expiry check runs before the reservation, and every path of the expiry branch returns.
- A swap to `expired` applies to a row that never reserved a commit attempt. For a `committing` or `error` row, it follows a revision read that saw a moved revision, and then a receipt lookup.

## Run

From the repo root:

```bash
make check-graph-write
```

The command needs Java and takes about 45 seconds. The script finds Homebrew's `openjdk` on macOS. Set `JAVA=/path/to/java` to use another runtime. The script downloads the pinned `tla2tools.jar` on first run.

The command runs all three models. For this model, `plan commit contract` must pass. This model has no recorded finding. A failure of `plan commit contract` is a bug until you have replayed the trace and found a step that the code cannot take.

Read every TLC result with the `/statechart` skill. It tells each violation as its shortest path in plain words, and draws the state chart when a check passes.

## Properties

`PlanCommit.cfg` checks five properties:

- `AppliedAtMostOnce`. The plan's batch is written to the graph at most once.
- `CommittedMeansLanded`. A plan stored as `committed` has a backend receipt under its mutation id.
- `FailedMeansNotLanded`. A plan is stored as `conflict` or `expired`, and its caller told that nothing was applied, only when the plan wrote nothing.
- `ExpiredPlanStartsNoAttempt`. A call that saw the plan expired on entry reserves no commit attempt. An attempt that was reserved before the plan expired can still finish.
- `LandedGetsCommitted`. Once the write is in the graph, callers that keep asking get the row to `committed`, and the row stays `committed`. This is a liveness property. A failure ends in `Stuttering` or in `Back to state`.

The README section "Why a failed plan wrote nothing" says how `commit_mutation` keeps `FailedMeansNotLanded`, and lists the three routes by which the property failed before commit `7f16d757`.

## Tell a bug from a modeling error

Replay the printed states in order against the functions in the coverage record.

- If the code cannot take one of the steps, the model is wrong. Fix the action. Keep one plan-store call or one backend call per action. Do not merge two calls into one action to make a trace disappear.
- If the code can take every step, the code breaks the property. Report the trace in the code's words. Do not change product code unless the user asks. Do not delete the property, and do not add a guard to an action so that the trace disappears.

To confirm a trace on the real code, drive `GraphWorkbenchService.commit` from two threads with `InMemoryGraphBackend` and `InMemoryGraphPlanStore`. Wrap `compare_and_apply` and `lookup_execution` on the backend's mutation class so that each caller waits at the step that the trace names. Set `commit_claim_timeout_seconds=1` to let a claim go stale. The nearest existing tests are in `potpie/context-engine/tests/unit/durability/test_mutation_recovery_contract.py`. They land an earlier attempt from inside a wrapped `lookup_execution`, which needs no threads.

## Update the model when the code change is intended

1. Read the diff of every covered function. Map each changed call to an action in `PlanCommit.tla`.
2. Change the action to match the new code. If the order of two calls changed, change the order of the two actions.
3. Change a property only when the promise changed on purpose. Cite the docstring, test, or commit message that says so, and write down the old wording and the new wording.
4. Run `make check-graph-write`.
5. Show that each property can still fail. Set each of these to `FALSE` in `PlanCommit.cfg`, one at a time, and confirm the violation: `ChecksExpiry` violates `ExpiredPlanStartsNoAttempt`, `RecheckReceipt` and `ExpiryNeedsProof` each violate `FailedMeansNotLanded`, `LookupFirst` violates `LandedGetsCommitted`, `DoorStoresReceipt` violates `CommittedMeansLanded`, and `DoorKeepsContract` violates `AppliedAtMostOnce`. Set all six back to `TRUE` and run the command again.
6. Move the sync commit below to the commit you checked. Move it only after step 4 ran on that commit.

The last scratch changes that were checked and reverted. These four were on `commit_mutation` at commit `7f16d757`:

- The second lookup and the expiry proof were taken out (the file as of `f6abe0b8`). Tests in `test_mutation_recovery_contract.py` failed, and a two-thread replay stored `conflict` or `expired` for a landed write on three routes of three. `RecheckReceipt = FALSE` and `ExpiryNeedsProof = FALSE` mirror that change, and TLC violated `FailedMeansNotLanded` for each.
- The second lookup was taken out of the expiry branch only. `test_own_write_landing_during_commit_is_committed_not_failed` failed for an expired plan: the row said `expired` for a landed write.
- The expiry check was disabled. Five tests in the same file failed, among them `test_expiry_before_any_attempt_is_still_expired`: an expired plan was reserved and written. `ChecksExpiry = FALSE` mirrors that change, and TLC violated `ExpiredPlanStartsNoAttempt`.
- The receipt from the lookup on entry was used only for a row that was not final, not `committing`, and not expired. Tests in the same file failed, among them the case of a live claim with `recover_stale=False`. `LookupFirst = FALSE` mirrors that change, and TLC violated `LandedGetsCommitted`.

This one was on the plan store at commit `8391eff0`, after `main` replaced the JSON plan store with `LocalSqliteGraphPlanStore`:

- The comparison was taken out of `LocalSqliteGraphPlanStore.compare_and_set`. `test_local_sqlite_plan_store_rejects_a_stale_state_transition` and `test_local_sqlite_plan_store_compare_and_set_is_process_safe` in `tests/unit/mutations/test_graph_workbench_plans.py` failed. The same change in a scratch copy of the model, `SwapAndReturn` and `Reserve` without `plan = rec[c]`, violated `FailedMeansNotLanded`.

The last intended promise change: commit `7f16d757` ("Stop commit from reporting a landed plan as conflict or expired") made `commit_mutation` keep `FailedMeansNotLanded`. The property kept its formula and its wording, and moved from two configs that had to fail into `PlanCommit.cfg`. The same commit changed what `commit` answers for a plan that expired after a commit attempt started. The answer was `expired` in every case. It is now `expired` only when the revision has moved and no receipt exists, `committed` when a receipt exists, and `error` with `plan_expired_unresolved` otherwise. The commit message and the `test_expiry_after_an_attempt_*` tests say so.

Before that, commit `72fb6d11` (#1094, "make plan persistence and public recovery crash-safe") moved the receipt lookup in front of the status checks. `LandedGetsCommitted` is new with that change.

## Coverage

Sync commit: `8391eff0fae63faff58947aa9f672b54182b683d`

The model was confirmed against these functions at that commit. Paths are under `potpie/context-engine/src/potpie_context_engine/`.

| File | Functions |
| --- | --- |
| `core/mutation_execution_service.py` | `commit_mutation`, `_complete_execution`, `_fail_unsafe_recovery`, `_refuse_unresolved`, `_answer_unless_absent`, `_ATTEMPTED_PLAN_STATUSES`, `commit_status`, `verify_commit` |
| `core/mutation_state.py` | `_apply_if_current`, `_lookup_mutation_execution`, `_commit_attempt_is_stale`, `_subgraph_versions`, `_version_conflict`, `_commit_state_changed_result`, `_execution_matches_record` |
| `core/workbench_service.py` | `GraphWorkbenchService.commit`, `commit_status`, `verify_commit` (they pass `recover_stale` and the plan id through) |
| `core/graph_plans.py` | `GraphMutationPlanStatus`, `TERMINAL_PLAN_STATUSES`, `GraphMutationPlanRecord` (its fields, `validate_prepared`, and `is_expired`) |
| `core/ports/graph/plan_store.py` | `GraphPlanStorePort.compare_and_set`, `get` |
| `core/mutation_plan_store.py` | `InMemoryGraphPlanStore.compare_and_set`, `get` |
| `adapters/outbound/graph/plan_stores/local_sqlite.py` | `LocalSqliteGraphPlanStore.compare_and_set`, `get`, `_transaction` |
| `core/runtime.py` | `commit` and `commit_async`, which pass `recover_stale` through |
| `requests.py` | `CommitRequest.recover_stale` (default `True`) |

The model also relies on `compare_and_apply` and `lookup_execution` of the atomic backends. Their coverage record is in `.agents/skills/verify-graph-write/SKILL.md`.

To see whether covered code changed since the sync commit:

```bash
git diff --stat 8391eff0fae63faff58947aa9f672b54182b683d -- \
  potpie/context-engine/src/potpie_context_engine/core/mutation_execution_service.py \
  potpie/context-engine/src/potpie_context_engine/core/mutation_state.py \
  potpie/context-engine/src/potpie_context_engine/core/workbench_service.py \
  potpie/context-engine/src/potpie_context_engine/core/graph_plans.py \
  potpie/context-engine/src/potpie_context_engine/core/ports/graph/plan_store.py \
  potpie/context-engine/src/potpie_context_engine/core/mutation_plan_store.py \
  potpie/context-engine/src/potpie_context_engine/adapters/outbound/graph/plan_stores/local_sqlite.py \
  potpie/context-engine/src/potpie_context_engine/core/runtime.py \
  potpie/context-engine/src/potpie_context_engine/requests.py
```
