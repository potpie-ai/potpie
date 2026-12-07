---
name: verify-plan-commit
description: "Checks the graph plan commit state machine with TLC after a change to GraphWorkbenchService.commit, commit_mutation, commit_status, stale commit recovery (recover_stale), mutation receipt lookup, plan statuses, or the plan store compare_and_set. Use when those change, when a PlanCommit counterexample needs reading, or when the model may no longer match the code."
---

# Verify the plan commit state machine

`spec/graph-write/PlanCommit.tla` models `GraphWorkbenchService.commit` for one plan and two concurrent callers. It checks that the stored plan row tells the truth about whether the plan's write is in the graph. A passing contract run covers every interleaving inside the bounds in `spec/graph-write/README.md`, section "Plan commit model". It does not cover the rest of the workbench.

Read that README section before you edit the model. It maps each action to code and lists what the model leaves out.

The backend door below `commit` (`compare_and_apply`, `mutation.apply`, `reset_pot`) has its own model, `spec/graph-write/GraphWrite.tla`, and its own skill, `.cursor/skills/verify-graph-write/SKILL.md`. Use that skill for a change to the door.

If covered code changed in commits that nobody checked with this skill, use `/maintain-formal-verification-skill` first.

## When a change touches this model

A change touches the model when it edits a function in the coverage record below, or when it adds a writer of the plan row's `status`, `commit_attempt_id`, or `commit_attempt_started_at`. A change to result text, logging, approval, or `verify` does not, unless it moves a plan-store call or a backend call.

Ask of every such change: does it add, remove, or reorder a `plan_store.get`, a `plan_store.compare_and_set`, a `lookup_execution`, a `current_version` read, or a `compare_and_apply` inside `commit_mutation` or `commit_status`? Each of those calls is one action in the model. The receipt lookup must stay in front of every check of the row's status.

## Run

From the repo root:

```bash
make check-graph-write
```

The command needs Java and takes about 25 seconds. The script finds Homebrew's `openjdk` on macOS. Set `JAVA=/path/to/java` to use another runtime. The script downloads the pinned `tla2tools.jar` on first run.

The command runs both models. For this model:

- `plan commit contract` must pass. It checks `AppliedAtMostOnce`, `CommittedMeansLanded`, and `LandedGetsCommitted`.
- `plan commit promise` must fail on `FailedMeansNotLanded`. That failure is a recorded finding.
- `plan commit promise without takeover` must fail on `FailedMeansNotLanded`. That failure is the same finding by a second route.

Exit 0 means that the contract passed and the recorded finding reproduced. Exit 0 does not mean that `commit` keeps `FailedMeansNotLanded`.

Read every TLC result with the `/statechart` skill. It tells each violation as its shortest path in plain words, and draws the state chart when a check passes.

## Properties

Contract, in `PlanCommit.cfg`. The code keeps these:

- `AppliedAtMostOnce`. The plan's batch is written to the graph at most once.
- `CommittedMeansLanded`. A plan stored as `committed` has a backend receipt under its mutation id.
- `LandedGetsCommitted`. Once the write is in the graph, callers that keep asking get the row to `committed`, and the row stays `committed`. This is a liveness property. A failure ends in `Stuttering`.

Promise, in `PlanCommitPromise.cfg` and `PlanCommitPromiseNoTakeover.cfg`. The code breaks this one. Leave the failure in place:

- `FailedMeansNotLanded`. A plan is stored as `conflict` or `expired`, and its caller told that nothing was applied, only when the plan wrote nothing.

The recorded finding, as calls:

1. Caller `a` runs `commit` and reserves the plan. The row is `committing`.
2. The claim timeout passes while `a` still runs.
3. Caller `b` runs `commit`. `recover_stale` is `True` by default. `_lookup_mutation_execution` finds no receipt.
4. The `compare_and_apply` of `a` lands.
5. Caller `b` reads the moved revision and swaps the row to `conflict`. The swap succeeds because `a` has not changed the row since `b` read it.

The write is in the graph. Caller `b` is told "nothing from this plan was applied". The row says `conflict` until the next `commit`, `commit_status`, or `verify_commit` for the plan finds the receipt and repairs it. The README has the `expired` route and the route without a takeover.

## Tell a bug from a modeling error

Replay the printed states in order against the functions in the coverage record.

- If the code cannot take one of the steps, the model is wrong. Fix the action. Keep one plan-store call or one backend call per action. Do not merge two calls into one action to make a trace disappear.
- If the code can take every step, the code breaks the property. Report the trace in the code's words. Do not change product code unless the user asks. Do not delete the property, and do not add a guard to an action so that the trace disappears.
- A failure of `FailedMeansNotLanded` in the two promise checks is the recorded finding, not drift.

To confirm a trace on the real code, drive `GraphWorkbenchService.commit` from two threads with `InMemoryGraphBackend` and `InMemoryGraphPlanStore`. Wrap `compare_and_apply` and `lookup_execution` on the backend's mutation class so that each caller waits at the step that the trace names. Set `commit_claim_timeout_seconds=1` to let a claim go stale. `test_public_async_runtime_recovers_a_stale_commit_attempt` in `potpie/context-engine/tests/conformance/runtime/test_public_graph_runtime.py` is the nearest existing test.

## Update the model when the code change is intended

1. Read the diff of every covered function. Map each changed call to an action in `PlanCommit.tla`.
2. Change the action to match the new code. If the order of two calls changed, change the order of the two actions.
3. Change a property only when the promise changed on purpose. Cite the docstring, test, or commit message that says so, and write down the old wording and the new wording.
4. Run `make check-graph-write`.
5. If a promise check now passes, the script exits non-zero and says so. Confirm from the code that the fix is real, move `FailedMeansNotLanded` to `PlanCommit.cfg`, and remove the matching `expect_finding` line from `scripts/check-graph-write.sh`.
6. Show that the contract properties can still fail. Set each of these to `FALSE` in `PlanCommit.cfg`, one at a time, and confirm the violation: `LookupFirst` violates `LandedGetsCommitted`, `DoorStoresReceipt` violates `CommittedMeansLanded`, and `DoorKeepsContract` violates `AppliedAtMostOnce`. Set all three back to `TRUE` and run the command again.
7. Move the sync commit below to the commit you checked. Move it only after step 4 ran on that commit.

The last scratch change that was checked and reverted: `commit_mutation` and `commit_status` returned for a `conflict`, `expired`, or `committed` row before the receipt lookup. On the real code, `commit_status` then left a `conflict` row in place for a write that was in the graph. `LookupFirst = FALSE` mirrors that change, and TLC violated `LandedGetsCommitted`.

The last intended promise change: commit `72fb6d11` (#1094, "make plan persistence and public recovery crash-safe") moved the receipt lookup in front of the status checks. `LandedGetsCommitted` is new with that change. `FailedMeansNotLanded` kept its formula. Its wording changed from "A plan stored as conflict or expired wrote nothing" to "A plan is stored as conflict or expired, and its caller told that nothing was applied, only when the plan wrote nothing", because the wrong row is no longer permanent.

## Coverage

Sync commit: `55f096e80009b1a9ac6e1a333467ffd9baf991dd`

The model was confirmed against these functions at that commit. Product code was not changed. Paths are under `potpie/context-engine/src/potpie_context_engine/`.

| File | Functions |
| --- | --- |
| `core/mutation_execution_service.py` | `commit_mutation`, `_complete_execution`, `_fail_unsafe_recovery`, `commit_status`, `verify_commit` |
| `core/mutation_state.py` | `_apply_if_current`, `_lookup_mutation_execution`, `_commit_attempt_is_stale`, `_subgraph_versions`, `_version_conflict`, `_commit_state_changed_result`, `_execution_matches_record` |
| `core/workbench_service.py` | `GraphWorkbenchService.commit`, `commit_status`, `verify_commit` (they pass `recover_stale` and the plan id through) |
| `core/graph_plans.py` | `GraphMutationPlanStatus`, `TERMINAL_PLAN_STATUSES`, `GraphMutationPlanRecord` (its fields, `validate_prepared`, and `is_expired`) |
| `core/ports/graph/plan_store.py` | `GraphPlanStorePort.compare_and_set`, `get` |
| `core/mutation_plan_store.py` | `InMemoryGraphPlanStore.compare_and_set`, `get` |
| `adapters/outbound/graph/plan_stores/local_json.py` | `LocalJsonGraphPlanStore.compare_and_set`, `get` |
| `core/runtime.py` | `commit` and `commit_async`, which pass `recover_stale` through |
| `requests.py` | `CommitRequest.recover_stale` (default `True`) |

The model also relies on `compare_and_apply` and `lookup_execution` of the atomic backends. Their coverage record is in `.cursor/skills/verify-graph-write/SKILL.md`.

To see whether covered code changed since the sync commit:

```bash
git diff --stat 55f096e80009b1a9ac6e1a333467ffd9baf991dd -- \
  potpie/context-engine/src/potpie_context_engine/core/mutation_execution_service.py \
  potpie/context-engine/src/potpie_context_engine/core/mutation_state.py \
  potpie/context-engine/src/potpie_context_engine/core/workbench_service.py \
  potpie/context-engine/src/potpie_context_engine/core/graph_plans.py \
  potpie/context-engine/src/potpie_context_engine/core/ports/graph/plan_store.py \
  potpie/context-engine/src/potpie_context_engine/core/mutation_plan_store.py \
  potpie/context-engine/src/potpie_context_engine/adapters/outbound/graph/plan_stores/local_json.py \
  potpie/context-engine/src/potpie_context_engine/core/runtime.py \
  potpie/context-engine/src/potpie_context_engine/requests.py
```
