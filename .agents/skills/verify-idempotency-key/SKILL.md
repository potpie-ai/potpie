---
name: verify-idempotency-key
description: "Checks graph write idempotency keys with TLC after a change to propose_mutation, _plan_for_idempotency_key, reserve_idempotency or get_reservation on a plan store, reserves_idempotency, request_fingerprint, record_once, or mutate_prepared. Use when those change, when a retried `potpie record`, `graph propose`, or resource import could be applied twice or get another request's plan, when an IdempotencyKey counterexample needs reading, or when the model may no longer match the code."
---

# Verify graph write idempotency keys

`spec/graph-write/IdempotencyKey.tla` models one idempotency key in one pot, used by three callers at once. Two callers send the same request, and one sends different content under the same key. The model checks that whatever is retried under the key, at most one batch is written to the graph, once, and that nobody gets a plan with content they did not send. A passing run covers every interleaving inside the bounds in `spec/graph-write/README.md`, section "Idempotency key model". It does not cover the rest of the workbench.

Read that README section before you edit the model. It maps each action to code and lists what the model leaves out.

Two models sit below this one, and this model treats what they check as given:

- `spec/graph-write/PlanCommit.tla` models the steps inside `GraphWorkbenchService.commit` for one plan. Its skill is `.agents/skills/verify-plan-commit/SKILL.md`.
- `spec/graph-write/GraphWrite.tla` models the backend door (`compare_and_apply`). Its skill is `.agents/skills/verify-graph-write/SKILL.md`.

A change to `commit_mutation` or to the door goes to those skills first. Come back here when the change alters what `commit` does for a row as a whole: which statuses it refuses, when it stores `conflict` or `expired`, or whether a receipt answers first.

If covered code changed in commits that nobody checked with this skill, use `/maintain-formal-verification-skill` first.

## When a change touches this model

A change touches the model when it edits a function in the coverage record below, or when it does one of these:

- It adds a way to store a plan row that has an `idempotency_key` in `original_payload`. Today the only two are `plan_store.reserve_idempotency` and the `plan_store.save` of the refused `idempotency_key_reused` plan.
- It changes `reserves_idempotency`, or lets a row's `original_payload` change after it is stored.
- It deletes plan rows, or lets a key move from one plan to another.
- It adds a caller that proposes with a key and then commits.
- It changes what goes into `request_fingerprint`.

A change to result text, the diff, approval, or `verify` does not touch the model, unless it moves a plan-store call.

Ask of every such change:

- Is the look for the key's owner still in the same lock or transaction as the insert of a new owner, in every plan store?
- Does an owner with different content still stop the caller before anything that reserves the key is stored?
- Can a caller still reach `commit` only with the plan that reserves its key?

## Run

From the repo root:

```bash
make check-graph-write
```

The command needs Java and takes about 45 seconds. The script finds Homebrew's `openjdk` on macOS. Set `JAVA=/path/to/java` to use another runtime. The script downloads the pinned `tla2tools.jar` on first run.

The command runs all three models. For this model it runs three checks:

| Check | Must | Meaning of the other result |
| --- | --- | --- |
| `idempotency key contract` | pass | A failure is a bug until you have replayed the trace and found a step that the code cannot take. |
| `idempotency key finding: a failed request stays failed` | fail on `FailedRequestCanBeRetried` | A pass means that the code or the model changed. See "Open findings". |
| `idempotency key finding: one write reported twice` | fail on `RecordedOnce` | The same. |

The script exits 0 when all three behave as the table says, and prints `contracts passed. 2 open findings are unchanged.`

Read every TLC result with the `/statechart` skill. It tells each violation as its shortest path in plain words, and draws the state chart when a check passes.

## Properties

`IdempotencyKey.cfg` checks seven properties. The code keeps them.

- `OneOwnerPerKey`. At most one stored plan reserves the key.
- `OwnerIsPermanent`. The owner's row is never deleted, never stops reserving, and never changes its content.
- `KeyAppliedAtMostOnce`. Whatever is retried under the key, at most one batch is written to the graph, and it is written once.
- `OnlyOwnerLands`. A plan that does not reserve the key writes nothing.
- `ReplayGetsOwner`. A caller that goes on to commit holds the plan that reserves the key, and that plan has the caller's own content.
- `AcceptedMeansLanded`. A caller that is told `recorded` or `duplicate` sent the content that is in the graph under the key.
- `FailedKeyStaysFailed`. Once the owner is `conflict`, `expired`, or `invalid` without a write, it stays that way and nothing is written under the key afterwards.

## Open findings

The code breaks two more properties. The README section "Open findings" tells each as steps and names the callers it harms. In short:

- `FailedRequestCanBeRetried`. A keyed request whose plan ends as `conflict` or `expired` gets that plan back on every identical retry, and `commit` refuses it. The property is checked on the step where `propose` answers the retry, not when the first plan fails. That is the documented contract for a caller that picks its own key. It harms callers that derive the key from the content: `potpie record` without a key, a resource import, and the reconciliation agent.
- `RecordedOnce`. Two overlapping calls of one keyed record are both told `recorded`. The write is in the graph once.

Do not change product code for a finding unless the user asks. When a product change fixes one:

1. Change the model to describe the new code, and run the finding's config. It now passes, so `make check-graph-write` exits non-zero and names the config.
2. Move the property from its own config into `IdempotencyKey.cfg`, delete the config, and delete its `expect_finding` line in `scripts/check-graph-write.sh`.
3. A fix for `FailedRequestCanBeRetried` changes a promise on purpose. `FailedKeyStaysFailed` and `OwnerIsPermanent` must change with it. Write down the old wording, the new wording, and the test or doc that says the change is intended. `RetiresFailedOwner = TRUE` shows one such change and which properties it keeps. With that constant `TRUE` in `IdempotencyKeyRetry.cfg` the finding's config passes, which is how you know that the check reacts to a fix.
4. Update the README sections "Open findings" and "How to run the checks", and this skill.

## Tell a bug from a modeling error

Replay the printed states in order against the functions in the coverage record.

- If the code cannot take one of the steps, the model is wrong. Fix the action. Keep one plan-store call or one backend call per action, and keep `reserve_idempotency` one action while every store does it in one lock or one transaction.
- If the code can take every step, the code breaks the property. Report the trace in the code's words. Do not change product code unless the user asks. Do not delete the property, and do not add a guard to an action so that the trace disappears.

To confirm a trace on the real code, no threads are needed. Build a `GraphWorkbenchService` with `InMemoryGraphPlanStore` and the in-memory backend, or a runtime with `build_test_graph_runtime` (both from `potpie_context_engine.testing`). Wrap the function at the step where the trace switches callers, and run the other caller to the end from inside the wrapper:

- Between `LookupKey` and `Reserve`: wrap `_plan_for_idempotency_key` as `mutation_preparation` imports it (`potpie_context_engine.core.mutation_preparation._plan_for_idempotency_key`).
- Between `CommitStatus` and `Commit`: wrap `GraphWorkbenchService.commit_status`.
- Between `propose` and `commit`: wrap `GraphWorkbenchService.commit`.

The nearest existing tests are `test_idempotency_key_*` and `test_conflicted_idempotent_request_requires_new_identity_after_restart` in `potpie/context-engine/tests/unit/mutations/test_graph_workbench_plans.py`, `potpie/context-engine/tests/unit/durability/test_record_retry_capture.py`, and `test_terminal_preparation_conflict_never_rebases_on_an_identical_retry` in `potpie/context-engine/tests/unit/resources/test_resource_mutation_recovery.py`, which wraps `commit` this way.

## Update the model when the code change is intended

1. Read the diff of every covered function. Map each changed call to an action in `IdempotencyKey.tla`.
2. Change the action to match the new code. If one store call became two, split the action. If a new caller commits without `commit_status`, check that `OperatorCommit` describes it.
3. Change a property only when the promise changed on purpose. Cite the docstring, test, or commit message that says so, and write down the old wording and the new wording.
4. Run `make check-graph-write`.
5. Show that each property can still fail. Change one constant in `IdempotencyKey.cfg` at a time, run the check, and confirm that `idempotency key contract` stops at the property named here:

   | Constant | TLC stops at |
   | --- | --- |
   | `AtomicReserve = FALSE` | `OneOwnerPerKey` |
   | `RefusedPlanReserves = TRUE` | `OneOwnerPerKey` |
   | `ChecksContent = FALSE` | `ReplayGetsOwner` |
   | `StoreKeepsPlans = FALSE` | `OnlyOwnerLands` |
   | `RetiresFailedOwner = TRUE` | `ReplayGetsOwner` |

   TLC stops at the first violation. The README section "How to show that a property can fail" says which other properties each constant breaks when a config lists one of them alone, and covers `KeyAppliedAtMostOnce`, `OwnerIsPermanent`, `AcceptedMeansLanded`, and `FailedKeyStaysFailed`. `KeyAppliedAtMostOnce` also fails with `AtomicReserve = FALSE` and `DoorChecksRevision = FALSE` together. Put every constant back and run the command again.
6. Move the sync commit below to the commit you checked. Move it only after step 4 ran on that commit.

The last scratch changes to the real code that were checked and reverted, at commit `155cb375`:

- `GraphMutationPlanRecord.reserves_idempotency` returned `True` always. `test_idempotency_key_binding_survives_plan_store_restart` failed on the SQLite unique index. `RefusedPlanReserves = TRUE` mirrors that change, and TLC violated `OneOwnerPerKey`.
- `propose_mutation` skipped the `request_fingerprint` comparison. `test_idempotency_key_replay_reuses_plan_and_changed_body_is_rejected` failed. `ChecksContent = FALSE` mirrors that change, and TLC violated `ReplayGetsOwner`.
- `InMemoryGraphPlanStore.reserve_idempotency` inserted without looking for an owner. No test in `test_graph_workbench_plans.py` or `test_record_retry_capture.py` failed. A replay with `_plan_for_idempotency_key` wrapped stored two owners for one request. One committed and the other ended as `conflict`. `AtomicReserve = FALSE` mirrors that change, and TLC violated `OneOwnerPerKey`. The tests do not guard this break for the in-memory store. The model does.

## Coverage

Sync commit: `155cb375af004944efd5f117b9e278c4bc335aa6`

The model was confirmed against these functions at that commit. Paths are under `potpie/context-engine/src/potpie_context_engine/`.

| File | Functions |
| --- | --- |
| `core/mutation_preparation.py` | `propose_mutation`, `_persist_preparation` |
| `core/mutation_state.py` | `_plan_for_idempotency_key`, `_proposal_from_record`, `_subgraph_versions`, `_version_conflict`, `_expected_versions` |
| `core/mutation_execution.py` | `request_fingerprint` |
| `core/graph_plans.py` | `GraphMutationPlanRecord.reserves_idempotency`, `original_payload`, `is_expired`, `TERMINAL_PLAN_STATUSES` |
| `core/ports/graph/plan_store.py` | `GraphPlanStorePort.reserve_idempotency`, `save` |
| `core/mutation_plan_store.py` | `InMemoryGraphPlanStore.reserve_idempotency`, `save` |
| `adapters/outbound/graph/plan_stores/local_sqlite.py` | `LocalSqliteGraphPlanStore.reserve_idempotency`, `get_reservation`, `save`, `_reservation`, `_upsert`, the `plans_reservation` index, `_open` |
| `core/runtime.py` | `_PlanStoreBridge.reserve_idempotency`, `__getattr__` (which forwards `get_reservation`), `_require_reservation` |
| `application/services/record_capture.py` | `record_once` |
| `application/services/semantic_execution.py` | `mutate_prepared` |
| `application/services/graph_service.py` | `DefaultGraphService.record` and `mutate` (which pick the workbench that holds the shared plan store) |
| `core/mutation_execution_service.py` | `commit_mutation` and `commit_status`, as one step each |

Three callers derive the key from the content. They are not modeled as code, and the first finding is about them: `build_context_record_source_id` in `core/agent_context_port.py` with `record_to_semantic_request` in `core/record_to_semantic.py`, `resource_import_to_semantic_request` and `resource_delete_to_semantic_request` in `core/resource_to_semantic.py`, and the key built in `adapters/outbound/reconciliation/pydantic_deep_agent.py`.

`origin/main` at `3bab146e` is three commits past the sync commit. #1126 changed `propose_mutation` and `_persist_preparation` there: both now run under `writing()`, plans carry `source_repository` and `source_id`, and the refused plan is stored through `_persist_preparation(self, record, "")`, which still calls `plan_store.save`. No action in the model changes. Both findings were replayed on that commit. Confirm this again after the branch is merged with `main`, then move the sync commit.

To see whether covered code changed since the sync commit:

```bash
git diff --stat 155cb375af004944efd5f117b9e278c4bc335aa6 -- \
  potpie/context-engine/src/potpie_context_engine/core/mutation_preparation.py \
  potpie/context-engine/src/potpie_context_engine/core/mutation_state.py \
  potpie/context-engine/src/potpie_context_engine/core/mutation_execution.py \
  potpie/context-engine/src/potpie_context_engine/core/graph_plans.py \
  potpie/context-engine/src/potpie_context_engine/core/ports/graph/plan_store.py \
  potpie/context-engine/src/potpie_context_engine/core/mutation_plan_store.py \
  potpie/context-engine/src/potpie_context_engine/adapters/outbound/graph/plan_stores/local_sqlite.py \
  potpie/context-engine/src/potpie_context_engine/core/runtime.py \
  potpie/context-engine/src/potpie_context_engine/application/services/record_capture.py \
  potpie/context-engine/src/potpie_context_engine/application/services/semantic_execution.py \
  potpie/context-engine/src/potpie_context_engine/application/services/graph_service.py \
  potpie/context-engine/src/potpie_context_engine/core/mutation_execution_service.py
```
