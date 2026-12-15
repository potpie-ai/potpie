---
name: verify-graph-write
description: "Check the pot graph write door after a change to compare_and_apply, mutation.apply, reset_pot, prepared mutations, mutation receipts, or frozen correction closures. Covers FalkorDB, FalkorDB Lite, Neo4j, embedded JSON, Ladybug, and in-memory. Use when those files change, when a GraphWrite counterexample needs reading, or when the model may no longer match the code."
---

# Verify the pot graph write door

The model in `spec/graph-write/GraphWrite.tla` checks the atomic write shared by the FalkorDB, FalkorDB Lite, Neo4j, embedded JSON, Ladybug, and in-memory backends. A passing run means that every interleaving inside the stated bounds keeps the properties below. It does not mean that the rest of the engine is proved.

Read `spec/graph-write/README.md`, section "Graph write model", before you edit the model. It maps each action to code.

The plan bookkeeping above the door (`GraphWorkbenchService.commit`) has its own model, `spec/graph-write/PlanCommit.tla`, and its own skill, `.agents/skills/verify-plan-commit/SKILL.md`.

If covered code changed in commits that nobody checked with this skill, use `/maintain-formal-verification-skill` first.

## When a change touches this model

A change touches the model when it edits a function in the coverage record, or when it adds a writer of the pot revision, the mutation receipts, or claim closures. A comment, a log line, or a read path that does not change those steps does not.

Ask of every such change:

- Does a write still reach the graph only through `compare_and_apply` with a `PreparedMutation`, or through a reset? A new caller of `mutation.apply` with no prepared mutation is a new door.
- Are the receipt lookup, the revision comparison, the batch, the revision bump, and the receipt still inside one lock or one transaction?

## Run

From the repo root:

```bash
make check-graph-write
```

The command needs Java and takes about 45 seconds. The script finds Homebrew's `openjdk` on macOS. Set `JAVA=/path/to/java` to use another runtime. The script downloads the pinned `tla2tools.jar` (TLA+ release `v1.7.4`, sha256 `936a262061c914694dfd669a543be24573c45d5aa0ff20a8b96b23d01e050e88`) on first run. Do not pin the `v1.8.0` release: it is rebuilt from `master`, and its jar changes without notice.

The command runs all three models. For this model, `graph write contract` must pass. This model has no recorded finding. A failure of `graph write contract` is a bug until you have replayed the trace and found a step that the code cannot take.

Read every TLC result with the `/statechart` skill. It tells each violation as its shortest path in plain words, and draws the state chart when a check passes.

## Properties

All seven are in `GraphWrite.cfg`. The code keeps them.

- `StaleCompareRejected`. A prepared write whose receipt is absent commits only at the revision it was prepared on. This covers `commit`, `mutate`, `record`, and corrections.
- `FreshWriteLands`. A prepared write whose receipt is absent, at the revision it was prepared on, lands: it adds one to the revision and stores its receipt. A commit puts its body in the slot. A correction closes every claim that it froze.
- `ReplayIsStable`. The same mutation id and body returns the stored receipt and writes nothing. A reset that is sent again does not wipe the pot again.
- `DifferentBodyRejected`. The same mutation id and a different body is rejected and writes nothing.
- `ReceiptsStick`. A stored fingerprint is not replaced or deleted, not even by a reset.
- `ResetShape`. A reset whose receipt is absent lands: it adds one to the revision, clears live claims, and stores its own receipt and no other.
- `CorrectionPrecision`. A correction that lands closes only the claims that were frozen when it was prepared.

## Tell a bug from a modeling error

Replay the printed states in order against the functions in the coverage record.

- If the code cannot take one of the steps, the model is wrong. Fix the action so that one indivisible code section stays one action. A lock, a store lock, a FalkorDB `WATCH`/`EXEC` bracket, or a Neo4j transaction is one action. Do not split it.
- If the code can take every step, the code breaks the property. Report the trace in the code's words. Do not change product code unless the user asks. Do not delete the property, and do not constrain the action so that the trace disappears.

To confirm a trace on the real code, use `InMemoryGraphBackend`: prepare a plan with `GraphWorkbenchService.propose`, move the pot with `backend.mutation.reset_pot`, then call `backend.mutation.compare_and_apply` with the stored `lowered_batch` and `prepared`. The door must raise `GraphMutationVersionConflict`.

## Update the model when the code change is intended

1. Read the diff of every covered file. Map each changed branch to an action in `GraphWrite.tla`.
2. Change the action so that it matches the new code. Change a property only when the promise changed on purpose. Cite the doc comment, test, or commit message that says so, and write down the old wording and the new wording.
3. Run `make check-graph-write`.
4. Show that TLC can still fail. Set `SkipRevisionCheck = TRUE` in `GraphWrite.cfg` and confirm that TLC violates `StaleCompareRejected`. Set `SkipReceiptLookup = TRUE` and confirm that TLC violates `DifferentBodyRejected`. Set both back to `FALSE` and run the command again. `FreshWriteLands`, `ResetShape`, and `CorrectionPrecision` have no constant. The README section "How to show that a property can fail" lists the scratch edit for each.
5. Move the sync commit below to the commit you checked. Move it only after step 3 ran on that commit.

The last scratch changes that were checked and reverted:

- At commit `ee4a246f`, `_apply_watched` in `falkordb_atomic.py` read the revision without the receipt of its own mutation id. 28 FalkorDB Lite tests failed, among them `test_concurrent_identical_and_changed_batches_have_one_receipt` and `test_response_loss_recovers_committed_receipt`. `SkipReceiptLookup = TRUE` mirrors that change, and TLC violated `DifferentBodyRejected`.
- At commit `55f096e8`, the revision comparison was removed from `memory_transaction.apply_transaction` and from `complete_execution`. The real in-memory door then let a write that was prepared at revision 0 land after a reset had moved the pot to revision 1. `SkipRevisionCheck = TRUE` mirrors that change, and TLC violated `StaleCompareRejected`.

The last intended promise change: the model used to record a failing property, `MutateHonorsPlannedRevision`, because `GraphService.mutate` called `mutation.apply` with no planned revision. Commit `72fb6d11` (#1094, "unify supported graph write entry points") routes `mutate` and `record` through `propose` and `commit`. `StaleCompareRejected` now covers them, and the failing property and `GraphWritePromise.cfg` are gone.

## Coverage

Sync commit: `ee4a246fe89a05cf57cdaddf242670a6247f38b5`

The model was confirmed against these files at that commit. Product code was not changed. Paths are under `potpie/context-engine/src/potpie_context_engine/`.

| File | Functions |
| --- | --- |
| `adapters/outbound/graph/memory_transaction.py` | `apply_transaction` |
| `adapters/outbound/graph/memory_admin.py` | `apply_reset` |
| `adapters/outbound/graph/backends/in_memory_backend.py` | `_Mutation.compare_and_apply`, `_Mutation.apply`, `_Mutation.reset_pot`, `_Mutation.lookup_execution`, `_Mutation._apply_closures` |
| `adapters/outbound/graph/backends/embedded_backend.py` | `EmbeddedGraphBackend._apply_once`, `_persist`, `_EmbeddedMutation.compare_and_apply`, `_EmbeddedMutation.apply`, `_EmbeddedMutation.reset_pot` |
| `adapters/outbound/graph/backends/ladybug_backend.py` | `LadybugGraphBackend._locked_store`, `_write_state` |
| `adapters/outbound/graph/falkordb_atomic.py` | `apply_atomic`, `_apply_watched`, `reset_pot`, `lookup_execution` |
| `adapters/outbound/graph/falkordb_admin.py` | `compile_administration`, `_reset_effects` |
| `adapters/outbound/graph/falkordb_revision.py` | `NativeRevision.execution`, `read_revision` |
| `adapters/outbound/graph/backends/falkordb_backend.py` | `_compare_and_apply_sync`, `compare_and_apply`, `apply_async`, `reset_pot`. `FalkorDBLiteGraphBackend` uses this class |
| `adapters/outbound/graph/neo4j_atomic.py` | `apply_atomic`, `lookup_execution` |
| `adapters/outbound/graph/neo4j_execution_state.py` | `lock_execution_state`, `Neo4jExecutionState.completed` |
| `adapters/outbound/graph/neo4j_snapshot_write.py` | `reset_graph` |
| `adapters/outbound/graph/backends/neo4j_backend.py` | `compare_and_apply_async`, `apply_async`, `reset_pot_async` |
| `adapters/outbound/graph/_mutation_execution.py` | `validate_prepared_execution`, `complete_execution`, `validate_execution_replay`, `MutationExecutionRegistry.lookup` |
| `adapters/outbound/graph/cypher_claim_writes.py` | `close_claims` |
| `adapters/outbound/graph/falkordb_claim_candidates.py` | `prepare_native_claims` |
| `core/claim_corrections.py` | `prepare_claim_closures`, `apply_claim_closure` |
| `core/mutation_execution.py` | `PreparedMutation`, `batch_fingerprint` |
| `core/mutation_preparation.py` | `propose_mutation` (reads the revision, freezes the batch) |
| `core/mutation_state.py` | `_apply_if_current`, `_provenance_for_commit` |
| `application/services/semantic_execution.py` | `mutate_prepared` |
| `application/services/record_capture.py` | `record_once` |
| `application/services/graph_service.py` | `GraphService.mutate`, `GraphService.record` |
| `application/services/context_reset.py` | `reset_context` |

To see whether covered code changed since the sync commit:

```bash
git diff --stat ee4a246fe89a05cf57cdaddf242670a6247f38b5 -- \
  potpie/context-engine/src/potpie_context_engine/adapters/outbound/graph \
  potpie/context-engine/src/potpie_context_engine/core/claim_corrections.py \
  potpie/context-engine/src/potpie_context_engine/core/mutation_execution.py \
  potpie/context-engine/src/potpie_context_engine/core/mutation_preparation.py \
  potpie/context-engine/src/potpie_context_engine/core/mutation_state.py \
  potpie/context-engine/src/potpie_context_engine/application/services
```

## Bounds and what is out of the model

Revision `0` through `2`. Two writers, two mutation ids plus one generated id, two bodies plus the reset body, two claim keys. 72546 distinct states. One action is one lock or transaction, as named above.

Not covered, so a pass says nothing about them: an active graph journal and its restore path, `mutation.invalidate`, snapshot import and the repair paths, the contents of a batch, and writers without native atomic execution. Details are in `spec/graph-write/README.md`.
