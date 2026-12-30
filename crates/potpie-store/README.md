# Storage contracts

`potpie_store` defines the interfaces that the engine consumes. For a disk-backed implementation, use [potpie-store-local](https://github.com/potpie-ai/potpie/blob/main/crates/potpie-store-local/README.md).

| Interface | Responsibility |
| --- | --- |
| `GraphMutationDoor` | Apply a prepared batch once and return the receipt on a retry. |
| `ClaimQuery`, `GraphInspection`, `GraphAnalytics` | Read visible claims, traverse a graph, and count or check stored records. |
| `GraphSnapshot`, `GraphJournal` | Transfer graph state, inspect changes, and preview or apply a restore. |
| `PlanStore`, `InboxStore` | Reserve retry keys, keep proposals, and manage review leases. |
| `ClaimIndex`, `Embedder` | Find candidates and compare vectors produced by the same model. |
| `ResourceStore`, `ResourceIndex` | Store document revisions and retrieve matching passages. |

## Retry a write

Use `PreparedMutation::from_batch` to bind the batch to its fingerprint. Keep the mutation ID and prepared batch across retries. `compare_and_apply` checks the receipt before the revision because a successful first attempt advances the revision.

| Result | Caller action |
| --- | --- |
| `WriteDisposition::Applied` or `Replayed` | Use the returned revision and counts. Do not write again. |
| `StoreError::MutationExecutionReuse` | Recover the original batch. The ID already identifies a different write. |
| `StoreError::VersionConflict` | Read current state and plan again. Do not replace only the expected revision. |
| Unknown outcome after a connection failure | Call `lookup_execution` with the same pot, mutation ID, and fingerprint. |

## Test a backend

Enable `test-support` on a development dependency to access `memory` and `conformance`. `MemoryGraphStore`, `MemoryPlanStore`, `MemoryInboxStore`, and `MemoryResourceStore` do not persist across runs. Run the [contract checks](https://github.com/potpie-ai/potpie/blob/main/crates/potpie-store/src/conformance.rs) against disposable stores. The checks issue writes and resets.
