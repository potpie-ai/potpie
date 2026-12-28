# Local storage

Use `potpie_store_local::LmdbStore` for the graph, plans, inbox, receipts, and journal. Use `SqliteResourceStore` for document revisions and passage retrieval. Both take a store root and `potpie_store::LocalStoreOptions`.

## Open a pot

Pass the same store root to both constructors. Each backend resolves its own per-pot path from the stable `PotId`. Do not append the display name to the root. Share the LMDB handle across the engine's graph, plan, and inbox fields as in the [engine example](../potpie-engine/src/lib.rs).

The [temporary store example](src/lib.rs) reads a revision and lists documents. Import the corresponding traits from `potpie_store` to call their methods. A store does not authenticate readers. Use the engine to enforce permissions for application requests.

## Durability and limits

`DurabilityMode::Strict` is the default. `Bulk` defers synchronization for imports. Call `LmdbStore::sync_pot` for each affected pot before reporting a durable bulk write. It flushes vector files before LMDB.

`max_open_pots` bounds the handle cache. `initial_map_bytes` sets the starting LMDB map size. The store retries map growth within a limit. A vector scan budget controls scan memory separately. It does not set a disk quota.

The `adopt` module transfers existing identities, revisions, and receipts during migration. For a Python home, use the [upgrade procedure](../../docs/installation.md#move-from-a-python-release) rather than copying database files.
