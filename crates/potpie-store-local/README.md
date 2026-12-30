# Local storage

Use `potpie_store_local::LmdbStore` for the graph, plans, inbox, receipts, and journal. Use `SqliteResourceStore` for document revisions and passage retrieval. Both take a store root and `potpie_store::LocalStoreOptions`.

## Open a pot

Pass the same store root to both constructors. Each backend resolves its own per-pot path from the stable `PotId`. Do not append the display name to the root. Share the LMDB handle across the engine's graph, plan, and inbox fields as in the [engine example](https://github.com/potpie-ai/potpie/blob/main/crates/potpie-engine/src/lib.rs).

The [temporary store example](https://github.com/potpie-ai/potpie/blob/main/crates/potpie-store-local/src/lib.rs) reads a revision and lists documents. Import the corresponding traits from `potpie_store` to call their methods. A store does not authenticate readers. Use the engine to enforce permissions for application requests.

## Durability and limits

`DurabilityMode::Strict` is the default. After a `Bulk` graph import, call `LmdbStore::sync_pot` for each affected pot. It flushes vector files and then LMDB. It does not flush SQLite.

Keep `SqliteResourceStore` in `Strict` mode if document writes must survive a power failure. In `Bulk` mode, SQLite uses `synchronous=NORMAL` and can lose recent commits after a power failure.

`max_open_pots` is a target for each handle cache. Both stores evict idle handles first. When all handles are busy, the cache can exceed the target. Do not use it as a file descriptor limit.

`initial_map_bytes` sets the starting LMDB map size. The store retries map growth within a limit. A vector scan budget controls scan memory separately. It does not set a disk quota.

The `adopt` module transfers existing identities, revisions, and receipts during migration. For a Python home, use the [upgrade procedure](https://github.com/potpie-ai/potpie/blob/main/docs/installation.md#move-from-a-python-release) rather than copying database files.
