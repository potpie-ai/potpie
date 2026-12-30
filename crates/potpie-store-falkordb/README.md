# Hosted FalkorDB storage

`potpie-store-falkordb` exports no graph driver yet. Its planned responsibilities include traversal, the applied revision, receipts, journal entries, and claim vectors. The [Postgres crate](../potpie-store-postgres/README.md) covers write ordering and replay.

For a working graph backend, use [potpie-store-local](../potpie-store-local/README.md). For backend requirements, see [the storage contracts](../potpie-store/README.md).
