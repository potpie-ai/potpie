# Hosted Postgres storage

`potpie-store-postgres` exports no backend yet. Its planned responsibilities include write ordering, replay, plan and retry key storage, the review queue, and document persistence. The [FalkorDB crate](../potpie-store-falkordb/README.md) covers the graph side of that design.

For a working store, use [potpie-store-local](../potpie-store-local/README.md). For backend requirements, see [the storage contracts](../potpie-store/README.md).
