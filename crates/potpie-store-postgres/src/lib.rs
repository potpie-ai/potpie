//! The Postgres store for a hosted Potpie server.
//!
//! **Owns:** write order, replay, plans, idempotency keys, the inbox and the
//! persistence of hosted resources.
//!
//! **May depend on:** `potpie-core` and `potpie-store`.
//!
//! **Must never touch:** FalkorDB, graph traversal, authentication or model
//! inference. It must pass the conformance suite in `potpie-store` together
//! with `potpie-store-falkordb`.
//!
//! Nothing is implemented yet.

#![forbid(unsafe_code)]
