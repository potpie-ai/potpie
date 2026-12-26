//! The FalkorDB graph store for a hosted Potpie server.
//!
//! **Owns:** graph traversal, the applied revision, the journal, receipts,
//! pending marks and claim vectors.
//!
//! **May depend on:** `potpie-core` and `potpie-store`.
//!
//! **Must never touch:** Postgres, copies of resource bodies, authentication or
//! model inference. It applies a change only at the revision that Postgres
//! ordered, and must pass the conformance suite in `potpie-store` together with
//! `potpie-store-postgres`.
//!
//! Nothing is implemented yet.

#![forbid(unsafe_code)]
