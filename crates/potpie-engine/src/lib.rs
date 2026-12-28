//! The Potpie engine: which evidence a caller can read, and which changes can
//! commit.
//!
//! [`Engine`] owns the stores and is shared by a process. [`ScopedPot`] is one
//! caller's view of one pot, and every operation runs on it. A Rust agent calls
//! it directly. The daemon calls it for each request that it decodes.
//!
//! **Owns:** pot permissions, graph operations, authorized imports, resource
//! indexing, embedding (`embed`), retrieval, ranking and recovery.
//!
//! **May depend on:** `potpie-core` and `potpie-store`. Its tests may also use
//! `potpie-store-local` and the `test-support` feature of `potpie-store`.
//!
//! **Must never touch:** checkout traversal, provider APIs, credentials, a
//! concrete store, SQL or Cypher. It knows no transport and no files of a home.

#![forbid(unsafe_code)]

pub mod coordinator;
mod documents;
pub mod embed;
pub mod engine;
mod entities;
mod graph;
mod history;
mod inbox;
mod inspection;
mod journal;
mod nudge;
mod plans;
mod quality;
mod read;
mod record;
mod repair;
mod snapshots;
mod verify;
pub mod view;
pub mod workbench;

pub use engine::{Actor, Admission, Engine, ScopedPot, Stores};
pub use plans::stored_request_fingerprint;
