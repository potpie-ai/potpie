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
//!
//! # Record a note and check who can read it
//!
//! Share one [`Engine`] across callers. Create a new [`ScopedPot`] for each
//! authorized request. The host chooses the actor and the allowed source IDs.
//! This example uses a temporary pot without starting a daemon or loading a model.
//!
//! ```
//! use std::sync::Arc;
//! use potpie_core::protocol::requests::RecordRequest;
//! use potpie_core::visibility::{Allowed, Origin};
//! use potpie_engine::{Actor, Engine, Stores};
//! use potpie_store::PotId;
//! use potpie_store_local::{LmdbStore, SqliteResourceStore};
//!
//! #[tokio::main]
//! async fn main() -> Result<(), Box<dyn std::error::Error>> {
//!     let root = tempfile::tempdir()?;
//!     let db = Arc::new(LmdbStore::open(root.path(), Default::default())?);
//!     let docs = SqliteResourceStore::open(root.path(), Default::default())?;
//!     let engine = Engine::new(Stores {
//!         graph: db.clone(),
//!         plans: db.clone(),
//!         inbox: Some(db),
//!         resources: Some(Arc::new(docs)),
//!         embedder: None,
//!         profile: "local",
//!     });
//!     let id = PotId("demo".into());
//!     let actor = Actor {
//!         id: "importer".into(),
//!         origin: Some(Origin::new(Some(7), None)?),
//!     };
//!     let writer = engine.pot(id.clone(), actor).only(Allowed::only(vec![7], &[])?);
//!     let note = RecordRequest {
//!         record_type: "service_note".into(),
//!         summary: "The queue retries failed webhooks twice".into(),
//!         idempotency_key: Some("webhook-retries-v1".into()),
//!         ..Default::default()
//!     };
//!     let first = writer.record(note.clone()).await.map_err(|err| err.message)?;
//!     assert_eq!(first.status, "recorded");
//!     let retry = writer.record(note).await.map_err(|err| err.message)?;
//!     assert_eq!(retry.status, "duplicate");
//!     assert_eq!(retry.mutations_applied, 0);
//!
//!     let reader = engine.pot(id, "reader").only(Allowed::only(vec![8], &[])?);
//!     assert!(writer.counts().await.map_err(|err| err.message)?.active_claim_count > 0);
//!     assert_eq!(reader.counts().await.map_err(|err| err.message)?.active_claim_count, 0);
//!     println!("{} then {}", first.status, retry.status);
//!     Ok(())
//! }
//! ```
//!
//! [`Engine::pot`] alone grants a view of the whole pot. [`ScopedPot::only`]
//! limits source visibility. Use [`ScopedPot::admitted_by`] to check the
//! operation itself after it acquires its locks. Prefer [`ScopedPot::call`]
//! over [`ScopedPot::execute`], which skips scheduling and the admission callback.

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
