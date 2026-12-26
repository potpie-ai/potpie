//! The Potpie engine: which evidence a caller can read, and which changes can
//! commit.
//!
//! [`Engine`] owns the stores and is shared by a process. [`ScopedPot`] is one
//! caller's view of one pot, and every operation runs on it. A Rust agent calls
//! it directly. The daemon calls it for each request that it decodes.
//!
//! The rules are pure and live in `potpie-core`. The stores implement
//! `potpie-store-api`. This crate knows no transport, no files and no
//! configuration.

#![forbid(unsafe_code)]

pub mod coordinator;
mod documents;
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
