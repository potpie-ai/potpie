//! Pure, zero-I/O canonical domain core for Potpie.
//!
//! Enforces `#![forbid(unsafe_code)]` and implements the formal invariants
//! specified in `spec/rust-port/core-invariants.md`, verified with Kani
//! harnesses (`cargo kani`) and `proptest`.

#![forbid(unsafe_code)]

pub mod checks;
pub mod claims;
pub mod document;
pub mod fts;
pub mod identity;
pub mod inbox;
pub mod include;
pub mod inspection;
pub mod journal;
pub mod mutations;
pub mod nudge;
pub mod ontology;
pub mod quality;
pub mod ranking;
pub mod record;
pub mod redaction;
pub mod repository;
pub mod scope;
pub mod search;
pub mod settle;
pub mod snapshot;
pub mod visibility;
pub mod workbench;
