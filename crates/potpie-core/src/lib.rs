//! Pure, zero-I/O canonical domain core for Potpie.
//!
//! **Owns:** graph rules, grants, the v3 wire contract and operation catalog
//! (`protocol`), and provider-neutral values. It implements the formal
//! invariants in `spec/rust-port/core-invariants.md`, verified with Kani
//! harnesses (`cargo kani -p potpie-core`) and `proptest`.
//!
//! **May depend on:** no other Potpie crate.
//!
//! **Must never touch:** files, clocks, the network, an async runtime or
//! storage.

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
pub mod protocol;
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
