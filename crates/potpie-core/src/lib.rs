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
//!
//! # Check the source of a proposed write
//!
//! An origin can name both a numeric source and a repository. The caller must
//! have access to both. Check the stored row with [`visibility::Allowed::shows`]
//! when reading it because earlier writes can have other sources.
//!
//! ```
//! use potpie_core::visibility::{Allowed, Origin};
//!
//! let repos = ["github.com/acme/api".to_string()];
//! let allowed = Allowed::only(vec![7], &repos)?;
//! let origin = Origin::new(Some(7), Some(&repos[0]))?;
//! assert!(allowed.shows_origin(&origin));
//! assert!(!allowed.shows_origin(&Origin::new(Some(8), Some(&repos[0]))?));
//! # Ok::<(), potpie_core::visibility::VisibilityError>(())
//! ```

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
