//! What a local Potpie process adds to the engine (`potpie-runtime`).
//!
//! - `config`: the files of the Potpie home, written atomically and read
//!   strictly.
//! - `local`: the stores of a home.
//! - `directory`: the pots, sources and repository defaults of a home, behind
//!   the `host.*` operations.
//! - `endpoint`: `POST /v1/operations` without a transport. It authenticates,
//!   decodes, selects the pot and calls `potpie-engine`.
//! - `upgrade`: a home of a Python release, made into a native one.
//! - `ledger`: the follower that records the merges of a ledger stream.

#![cfg_attr(not(windows), forbid(unsafe_code))]
#![cfg_attr(windows, deny(unsafe_code))]

pub mod config;
pub mod directory;
pub mod endpoint;
pub mod ledger;
pub mod local;
mod selection;
pub mod upgrade;
