//! What a local Potpie process adds to the engine (`potpie-runtime`).
//!
//! - `config`: the files of the Potpie home, written atomically and read
//!   strictly.
//! - `local`: the stores of a home.
//! - `endpoint`: `POST /v1/operations` without a transport. It authenticates,
//!   decodes, selects the pot and calls `potpie-engine`.
//! - `ledger`: the follower that records the merges of a ledger stream.

#![forbid(unsafe_code)]

pub mod config;
pub mod endpoint;
pub mod ledger;
pub mod local;
mod selection;
