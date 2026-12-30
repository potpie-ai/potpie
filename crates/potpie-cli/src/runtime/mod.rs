//! What a local Potpie process adds to the engine.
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
//! - `telemetry`: the anonymous crash reports, metrics and usage events of
//!   both programs.

pub mod config;
pub mod directory;
pub mod endpoint;
pub mod ledger;
pub mod local;
mod selection;
pub mod telemetry;
pub mod upgrade;
