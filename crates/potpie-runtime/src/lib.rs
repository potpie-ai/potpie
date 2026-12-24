//! Verified async runtime for Potpie (`potpie-runtime`).
//!
//! Enforces `#![forbid(unsafe_code)]` and implements:
//! - `config`: `$CONTEXT_ENGINE_HOME` (`config.json`, `pots.json`, `discovery.json`,
//!   `daemon.credential`, `daemon.pid`) with atomic `0600` writes and fail-closed JSON.
//! - `coordinator`: `OperationCoordinator` matching `OperationCoordinator.tla`
//!   (total `ConflictKey` ordering, FIFO-fair `tokio::sync::RwLock`, drain barrier).
//! - `protocol`: Typed `POST /v1/operations` wire protocol v3 with strict request
//!   field validation, compatibility tickets, and 64 MiB payload bounds.
//! - `service`: High-level `EngineRuntime` implementing agent-door and graph-workbench
//!   operations over `potpie-store-api` traits.
//! - `endpoint`: Transport-neutral `OperationEndpoint` serving both the local daemon
//!   and embedded/PyO3 callers.

#![forbid(unsafe_code)]

pub mod config;
pub mod coordinator;
mod documents;
pub mod endpoint;
mod entities;
mod history;
mod inbox;
mod inspection;
mod journal;
mod plans;
pub mod protocol;
mod quality;
mod read;
mod record;
mod selection;
pub mod service;
mod snapshots;
pub mod view;
mod workbench;
