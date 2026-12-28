//! The `potpie` and `potpie-daemon` programs and the local runtime they share.
//!
//! **Owns:** commands, accounts, the remote client, configuration, setup and
//! the migration of Python homes, the graph explorer server and the ledger
//! follower. The local runtime assembles the daemon, the parsing library,
//! connectors, the engine and the local store.
//!
//! **May depend on:** `potpie-parsing`, `potpie-integrations`, `potpie-core`,
//! `potpie-engine`, `potpie-store` and `potpie-store-local`.
//!
//! **Must never touch:** a database directly from a command, a hosted database
//! driver or Pie gateway secrets. Commands reach a pot through the daemon or a
//! managed host.
//!
//! The library holds what both programs and the tests link: `runtime` and
//! `daemon`. The commands live in the `potpie` program.

// Windows needs one call that is not in the standard library.
#![cfg_attr(not(windows), forbid(unsafe_code))]
#![cfg_attr(windows, deny(unsafe_code))]

pub mod daemon;
pub mod runtime;
