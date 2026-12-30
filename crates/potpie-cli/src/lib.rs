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
//!
//! # Inspect local settings without starting the daemon
//!
//! ```
//! use potpie_cli::daemon::DaemonConfig;
//! use potpie_cli::runtime::config::{find_setting, ConfigStore};
//!
//! let config = DaemonConfig::for_home("example-home");
//! let settings = ConfigStore::new(&config.home);
//! assert_eq!(settings.path(), config.home.join("config.json"));
//! assert!(find_setting("embedder").is_some());
//! assert!(config.ui_addr.ip().is_loopback());
//! ```
//!
//! To serve requests, pass the configuration to [`daemon::RunningDaemon::start`].
//! Call [`daemon::RunningDaemon::shutdown`] before removing the home.

// Windows needs one call that is not in the standard library.
#![cfg_attr(not(windows), forbid(unsafe_code))]
#![cfg_attr(windows, deny(unsafe_code))]

pub mod daemon;
pub mod runtime;

// Both programs run on a threaded runtime, where the system allocator of glibc
// takes a lock for every call. Reads that build many rows spend most of their
// time there, so the programs link an allocator that keeps a heap per thread.
#[global_allocator]
static ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;
