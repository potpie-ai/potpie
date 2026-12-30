# Potpie programs and local runtime

`potpie-cli` builds `potpie` and `potpie-daemon`. Use [the command reference](../../docs/reference/cli.md) for flags and [the configuration reference](../../docs/reference/configuration.md) for settings. Run `make programs` at the repository root to include the explorer. A Cargo build alone does not build the web assets.

## Library entry points

`potpie_cli::runtime::config` holds the setting registry, the pot catalog, and daemon discovery. The [crate example](src/lib.rs) inspects the defaults without opening a socket. Set a separate home for tests so they cannot replace an active daemon's records.

`daemon::DaemonConfig::for_home` selects strict durability and a loopback explorer port. Set `ui_dist_dir` to the built web assets to serve the explorer. `RunningDaemon::start` opens the stores and publishes connection records. Keep the bearer credential private. A compatibility ticket does not replace authentication.

Await `wait_and_shutdown` to wait for a stop request, or `shutdown` to initiate the drain yourself. The daemon removes the discovery records it owns. If your application already owns authorization and needs no listener, use [potpie-engine](../potpie-engine/README.md) directly.

The optional `onnx-runtime` feature forwards to the engine. It does not install the inference library or download a model.
