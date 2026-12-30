# Potpie programs and local runtime

The `potpie` package builds two programs, `potpie` and `potpie-daemon`. Install both with `cargo install potpie --locked`, which needs Rust 1.92 or newer and a C compiler. Keep `--locked`, so Cargo builds the dependency versions this release was tested with. Use [the command reference](https://github.com/potpie-ai/potpie/blob/main/docs/reference/cli.md) for flags and [the configuration reference](https://github.com/potpie-ai/potpie/blob/main/docs/reference/configuration.md) for settings. A Cargo build does not include the graph explorer's web pages, so `potpie ui` shows a placeholder page. For the explorer, run `make programs` at the root of a checkout, then run `target/release/potpie daemon restart` and `target/release/potpie --host local ui`. The restart waits for any running daemon to exit and starts the `potpie-daemon` beside that `potpie`, which finds the `ui` folder there.

## Library entry points

`potpie_cli::runtime::config` holds the setting registry, the pot catalog, and daemon discovery. The [crate example](https://github.com/potpie-ai/potpie/blob/main/crates/potpie-cli/src/lib.rs) inspects the defaults without opening a socket. Set a separate home for tests so they cannot replace an active daemon's records.

`daemon::DaemonConfig::for_home` selects strict durability and a loopback explorer port. Set `ui_dist_dir` to the built web assets to serve the explorer. `RunningDaemon::start` opens the stores and publishes connection records. Keep the bearer credential private. A compatibility ticket does not replace authentication.

Await `wait_and_shutdown` to wait for a stop request, or `shutdown` to initiate the drain yourself. The daemon removes the discovery records it owns. If your application already owns authorization and needs no listener, use [potpie-engine](https://github.com/potpie-ai/potpie/blob/main/crates/potpie-engine/README.md) directly.

The default `onnx-runtime` feature forwards to the engine. It loads ONNX Runtime when it runs, and `potpie setup` downloads the library and the model. Build with `--no-default-features` to leave it out.
