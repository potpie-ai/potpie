# Potpie Rust workspace

To run Potpie, follow the [installation guide](../docs/installation.md). To call it from Rust, choose a crate by the work your application needs to do. The libraries in this checkout use local Cargo paths.

| Task | Package | Rust import |
| --- | --- | --- |
| Start a daemon or read a local home | [potpie-cli](potpie-cli/README.md) | `potpie_cli` |
| Run graph operations inside your process | [potpie-engine](potpie-engine/README.md) | `potpie_engine` |
| Validate claims, check visibility, or encode protocol messages | [potpie-core](potpie-core/README.md) | `potpie_core` |
| Extract symbols, search files, or parse documents | [potpie-parsing](potpie-parsing/README.md) | `parsing_rs` |
| Implement a backend or use a test store | [potpie-store](potpie-store/README.md) | `potpie_store` |
| Persist a local graph and its documents | [potpie-store-local](potpie-store-local/README.md) | `potpie_store_local` |

Three members reserve names and responsibilities. They export no connectors or databases: [potpie-integrations](potpie-integrations/README.md), [potpie-store-postgres](potpie-store-postgres/README.md), and [potpie-store-falkordb](potpie-store-falkordb/README.md).

## How a request reaches a pot

The CLI resolves the home and host. For a local operation, it discovers the daemon and checks compatibility. The daemon decodes a `potpie_core::protocol::Request`, resolves the pot, and handles host operations such as pot selection itself.

For a graph request, the host authorizes the caller and creates a `ScopedPot`. The engine schedules the operation and calls the store traits. The local implementation keeps graph records and mutation receipts together in LMDB. SQLite holds documents. Parsing a file alone writes nothing to a pot.

An embedded application takes the host's place. It must authorize the caller before opening the pot. Start with the [embedded engine example](potpie-engine/src/lib.rs).

## Build the API reference

Run these commands at the repository root with stable Rust and a C/C++ toolchain. The workspace declares Rust 1.89 as its minimum.

```sh
cargo doc --workspace --no-deps --locked
cargo test --workspace --doc --locked
```

Open `target/doc/potpie_engine/index.html` and use the crate list to switch libraries. The examples use temporary stores or in-memory data. They need no running daemon.

To include the Python bindings, ONNX loader, and store test helpers, install Python development headers and build the full reference:

```sh
RUSTDOCFLAGS='-D missing-docs -D rustdoc::broken_intra_doc_links' cargo doc --workspace --no-deps --all-features --locked
```

Use the default features for Rust tests. The parser's `extension-module` feature targets a Python interpreter that loads the library.
