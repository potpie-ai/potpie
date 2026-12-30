# Embed the Potpie engine

The engine runs operations without a daemon. Your application supplies the stores, authorizes callers, and runs a Tokio runtime.

## Write a note and retry it

1. Create a binary project beside the `potpie` checkout with `cargo new reader`.
2. Add these entries under `[dependencies]` in `reader/Cargo.toml`:

   ```toml
   potpie-core = { path = "../potpie/crates/potpie-core" }
   potpie-engine = { path = "../potpie/crates/potpie-engine" }
   potpie-store = { path = "../potpie/crates/potpie-store" }
   potpie-store-local = { path = "../potpie/crates/potpie-store-local" }
   tempfile = "3"
   tokio = { version = "1", features = ["full"] }
   ```

3. Copy the example from the [crate documentation](https://github.com/potpie-ai/potpie/blob/main/crates/potpie-engine/src/lib.rs) into `reader/src/main.rs`. Omit the leading `//!` on each line.
4. Run `cargo run --manifest-path reader/Cargo.toml`. Expect `recorded then duplicate`. The assertions check that the retry applies no changes and that a reader limited to source 8 cannot see source 7's claim.

## Use the engine in a host

Share one `Engine` per set of stores. If startup requires recovery, use `Engine::starting` and call `coordinator().set_ready()` when the stores can accept work. On shutdown, await `coordinator().drain_and_stop()` before dropping the stores.

`Engine::pot` assumes the actor can access the whole pot. Use `only` for source restrictions and `admitted_by` to recheck permissions after waiting for locks. A restricted caller cannot export a whole snapshot or apply a restore. Use `Actor::origin` to attribute writes to a source.

Call `search`, `resolve`, or `record` for common operations. For another engine operation, pass its [typed payload](https://github.com/potpie-ai/potpie/blob/main/crates/potpie-core/src/protocol/catalog.rs) to `call`. A successful call can still return a rejected proposal. Check the receipt before reporting success.

If you cancel a wait, an operation that started can still commit. On a `BoundaryError`, check `retry_posture`. If the outcome is unknown, inspect the original write before submitting another. Keep the same idempotency key and request for a retry.

## Choose an embedder

With `Stores::embedder` set to `None`, queries use words. `potpie_store::HashEmbedder` needs no model files. For model inference, enable `onnx-runtime` and supply a compatible runtime library, `model.onnx`, and `tokenizer.json`. The loader reads local files. Check the indexed model identity before switching models.
