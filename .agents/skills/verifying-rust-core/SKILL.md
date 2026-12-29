---
name: verifying-rust-core
description: "Checks Rust store and recovery invariants after changes to LMDB remapping, journal replay, upgrade, restore, plan commits, daemon shutdown or lock order. Use when a Rust Kani proof or TLC counterexample needs reading."
---

# Verify the Rust core

Start with the [model to Rust map](../../../spec/rust-port/README.md#executable-checks). Check the diff against each affected action. A new await, transaction boundary or rename can split an action even when the final state looks the same.

- In `crates/potpie-store-local/src/db.rs`, `doubled_map_size` must double exactly or stop. `read_txn`, `write_txn` and `force_sync` must all leave the gate before `resize_map` can unmap pages. Check new callers for direct use of `env`.
- In `crates/potpie-cli/src/runtime/upgrade/mod.rs`, retry `Attempt::switch`, `finish`, `carry` and `restore` from disk alone after each marker and rename. An incomplete fence at an old name looks like user data. Keep that case distinct from a real late write.
- In `crates/potpie-engine/src/{coordinator,plans}.rs`, check every cancellation point and lost reply against the permit lifetime and the transaction that saves the receipt.

Run the mapped tests and checks from the repo root. For a growth-only change, run `cargo kani -p potpie-store-local --harness growth_never_wraps_or_stalls` with Kani 0.69. Replacing checked doubling with saturating doubling in a scratch copy must fail. Run `./scripts/check-kani.sh` for all proofs: Kani alone can exit zero with an unreachable cover.

For state changes run `POTPIE_FULL_SPECS=1 ./scripts/check-specs.sh`. The runner expects specific violations on deliberately broken models. Read unexpected traces with `/statechart` and replay them against the mapped Rust steps. Fix the model if Rust cannot take the step. Otherwise keep the trace as a regression and report the violated promise. After an intended change, update actions, witnesses and negative controls together. On Linux, rebuild the CLI before running the crash sweep.

Sync commit: the commit adding this skill (`git log -1 --diff-filter=A --format=%H -- .agents/skills/verifying-rust-core/SKILL.md`). Use `/maintain-formal-verification-skill` for intervening unchecked changes. Replace the sync commit only after comparing the actions and rerunning the checks on the new revision.
