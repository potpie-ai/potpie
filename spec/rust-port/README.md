# Potpie Rust Port Specifications

This directory specifies the native Rust Potpie: one engine crate, a daemon and a CLI on one machine, and a protocol that any host can serve. The approved migration plan replaces two decisions of Phase 0. Potpie no longer ships as a PyO3 application wheel, and no hosted Python service stays in this repository.

Every crate in the Rust workspace is built **spec-first and proof-first**:

1. Specifications here define the contracts before Rust code is written.
2. TLA+ models under `tla/` verify concurrency, recovery, lock ordering, and journal/restore protocols with TLC before implementation.
3. Kani harnesses and `proptest` suites inside each crate prove the pure invariants defined in `core-invariants.md`.
4. Shared backend conformance tests in `potpie-store-api` enforce identical behavior across every swappable database implementation.

## Decisions

| Subject | Decision |
| --- | --- |
| CLI | Keep the live commands, flags, exit codes 0 to 4 and `--json` envelopes. Leave out what was never implemented: the `cloud` group and the `postgres`, `chroma` and `hosted` profiles. |
| Embedding | A Rust agent links `potpie-engine`, without a daemon, HTTP or Python. |
| Python | The package on PyPI becomes a client of the daemon, written in Python only. `potpie-py` is a draft that stays until that client passes. |
| Distribution | Signed native binaries of `potpie` and `potpie-daemon` for each platform. |
| Servers | This repository serves one machine. A managed host builds its own server and stores on these crates. |
| Storage | One LMDB environment for each pot, with its claim vectors in SQ8 files beside it, and SQLite FTS5 for documents. Every store passes the suite in `potpie-store-api`, and the memory store runs it first. |
| Embeddings | A built-in hash embedder, and ONNX for real ones. |

## Crates

- `potpie-core` has the rules. They are pure, and Kani and proptest check them.
- `potpie-protocol` has the wire contract.
- `potpie-store-api` has the store traits and their conformance suite. `potpie-store-memory` and `potpie-store-lmdb` implement them.
- `potpie-engine` runs every operation. `Engine` owns the stores and the locks. `ScopedPot` is one caller's view of one pot.
- `potpie-runtime` adds what a local process needs: its files, its stores and the request endpoint.
- `potpie-daemon` and `potpie-cli` are the two programs.

## Specification Index

- `interfaces.md`: The CLI, the home directory, the engine and the rules for a store.
- `protocol.md`: The frozen v3 wire contract, its serving rules, and the recorded reference decisions behind them.
- `core-invariants.md` — Formal algebraic and edge-case invariants for `potpie-core` (mapped 1:1 to Kani harnesses and `proptest` properties).
- `tla/IdempotencyKeyV2.tla` — Resolves the two open findings in `spec/graph-write/IdempotencyKey.tla` (`FailedRequestCanBeRetried` for content-derived keys and `RecordedOnce` via `WriteDisposition::Applied | Replayed`).
- `tla/OperationCoordinator.tla` — Deadlock freedom, mutual exclusion, writer progress, and graceful shutdown drain for `OperationCoordinator`.
- `tla/ClaimIndex.tla` — Claim vectors that stay true to their claims through process death, power failure and a second process.
- `tla/Retrieval.tla`: An answer whose claims were all true and allowed at one moment, while claims change.
- `tla/JournalRestore.tla` — Commit chain integrity, active resource guard blocking resets, and server-only `RestorePlan` verification.
- `tla/DurablePlan.tla`: The commit of a stored plan by several callers and across crashes, with three weakened versions that must fail.
- `tla/LedgerFollow.tla`: A follower that copies a ledger stream into a pot across crashes, replays and expired history.
- `tla/HomeUpgrade.tla`: The switch from a Python home to a native one, which leaves one of the two whole at every moment.

## Verification Command

```bash
./scripts/check-specs.sh
```

Runs the existing `spec/graph-write/` suite (`GraphWrite`, `PlanCommit`, `IdempotencyKey`) plus every TLA+ model under `spec/rust-port/tla/`.
