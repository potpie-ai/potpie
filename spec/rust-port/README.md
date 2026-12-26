# Potpie Rust Port Specifications

This directory specifies the native Rust Potpie: one engine crate, a daemon and a CLI on one machine, and a protocol that any host can serve. The approved migration plan replaces two decisions of Phase 0. Potpie no longer ships as a PyO3 application wheel, and hosted Python services leave this repository.

Every crate in the Rust workspace is built **spec-first and proof-first**:

1. Specifications here define the contracts before Rust code is written.
2. TLA+ models under `tla/` verify concurrency, recovery, lock ordering, and journal/restore protocols with TLC before implementation.
3. Kani harnesses and `proptest` suites inside each crate prove the pure invariants defined in `core-invariants.md`.
4. Shared backend conformance tests in `potpie-store` enforce identical behavior across every swappable database implementation.

## Decisions

| Subject | Decision |
| --- | --- |
| CLI | Keep the live commands, flags, exit codes 0 to 4 and `--json` envelopes. Leave out what was never implemented: the `cloud` group and the `postgres`, `chroma` and `hosted` profiles. |
| Embedding | A Rust agent links `potpie-engine`, without a daemon, HTTP or Python. |
| Python | `sdk/python` is `potpie-sdk`, a client of the daemon or a managed host, written in Python only. |
| Distribution | Signed native binaries of `potpie` and `potpie-daemon` for each platform. |
| Servers | This repository serves one machine. A managed host builds its own server and stores on these crates. |
| Storage | One LMDB environment for each pot, with its claim vectors in SQ8 files beside it, and SQLite FTS5 for documents. Every store passes the suite in `potpie-store`, and the memory store runs it first. |
| Embeddings | A built-in hash embedder, and ONNX for real ones. |

## Python that is left

A managed host still imports the Python engine from this repository. Until it runs the native one, these stay: `potpie/runtime`, `potpie/pots`, `potpie/skills`, `potpie/agent_context.py`, `potpie/context-engine` and the Python module of `potpie/parsing`. `potpie/integrations`, `services/event-ledger` and `deploy/github-ingestion` stay until their live service moves or is retired. No user installs any of them, and PyPI gets no new version.

## Crates

Each crate's `lib.rs` says what it owns, which Potpie crates it may depend on and what it must never touch. `scripts/check-crate-boundaries.py` checks the dependencies.

- `potpie-parsing` finds, extracts and searches files that a caller supplies. It depends on no other Potpie crate.
- `potpie-integrations` will map provider data to import candidates. It depends only on `potpie-core`, and has no connector yet.
- `potpie-core` has the rules and the v3 wire contract (`potpie_core::protocol`). They are pure, and Kani and proptest check them.
- `potpie-store` has the store traits. Its `test-support` feature adds the memory store and the conformance suite that every store passes.
- `potpie-engine` runs every operation and chooses the embedder. `Engine` owns the stores and the locks. `ScopedPot` is one caller's view of one pot.
- `potpie-store-local` is the local store: LMDB for each pot, claim vectors beside it and SQLite for documents.
- `potpie-store-postgres` and `potpie-store-falkordb` will be the hosted stores. They have no code yet.
- `potpie-cli` builds the two programs, `potpie` and `potpie-daemon`, and the local runtime they share: the files of a home, its stores and the request endpoint.

## Specification Index

- `interfaces.md`: The CLI, the home directory, the engine and the rules for a store.
- `protocol.md`: The frozen v3 wire contract, its serving rules, and the recorded reference decisions behind them.
- `core-invariants.md` — Formal algebraic and edge-case invariants for `potpie-core` (mapped 1:1 to Kani harnesses and `proptest` properties).
- `tla/IdempotencyKeyV2.tla` — Resolves the two open findings in `spec/graph-write/IdempotencyKey.tla` (`FailedRequestCanBeRetried` for content-derived keys and `RecordedOnce` via `WriteDisposition::Applied | Replayed`), and frees the key of a write that a reset or a restore took back (`DuplicateMeansPresent`).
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
