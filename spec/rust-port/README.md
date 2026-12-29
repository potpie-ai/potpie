# Potpie Rust Port Specifications

This directory specifies the native Rust Potpie: one engine crate, a daemon and a CLI on one machine, and a protocol that any host can serve. The approved migration plan replaces two decisions of Phase 0. Potpie no longer ships as a PyO3 application wheel, and hosted Python services leave this repository.

Every crate in the Rust workspace is built **spec-first and proof-first**:

1. Specifications here define the contracts before Rust code is written.
2. TLA+ models under `tla/` verify concurrency, recovery, lock ordering, and journal/restore protocols with TLC before implementation.
3. Kani checks symbolic inputs to Rust functions. `proptest` samples larger inputs and histories.
4. The conformance suite in `potpie-store` checks memory and LMDB against the same contracts.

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
- `core-invariants.md`: Rule IDs used by the checks below.

## Executable checks

From the repository root, with Java, Kani 0.69 and Rust installed:

```bash
./scripts/check-specs.sh
./scripts/check-kani.sh
cargo build --locked -p potpie-cli
cargo test --locked --workspace
python3 scripts/check-upgrade-crashes.py  # Linux with strace
```

Kani checks the conditions in each `#[kani::proof]`, including its assumptions and loop bounds. A missing cover witness fails CI. TLC checks the models in `tla/` and the separate Python contracts under `spec/graph-write/`. Set `POTPIE_FULL_SPECS=1` to check three plans instead of two in `IdempotencyKeyV2`. The other bounds are in the `.cfg` files. The runner also requires specific counterexamples when guards are removed and witnesses for paths such as a successful replay.

| Model | Rust steps to compare with the model | Executable counterpart |
| --- | --- | --- |
| `HomeUpgrade`, `HomeRecovery` | `Attempt::switch`, `finish`, `carry`, `restore` | `runtime::upgrade::tests`, `check-upgrade-crashes.py` |
| `MapResize` | `PotDb::{read_txn,write_txn,resize_map,force_sync}` | `db::tests`, `two_processes.rs` |
| `JournalRestore` | `PreviewCheck::admit`, `Delta::undoing`, `apply_restore_preview` | `verify_journal_restore_contract`, `compare_history` |
| `IdempotencyKeyV2`, `DurablePlan` | `Plans::{prepare,known,commit_change}`, `PlanStore::add`, `compare_and_apply` | `lost_answers.rs`, `saved_again.rs`, `visibility.rs`, `verify_plan_store_contract` |
| `OperationCoordinator` | `acquire`, `OperationPermit::drop`, `drain_and_stop` | `coordinator::tests` |
| `HostTicket` | `Daemon::{shake_hands,exchange,send}` | `protocol_exchange.rs`, `cli_e2e.rs` |
| `LedgerFollow` | `Journal::{save,route}`, `Follower::apply` | `ledger.rs`, `test_daemon_ledger_ingestion.py` |
| `DocumentHalf` | `import_document`, `delete_document`, `import_snapshot` then `publish`, `reset_context` with `reset_pot` then `purge` | `a_late_retry_of_a_reset_or_an_import_leaves_newer_documents_alone` |
| `ClaimIndex`, `Retrieval` | `embed_claims`, `store_vectors`, `find_similar_claims`, `find_candidates` | `two_processes.rs`, `verify_candidates_contract`, `recall.rs` |

The Rust tests exercise these steps independently. TLC does not read Rust. Recheck the abstraction when a lock, transaction, write, retry or cancellation point moves.
