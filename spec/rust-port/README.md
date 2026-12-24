# Potpie Rust Port Specifications

This directory holds the frozen Phase 0 specifications for porting Potpie's core, storage, runtime, and CLI to Rust while shipping through PyPI (`abi3-py312` PyO3/maturin wheels + native `potpie` and `potpie-daemon` executables).

Every crate in the Rust workspace is built **spec-first and proof-first**:

1. Specifications here define the contracts before Rust code is written.
2. TLA+ models under `tla/` verify concurrency, recovery, lock ordering, and journal/restore protocols with TLC before implementation.
3. Kani harnesses and `proptest` suites inside each crate prove the pure invariants defined in `core-invariants.md`.
4. Shared backend conformance tests in `potpie-store-api` enforce identical behavior across every swappable database implementation.

## Locked Interface Decisions (C1–C6)

Approved by `dsantra92` before Phase 0:

| ID | Decision | Locked Contract |
| --- | --- | --- |
| C1 | CLI surface | Preserve all live commands, flags, exit codes (`0/1/2/3/4`), and `--json` envelopes; prune unimplemented `cloud` and stub backend profiles (`postgres`, `chroma`, `hosted`). Ship native `potpie` and `potpie-daemon` binaries in the PyPI wheel. |
| C2 | Python API boundary | Expose high-level Python SDK (`ContextEngine`, `AgentContextService`, `GraphWorkbench`, `OperationEndpoint` host hooks, `potpie_parsing`) via PyO3 releasing the GIL; keep storage backends as Rust traits (`potpie-store-api`). |
| C3 | PyPI layout | One primary compiled `abi3-py312` wheel (`potpie`) bundling native binaries and `potpie-parsing`, plus thin compatibility shims for `potpie-context-engine` and `potpie-parsing`. |
| C4 | HTTP surfaces in Rust | Rust daemon serves `POST /v1/operations` (strict request / lenient response JSON wire contract) and `/ui/api/*` + prebuilt Vite SPA. Hosted `/api/v1/context/*`, `potpie/integrations`, and `services/event-ledger` stay in Python calling `potpie-py`. |
| C5 | Storage architecture | Interface-first closed traits in `potpie-store-api` + shared conformance suite; `potpie-store-memory` reference oracle first, then swappable persistent backends (initial target informed by parallel DGX Spark benchmarks: LMDB/redb/SQLite WAL + `usearch`, plus optional remote FalkorDB). |
| C6 | Local embeddings | Built-in deterministic hashing embedder in base wheel + native Rust ONNX (`ort`) as optional `embeddings` extra. |

## Specification Index

- `interfaces.md` — Public CLI, Python SDK, wire protocol, config/home layout, and `potpie-store-api` Rust trait contracts.
- `protocol.md`: The frozen v3 wire contract, its serving rules, and the recorded reference decisions behind them.
- `core-invariants.md` — Formal algebraic and edge-case invariants for `potpie-core` (mapped 1:1 to Kani harnesses and `proptest` properties).
- `tla/IdempotencyKeyV2.tla` — Resolves the two open findings in `spec/graph-write/IdempotencyKey.tla` (`FailedRequestCanBeRetried` for content-derived keys and `RecordedOnce` via `WriteDisposition::Applied | Replayed`).
- `tla/OperationCoordinator.tla` — Deadlock freedom, mutual exclusion, writer progress, and graceful shutdown drain for `OperationCoordinator`.
- `tla/JournalRestore.tla` — Commit chain integrity, active resource guard blocking resets, and server-only `RestorePlan` verification.
- `tla/DurablePlan.tla`: The commit of a stored plan by several callers and across crashes, with three weakened versions that must fail.

## Verification Command

```bash
./scripts/check-specs.sh
```

Runs the existing `spec/graph-write/` suite (`GraphWrite`, `PlanCommit`, `IdempotencyKey`) plus every TLA+ model under `spec/rust-port/tla/`.
