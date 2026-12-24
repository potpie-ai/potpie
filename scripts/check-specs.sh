#!/usr/bin/env bash
# Run all TLA+ model checks: existing graph-write models + Phase 0 Rust-port models.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
"$ROOT/scripts/check-graph-write.sh"

JAR="$ROOT/spec/graph-write/.tools/tla2tools.jar"
TLA_DIR="$ROOT/spec/rust-port/tla"

find_java() {
  local candidate
  for candidate in "${JAVA:-}" java \
    /opt/homebrew/opt/openjdk/bin/java /usr/local/opt/openjdk/bin/java; do
    if [[ -n "$candidate" ]] && "$candidate" -version >/dev/null 2>&1; then
      echo "$candidate"
      return 0
    fi
  done
  return 1
}

JAVA_BIN="$(find_java)"

run_tlc() {
  local module="$1" cfg="$2"
  "$JAVA_BIN" -XX:+UseParallelGC -jar "$JAR" \
    -deadlock \
    -workers auto \
    -cleanup \
    -metadir "$ROOT/spec/graph-write/.tools/tlc-rust-port" \
    -config "$TLA_DIR/$cfg" \
    "$TLA_DIR/$module.tla"
}

echo
echo "== Rust-port IdempotencyKeyV2 contract (resolves both open findings) =="
run_tlc IdempotencyKeyV2 IdempotencyKeyV2.cfg

echo
echo "== Rust-port OperationCoordinator contract (safety + deadlock/drain liveness) =="
run_tlc OperationCoordinator OperationCoordinator.cfg

echo
echo "== Rust-port JournalRestore contract (guard + restore head/hash + receipts) =="
run_tlc JournalRestore JournalRestore.cfg

echo
echo "All Phase 0 TLA+ specifications passed."
