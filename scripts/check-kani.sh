#!/usr/bin/env bash
# Kani 0.69 exits successfully even when a cover goal is unreachable.
set -euo pipefail
cd "$(dirname "$0")/.."
cargo kani -p potpie-core -p potpie-store -p potpie-store-local \
  --output-format terse -j 2 | awk '
  { print; fflush() }
  /cover properties satisfied/ {
    seen = 1
    if ($(NF-5) != $(NF-3)) { failed = 1; print "Unreachable cover:", $0 > "/dev/stderr" }
  }
  END {
    if (!seen) print "Missing Kani cover results" > "/dev/stderr"
    if (failed || !seen) exit 1
  }'
