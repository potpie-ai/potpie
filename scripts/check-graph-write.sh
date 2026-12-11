#!/usr/bin/env bash
# Model-check the pot graph write door, the plan commit above it, and the
# idempotency key that binds a retried request to one plan.
# Needs Java. Downloads a pinned tla2tools.jar on first run.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SPEC_DIR="$ROOT/spec/graph-write"
JAR_DIR="$SPEC_DIR/.tools"
JAR="$JAR_DIR/tla2tools.jar"
# v1.7.4 is the newest TLA+ release that is not rebuilt. The v1.8.0 release
# is rebuilt from master, so its jar has no stable checksum.
TLA_RELEASE="v1.7.4"
URL="https://github.com/tlaplus/tlaplus/releases/download/$TLA_RELEASE/tla2tools.jar"
SHA256="936a262061c914694dfd669a543be24573c45d5aa0ff20a8b96b23d01e050e88"

# macOS ships a /usr/bin/java stub that fails without a JDK, and Homebrew's
# openjdk is not linked onto PATH. Set JAVA to use another runtime.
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

if ! JAVA_BIN="$(find_java)"; then
  echo "a working java is required to run TLC (set JAVA=/path/to/java)" >&2
  exit 1
fi

# GNU coreutils has sha256sum. macOS before 15 has only shasum.
sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | cut -d' ' -f1
  else
    shasum -a 256 "$1" | cut -d' ' -f1
  fi
}

mkdir -p "$JAR_DIR"
if [[ ! -f "$JAR" ]] || [[ "$(sha256_of "$JAR")" != "$SHA256" ]]; then
  echo "downloading tla2tools.jar $TLA_RELEASE"
  curl -fsSL -o "$JAR" "$URL"
  actual="$(sha256_of "$JAR")"
  if [[ "$actual" != "$SHA256" ]]; then
    echo "tla2tools.jar from $URL has sha256 $actual, expected $SHA256" >&2
    exit 1
  fi
fi

run_tlc() {
  local module="$1" cfg="$2"
  "$JAVA_BIN" -XX:+UseParallelGC -jar "$JAR" \
    -deadlock \
    -workers 1 \
    -cleanup \
    -metadir "$JAR_DIR/tlc" \
    -config "$SPEC_DIR/$cfg" \
    "$SPEC_DIR/$module.tla"
}

# An open finding: TLC must violate the named property. A pass means that
# the code or the model changed, and the finding needs another look.
expect_finding() {
  local module="$1" cfg="$2" property="$3" out
  out="$(mktemp)"
  if run_tlc "$module" "$cfg" >"$out" 2>&1; then
    cat "$out"
    rm -f "$out"
    echo "$cfg passed, but $property is an open finding: see spec/graph-write/README.md" >&2
    exit 1
  fi
  if ! grep -Eq "(Invariant|Action property) $property is violated" "$out"; then
    cat "$out"
    rm -f "$out"
    echo "$cfg failed, but not on $property" >&2
    exit 1
  fi
  echo "$property is violated, as recorded. The shortest path:"
  sed -n -E 's/^State ([0-9]+): <([A-Za-z]+) .*/  \1. \2/p' "$out"
  rm -f "$out"
}

echo "== graph write contract (must pass) =="
run_tlc GraphWrite GraphWrite.cfg

echo
echo "== plan commit contract (must pass) =="
run_tlc PlanCommit PlanCommit.cfg

echo
echo "== idempotency key contract (must pass) =="
run_tlc IdempotencyKey IdempotencyKey.cfg

echo
echo "== idempotency key finding: a failed request stays failed (must fail) =="
expect_finding IdempotencyKey IdempotencyKeyRetry.cfg FailedRequestCanBeRetried

echo
echo "== idempotency key finding: one write reported twice (must fail) =="
expect_finding IdempotencyKey IdempotencyKeyAnswers.cfg RecordedOnce

echo
echo "contracts passed. 2 open findings are unchanged."
