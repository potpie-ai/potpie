#!/usr/bin/env bash
# Model-check the pot graph write door and the plan commit above it.
# Needs Java. Downloads a pinned tla2tools.jar on first run.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SPEC_DIR="$ROOT/spec/graph-write"
JAR_DIR="$SPEC_DIR/.tools"
JAR="$JAR_DIR/tla2tools.jar"
URL="https://github.com/tlaplus/tlaplus/releases/download/v1.8.0/tla2tools.jar"
SHA256="15d103b7e5617780bcc904c0af12f1ad242e2b345c0301136c5be4588f17edac"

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

mkdir -p "$JAR_DIR"
if [[ ! -f "$JAR" ]] || ! echo "${SHA256}  ${JAR}" | sha256sum -c - >/dev/null 2>&1; then
  echo "downloading tla2tools.jar v1.8.0"
  curl -fsSL -o "$JAR" "$URL"
  echo "${SHA256}  ${JAR}" | sha256sum -c -
fi

run_tlc() {
  local module="$1" cfg="$2"
  "$JAVA_BIN" -XX:+UseParallelGC -jar "$JAR" \
    -deadlock \
    -workers 1 \
    -cleanup \
    -metadir "$JAR_DIR/tlc" \
    -teSpecOutDir "$JAR_DIR/tlc" \
    -config "$SPEC_DIR/$cfg" \
    "$SPEC_DIR/$module.tla"
}

# A recorded finding: the run must fail, and must fail on the named property.
expect_finding() {
  local module="$1" cfg="$2" property="$3" out code
  set +e
  out="$(run_tlc "$module" "$cfg" 2>&1)"
  code=$?
  set -e
  printf '%s\n' "$out"
  if [[ "$code" -eq 0 ]]; then
    echo "$property passed in $cfg. The code now keeps this promise, or the model no longer describes it; update the model and this script." >&2
    exit 1
  fi
  if ! grep -q "$property is violated" <<<"$out"; then
    echo "$cfg failed for a reason other than $property" >&2
    exit 1
  fi
}

echo "== graph write contract (must pass) =="
run_tlc GraphWrite GraphWrite.cfg

echo
echo "== plan commit contract (must pass) =="
run_tlc PlanCommit PlanCommit.cfg

echo
echo "== plan commit promise (must fail: a live commit is taken over as stale) =="
expect_finding PlanCommit PlanCommitPromise.cfg FailedMeansNotLanded

echo
echo "== plan commit promise without takeover (must fail: the error row repeats) =="
expect_finding PlanCommit PlanCommitPromiseNoTakeover.cfg FailedMeansNotLanded

echo
echo "contracts passed. known finding reproduced:"
echo "  GraphWorkbenchService.commit can store a plan as conflict or expired, and tell its caller that nothing was applied, after the plan's write landed."
