#!/usr/bin/env bash
# Run all TLA+ model checks: existing graph-write models + Phase 0 Rust-port models.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
"$ROOT/scripts/check-graph-write.sh"

JAR="$ROOT/spec/graph-write/.tools/tla2tools.jar"
TLA_DIR="$ROOT/spec/rust-port/tla"
configs="$(mktemp -d)"
trap 'rm -rf "$configs"' EXIT
# TLC 1.7.4 resolves configs beside the module, even for absolute paths.
cp "$TLA_DIR"/*.cfg "$TLA_DIR"/*.tla "$configs/"
# Two plans cover competing reservations and retries. Keep the three-plan
# state space in the checked-in configurations for full and scheduled runs.
if [[ ${POTPIE_FULL_SPECS:-0} != 1 ]]; then
  for cfg in "$TLA_DIR"/IdempotencyKeyV2*.cfg; do
    sed 's/MaxPlans = 3/MaxPlans = 2/' "$cfg" > "$configs/${cfg##*/}"
  done
fi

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
  "$JAVA_BIN" -Djava.io.tmpdir="$configs" -XX:+UseParallelGC -jar "$JAR" \
    -deadlock \
    -workers auto \
    -cleanup \
    -metadir "$configs/states" \
    -config "$configs/$cfg" \
    "$configs/$module.tla"
}

# A weakened version of a contract must fail on the property that it breaks.
expect_violation() {
  local module="$1" cfg="$2" property="$3" out
  local message="${4:-(Invariant|Action property) $property is violated}"
  out="$(mktemp)"
  if run_tlc "$module" "$cfg" >"$out" 2>&1; then
    cat "$out"
    rm -f "$out"
    echo "$cfg passed, but it must violate $property" >&2
    exit 1
  fi
  if ! grep -Eq "$message" "$out"; then
    cat "$out"
    rm -f "$out"
    echo "$cfg failed, but not on $property" >&2
    exit 1
  fi
  rm -f "$out"
}

# Reuse the contract's bounds and isolate one property per counterexample.
# With no guard removed, a violation of Never... is a reachability witness.
counterexample() {
  local module="$1" property="$2" guard cfg="$1-$2.cfg" base="$1.cfg"
  shift 2
  if [[ "${1:-}" == *.cfg ]]; then base="$1"; shift; fi
  echo "== $module: require a counterexample to $property ($*) =="
  sed '/^INVARIANT/,$d' "$configs/$base" > "$configs/$cfg"
  for guard in "$@"; do
    grep -q "^  $guard = TRUE$" "$configs/$cfg"
    sed "s/^  $guard = TRUE$/  $guard = FALSE/" "$configs/$cfg" > "$configs/changed"
    mv "$configs/changed" "$configs/$cfg"
  done
  awk -v name="$property" '/^PROPERT/ { temporal=1 }
    $1 == name { action=temporal }
    END { print (action ? "PROPERTY" : "INVARIANT"), name }' "$configs/$base" >> "$configs/$cfg"
  expect_violation "$module" "$cfg" "$property"
}

echo
echo "== Rust-port IdempotencyKeyV2 contract (resolves both open findings) =="
run_tlc IdempotencyKeyV2 IdempotencyKeyV2.cfg
counterexample IdempotencyKeyV2 NeverReplayed
counterexample IdempotencyKeyV2 OneOwnerPerKey AtomicReserve
counterexample IdempotencyKeyV2 AcceptedMeansLanded ChecksContent
counterexample IdempotencyKeyV2 RecordedOnce DistinguishesDisposition
counterexample IdempotencyKeyV2 FailedRequestCanBeRetried RetiresFailedOwner
counterexample IdempotencyKeyV2 KeyAppliedAtMostOnce AtomicReserve DoorChecksRevision

echo
echo "== Rust-port IdempotencyKeyV2 with resets and restores =="
run_tlc IdempotencyKeyV2 IdempotencyKeyV2Undo.cfg
counterexample IdempotencyKeyV2 NeverRecordedAgain IdempotencyKeyV2Undo.cfg

echo
echo "== Rust-port IdempotencyKeyV2 that keeps the key of an undone write (must fail) =="
expect_violation IdempotencyKeyV2 IdempotencyKeyV2UndoKept.cfg DuplicateMeansPresent

echo
echo "== Rust-port OperationCoordinator contract (safety + deadlock/drain liveness) =="
run_tlc OperationCoordinator OperationCoordinator.cfg
expect_violation OperationCoordinator OperationCoordinatorOrder.cfg NoCircularWait
expect_violation OperationCoordinator OperationCoordinatorCancel.cfg ShutdownCompletes \
  "Temporal properties were violated"

echo
echo "== Rust-port JournalRestore contract (head/hash, owner, deadline, replay) =="
run_tlc JournalRestore JournalRestore.cfg
counterexample JournalRestore NeverReplayedAfterExpiry
counterexample JournalRestore ResetBlockedWhileGuardActive GuardBlocksReset
counterexample JournalRestore RestoreMatchesHeadAndHash VerifyPreviewHeadHash

echo
echo "== Rust-port JournalRestore without each of its preview guards (must fail) =="
expect_violation JournalRestore JournalRestoreOwner.cfg OnlyOwnerApplies
expect_violation JournalRestore JournalRestoreDeadline.cfg ExpiredNeverWrites
expect_violation JournalRestore JournalRestoreReplay.cfg RetryGetsItsCommit

echo
echo "== Rust-port DurablePlan contract (lands once, approval, deadline, conflict) =="
run_tlc DurablePlan DurablePlan.cfg
counterexample DurablePlan NeverCommitted
counterexample DurablePlan NeverUnknown

echo
echo "== Rust-port DurablePlan without each of its five guards (must fail) =="
expect_violation DurablePlan DurablePlanExpires.cfg FailedMeansAbsent
expect_violation DurablePlan DurablePlanRevision.cfg FailedMeansAbsent
expect_violation DurablePlan DurablePlanSplit.cfg LandsOnce
expect_violation DurablePlan DurablePlanResend.cfg LandsOnce
expect_violation DurablePlan DurablePlanGrant.cfg LandsGranted

echo
echo "== Rust-port DocumentHalf contract (texts and graph in two stores) =="
run_tlc DocumentHalf DocumentHalf.cfg
counterexample DocumentHalf NeverSettledBoth

echo
echo "== Rust-port DocumentHalf without each part of its stamp (must fail) =="
expect_violation DocumentHalf DocumentHalfReplay.cfg NewerChangeStays
expect_violation DocumentHalf DocumentHalfUpTo.cfg NewerChangeStays
expect_violation DocumentHalf DocumentHalfStamp.cfg DoneIsDone

echo "== LMDB remap while transactions and sync compete =="
run_tlc MapResize MapResize.cfg
counterexample MapResize NeverStale
counterexample MapResize NoLiveTransaction WaitForUsers
counterexample MapResize NoConcurrentSync GateSync
counterexample MapResize NoShrink RecheckSize
counterexample MapResize NoDanglingAccess FailClosed

echo
echo "== Rust-port ClaimIndex contract (vectors beside LMDB, two processes) =="
run_tlc ClaimIndex ClaimIndex.cfg

echo
echo "== Rust-port ClaimIndex without each of its seven guards (must fail) =="
expect_violation ClaimIndex ClaimIndexSplit.cfg MeasuredIsCurrent
expect_violation ClaimIndex ClaimIndexRecheck.cfg MeasuredIsCurrent
expect_violation ClaimIndex ClaimIndexCompare.cfg MeasuredIsCurrent
expect_violation ClaimIndex ClaimIndexSync.cfg MeasuredIsDurable
expect_violation ClaimIndex ClaimIndexRemap.cfg SlotsAreCurrent
expect_violation ClaimIndex ClaimIndexNested.cfg NoCircularWait
# TLC does not name a liveness property, but this version checks only one.
expect_violation ClaimIndex ClaimIndexTurnstile.cfg DrainFinishes \
  "Temporal properties were violated"

echo
echo "== Rust-port Retrieval contract (pick, measure, fetch while claims change) =="
run_tlc Retrieval Retrieval.cfg
counterexample Retrieval NeverFilledAfterChange

echo
echo "== Rust-port Retrieval without each of its three guards (must fail) =="
expect_violation Retrieval RetrievalFilter.cfg BestAllowed
expect_violation Retrieval RetrievalRecheck.cfg OneMoment
expect_violation Retrieval RetrievalSnapshot.cfg OneMoment

echo
echo "== Rust-port LedgerFollow contract (nothing lost, nothing twice, gaps are said) =="
run_tlc LedgerFollow LedgerFollow.cfg

echo
echo "== Rust-port LedgerFollow without each of its five guards (must fail) =="
expect_violation LedgerFollow LedgerFollowPage.cfg NothingLost
expect_violation LedgerFollow LedgerFollowGap.cfg NothingLost
expect_violation LedgerFollow LedgerFollowKey.cfg LandsOnce
expect_violation LedgerFollow LedgerFollowReceipt.cfg ReceiptIsTrue
expect_violation LedgerFollow LedgerFollowUndo.cfg WorkEnds \
  "Temporal properties were violated"

echo
echo "== Rust-port HostTicket contract (mixed versions, restarts, lost replies) =="
run_tlc HostTicket HostTicket.cfg

echo
echo "== Rust-port HostTicket without each of its three guards (must fail) =="
expect_violation HostTicket HostTicketBoot.cfg RunsWhereItWasMet
expect_violation HostTicket HostTicketStrict.cfg RunsAsAsked
expect_violation HostTicket HostTicketResend.cfg RunsAtMostOnce

echo
echo "== Rust-port HomeUpgrade contract (old or new home, late writes, going back, lost files) =="
run_tlc HomeUpgrade HomeUpgrade.cfg

echo
echo "== Rust-port HomeUpgrade without each of its eight guards (must fail) =="
expect_violation HomeUpgrade HomeUpgradeSync.cfg CompleteHome
expect_violation HomeUpgrade HomeUpgradeRecheck.cfg NothingLostInSilence
expect_violation HomeUpgrade HomeUpgradeFence.cfg CompleteHome
expect_violation HomeUpgrade HomeUpgradeRestore.cfg NewWritesStay
expect_violation HomeUpgrade HomeUpgradeUsed.cfg NewWritesStay
expect_violation HomeUpgrade HomeUpgradeBackup.cfg CompleteHome
expect_violation HomeUpgrade HomeUpgradeCatalog.cfg NewWritesStay
expect_violation HomeUpgrade HomeUpgradeLate.cfg NothingOnlyInBackup

echo "== Home recovery across repeated process kills =="
run_tlc HomeRecovery HomeRecovery.cfg
counterexample HomeRecovery NoOrphan StageSettings
counterexample HomeRecovery Ready SyncRetry
counterexample HomeRecovery NoFalseLateWrite AtomicMove
counterexample HomeRecovery NoFalseLateWrite StageFence
counterexample HomeRecovery WholeOnReturn DetachFence
counterexample HomeRecovery WholeOnReturn RestoreLast

echo
echo "All Rust-port TLA+ specifications passed."
