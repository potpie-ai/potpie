--------------------------- MODULE JournalRestore ---------------------------
(***************************************************************************)
(* Phase 0 Rust-port specification for graph journal capture, commit chain *)
(* head integrity, resource-guard reset blocking, and server-only restore  *)
(* previews (RestorePlan).                                                 *)
(*                                                                         *)
(* Models one pot with:                                                    *)
(* - monotonic commit sequence & head hash                                 *)
(* - durable receipts (never deleted, even by reset or restore)            *)
(* - resource guard (blocks reset_pot while incomplete)                    *)
(* - server-stored rollback previews pinned to (expected_head, inverseHash)*)
(***************************************************************************)

EXTENDS Integers, FiniteSets

CONSTANTS
  MaxSeq,
  GuardBlocksReset,     \* FALSE allows reset while guard active (fault test)
  VerifyPreviewHeadHash \* FALSE skips head/hash check on restore (fault test)

Previews == 1..MaxSeq
Hashes == 1..MaxSeq

VARIABLES
  seq,            \* 0..MaxSeq: monotonic commit sequence (also models HEAD id)
  receipts,       \* SUBSET (1..MaxSeq): stored receipts
  guardActive,    \* BOOLEAN: active journal/resource guard
  storedPreviews, \* [Previews -> [valid: BOOLEAN, expectedHead: 0..MaxSeq, hash: Hashes]]
  lastAppliedOk,  \* BOOLEAN
  resetWhileGuard \* BOOLEAN witness flag

vars == <<seq, receipts, guardActive, storedPreviews, lastAppliedOk, resetWhileGuard>>

EmptyPreview == [valid |-> FALSE, expectedHead |-> 0, hash |-> 1]

Init ==
  /\ seq = 0
  /\ receipts = {}
  /\ guardActive = FALSE
  /\ storedPreviews = [p \in Previews |-> EmptyPreview]
  /\ lastAppliedOk = TRUE
  /\ resetWhileGuard = FALSE

\* Normal mutation write advances sequence, records durable receipt, and
\* invalidates no prior receipts.
CommitWrite ==
  /\ seq < MaxSeq
  /\ seq' = seq + 1
  /\ receipts' = receipts \cup {seq + 1}
  /\ lastAppliedOk' = TRUE
  /\ UNCHANGED <<guardActive, storedPreviews, resetWhileGuard>>

\* Start or clear a resource/journal capture guard.
StartGuard ==
  /\ ~guardActive
  /\ guardActive' = TRUE
  /\ UNCHANGED <<seq, receipts, storedPreviews, lastAppliedOk, resetWhileGuard>>

CompleteGuard ==
  /\ guardActive
  /\ guardActive' = FALSE
  /\ UNCHANGED <<seq, receipts, storedPreviews, lastAppliedOk, resetWhileGuard>>

\* Reset pot: MUST refuse while guardActive is TRUE, and MUST preserve all receipts.
ResetPot ==
  /\ seq < MaxSeq
  /\ (~GuardBlocksReset \/ ~guardActive)
  /\ resetWhileGuard' = (resetWhileGuard \/ guardActive)
  /\ seq' = seq + 1
  /\ receipts' = receipts \cup {seq + 1}
  /\ lastAppliedOk' = TRUE
  /\ UNCHANGED <<guardActive, storedPreviews>>

\* Server constructs and persists a RollbackPreview bound to current HEAD.
CreatePreview(p) ==
  /\ p \in Previews
  /\ seq > 0
  /\ ~storedPreviews[p].valid
  /\ storedPreviews' = [storedPreviews EXCEPT ![p] =
                          [valid |-> TRUE, expectedHead |-> seq, hash |-> seq]]
  /\ UNCHANGED <<seq, receipts, guardActive, lastAppliedOk, resetWhileGuard>>

\* Apply a stored server-side preview. A forged hash or stale HEAD must be rejected.
ApplyPreview(p, presentedHash) ==
  /\ p \in Previews
  /\ presentedHash \in Hashes
  /\ seq < MaxSeq
  /\ storedPreviews[p].valid
  /\ IF VerifyPreviewHeadHash
     THEN /\ storedPreviews[p].expectedHead = seq
          /\ storedPreviews[p].hash = presentedHash
     ELSE TRUE
  /\ seq' = seq + 1
  /\ receipts' = receipts \cup {seq + 1}
  /\ lastAppliedOk' = (storedPreviews[p].expectedHead = seq
                       /\ storedPreviews[p].hash = presentedHash)
  /\ UNCHANGED <<guardActive, storedPreviews, resetWhileGuard>>

Next ==
  \/ CommitWrite
  \/ StartGuard
  \/ CompleteGuard
  \/ ResetPot
  \/ \E p \in Previews: CreatePreview(p)
  \/ \E p \in Previews, h \in Hashes: ApplyPreview(p, h)

Spec == Init /\ [][Next]_vars

-----------------------------------------------------------------------------
TypeOK ==
  /\ seq \in 0..MaxSeq
  /\ receipts \subseteq 1..MaxSeq
  /\ guardActive \in BOOLEAN
  /\ lastAppliedOk \in BOOLEAN
  /\ resetWhileGuard \in BOOLEAN

ResetBlockedWhileGuardActive == ~resetWhileGuard

RestoreMatchesHeadAndHash == lastAppliedOk

HeadMonotonic == [][seq' >= seq]_vars

ReceiptsNeverLost == [][receipts \subseteq receipts']_vars

=============================================================================
