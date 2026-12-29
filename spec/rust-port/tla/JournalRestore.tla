--------------------------- MODULE JournalRestore ---------------------------
(***************************************************************************)
(* The journal of one pot: its commit chain, the resource guard, and the   *)
(* restore previews that the server keeps (JRN-1 to JRN-7).                *)
(*                                                                         *)
(* - A commit moves the head on and leaves a receipt that nothing deletes. *)
(* - The resource guard blocks a reset and a restore while it is active.   *)
(* - A preview is bound to the head it was made for, the hash of its       *)
(*   change, its owner and a deadline. Applying it stores its commit with  *)
(*   it, in the transaction that writes the graph.                         *)
(***************************************************************************)

EXTENDS Integers, FiniteSets

CONSTANTS
  MaxSeq,
  MaxPreviews,
  Actors,
  \* Each of these is TRUE in the contract. FALSE removes one guard.
  GuardBlocksReset,
  VerifyPreviewHeadHash,
  CheckOwner,
  CheckDeadline,
  ReplayFirst

Previews == 1..MaxPreviews
Hashes == 1..MaxSeq

VARIABLES
  seq,            \* The sequence of the head. It also names the commit.
  receipts,       \* The commits that have a stored receipt.
  guardActive,
  enabled,        \* Whether the pot still allows restores.
  previews,
  last,           \* What the last request to apply a preview met and got.
  resetWhileGuard

vars == <<seq, receipts, guardActive, enabled, previews, last, resetWhileGuard>>

NoPreview == [made |-> FALSE, owner |-> CHOOSE a \in Actors: TRUE,
              head |-> 0, hash |-> 1, live |-> FALSE, commit |-> 0]

NoRequest == [kind |-> "none", owned |-> TRUE, fresh |-> TRUE, live |-> TRUE,
              done |-> FALSE, allowed |-> TRUE]

Init ==
  /\ seq = 0
  /\ receipts = {}
  /\ guardActive = FALSE
  /\ enabled = TRUE
  /\ previews = [p \in Previews |-> NoPreview]
  /\ last = NoRequest
  /\ resetWhileGuard = FALSE

AddCommit ==
  /\ seq' = seq + 1
  /\ receipts' = receipts \cup {seq + 1}

CommitWrite ==
  /\ seq < MaxSeq
  /\ AddCommit
  /\ UNCHANGED <<guardActive, enabled, previews, last, resetWhileGuard>>

ChangeGuard ==
  /\ guardActive' = ~guardActive
  /\ UNCHANGED <<seq, receipts, enabled, previews, last, resetWhileGuard>>

\* There is no way back.
DisableRollback ==
  /\ enabled
  /\ enabled' = FALSE
  /\ UNCHANGED <<seq, receipts, guardActive, previews, last, resetWhileGuard>>

ResetPot ==
  /\ seq < MaxSeq
  /\ ~GuardBlocksReset \/ ~guardActive
  /\ resetWhileGuard' = (resetWhileGuard \/ guardActive)
  /\ AddCommit
  /\ UNCHANGED <<guardActive, enabled, previews, last>>

CreatePreview(p, actor) ==
  /\ seq > 0
  /\ enabled
  /\ ~guardActive
  /\ ~previews[p].made
  /\ previews' = [previews EXCEPT ![p] =
       [made |-> TRUE, owner |-> actor, head |-> seq, hash |-> seq,
        live |-> TRUE, commit |-> 0]]
  /\ UNCHANGED <<seq, receipts, guardActive, enabled, last, resetWhileGuard>>

PassDeadline(p) ==
  /\ previews[p].live
  /\ previews' = [previews EXCEPT ![p].live = FALSE]
  /\ UNCHANGED <<seq, receipts, guardActive, enabled, last, resetWhileGuard>>

\* `hash` is the hash of the change as the server works it out again now.
ApplyPreview(p, actor, hash) ==
  LET preview == previews[p]
      owned == preview.owner = actor
      done == preview.commit # 0
      fresh == preview.head = seq /\ preview.hash = hash
      allowed == enabled /\ ~guardActive
      replays == (owned \/ ~CheckOwner) /\ done /\ ReplayFirst
      writes == /\ ~replays
                /\ owned \/ ~CheckOwner
                /\ allowed
                /\ preview.live \/ ~CheckDeadline
                /\ fresh \/ ~VerifyPreviewHeadHash
      met(kind) == [kind |-> kind, owned |-> owned, fresh |-> fresh,
                    live |-> preview.live, done |-> done, allowed |-> allowed]
  IN
  /\ preview.made
  /\ writes => seq < MaxSeq
  /\ IF writes
     THEN /\ AddCommit
          /\ previews' = [previews EXCEPT ![p].commit = seq + 1]
          /\ last' = met("committed")
     ELSE /\ last' = met(IF replays THEN "replayed" ELSE "refused")
          /\ UNCHANGED <<seq, receipts, previews>>
  /\ UNCHANGED <<guardActive, enabled, resetWhileGuard>>

Next ==
  \/ CommitWrite
  \/ ChangeGuard
  \/ DisableRollback
  \/ ResetPot
  \/ \E p \in Previews: PassDeadline(p)
  \/ \E p \in Previews, a \in Actors: CreatePreview(p, a)
  \/ \E p \in Previews, a \in Actors, h \in Hashes: ApplyPreview(p, a, h)

Spec == Init /\ [][Next]_vars

-----------------------------------------------------------------------------
TypeOK ==
  /\ seq \in 0..MaxSeq
  /\ receipts \subseteq 1..MaxSeq
  /\ guardActive \in BOOLEAN
  /\ enabled \in BOOLEAN
  /\ previews \in [Previews -> [made: BOOLEAN, owner: Actors, head: 0..MaxSeq,
                                hash: Hashes, live: BOOLEAN, commit: 0..MaxSeq]]
  /\ last.kind \in {"none", "committed", "replayed", "refused"}
  /\ resetWhileGuard \in BOOLEAN

ResetBlockedWhileGuardActive == ~resetWhileGuard

Wrote == last.kind = "committed"

RestoreMatchesHeadAndHash == Wrote => last.fresh

RestoreNeedsPermission == Wrote => last.allowed

\* JRN-5
OnlyOwnerApplies == last.kind \in {"committed", "replayed"} => last.owned
ExpiredNeverWrites == Wrote => last.live

\* JRN-6
AppliedOnce == Wrote => ~last.done
RetryGetsItsCommit == last.owned /\ last.done => last.kind = "replayed"
AppliedHasReceipt ==
  \A p \in Previews: previews[p].commit # 0 => previews[p].commit \in receipts

HeadMonotonic == [][seq' >= seq]_vars

ReceiptsNeverLost == [][receipts \subseteq receipts']_vars

\* JRN-7
DisabledForGood == [][enabled' => enabled]_vars

NeverReplayedAfterExpiry == last.kind # "replayed" \/ last.live

=============================================================================
