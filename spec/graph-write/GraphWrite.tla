------------------------------ MODULE GraphWrite ------------------------------
(***************************************************************************)
(* Pot graph write door behind async ContextEngine.                        *)
(*                                                                         *)
(* One step here is one indivisible critical section in the code: the      *)
(* in-memory state_lock, the embedded JSON or Ladybug store lock, the      *)
(* FalkorDB WATCH/MULTI/EXEC, or the Neo4j revision-node transaction.      *)
(* FalkorDB and FalkorDB Lite share falkordb_atomic.apply_atomic.          *)
(*                                                                         *)
(* Journal capture (an active graph journal, restore, resource guards) is  *)
(* not this model. See spec/graph-write/README.md.                         *)
(***************************************************************************)

EXTENDS Integers

CONSTANTS MaxRevision, SkipRevisionCheck, SkipReceiptLookup

\* GEN is a mutation id the backend generated for a reset that came without
\* one. It is never presented twice, so its receipt is not tracked.
GEN == "gen"
Mids == {"m1", "m2"}
\* R is the body of a reset: MutationBatch(reset_pot=True).
Bodies == {"A", "B"}
Writers == {"w1", "w2"}
Claims == {"c1", "c2"}
\* c1 is the claim whose closure the correction froze when it was prepared.
\* c2 is another live claim on the same edge that preparation did not select.
Frozen == {"c1"}
NULL == "null"

VARIABLES
  revision, \* pot revision. prepared.expected_version is compared with it.
  live,     \* claim keys currently live
  slot,     \* last fresh body that landed. "none" after reset.
  receipts, \* mutation id -> body fingerprint, or NULL
  op,       \* per writer: none | commit | correct | reset
  snap,     \* revision observed when that writer prepared
  mid,
  body

vars == <<revision, live, slot, receipts, op, snap, mid, body>>

Init ==
  /\ revision = 0
  /\ live = Claims
  /\ slot = "none"
  /\ receipts = [m \in Mids |-> NULL]
  /\ op = [w \in Writers |-> "none"]
  /\ snap = [w \in Writers |-> 0]
  /\ mid = [w \in Writers |-> "m1"]
  /\ body = [w \in Writers |-> "A"]

\* The receipt stored under the writer's mutation id.
Receipt(w) == IF mid[w] = GEN THEN NULL ELSE receipts[mid[w]]

\* Receipt lookup at the top of every door. SkipReceiptLookup mirrors
\* deleting that lookup.
Gate(w) ==
  IF SkipReceiptLookup \/ Receipt(w) = NULL
  THEN "absent"
  ELSE IF Receipt(w) = body[w]
  THEN "replay"
  ELSE "reject"

StoreReceipt(w) ==
  receipts' = IF mid[w] = GEN THEN receipts
              ELSE [receipts EXCEPT ![mid[w]] = body[w]]

Release(w) == op' = [op EXCEPT ![w] = "none"]

\* A prepared write: propose_mutation froze the batch, its mutation id, and
\* the revision it read. commit, mutate and record all prepare this way.
Prepare(w, chosenOp, chosenMid, chosenBody) ==
  /\ op[w] = "none"
  /\ op' = [op EXCEPT ![w] = chosenOp]
  /\ snap' = [snap EXCEPT ![w] = revision]
  /\ mid' = [mid EXCEPT ![w] = chosenMid]
  /\ body' = [body EXCEPT ![w] = chosenBody]
  /\ UNCHANGED <<revision, live, slot, receipts>>

\* A reset request. It reads nothing, so it has no planned revision.
RequestReset(w, chosenMid) ==
  /\ op[w] = "none"
  /\ op' = [op EXCEPT ![w] = "reset"]
  /\ mid' = [mid EXCEPT ![w] = chosenMid]
  /\ body' = [body EXCEPT ![w] = "R"]
  /\ UNCHANGED <<revision, live, slot, receipts, snap>>

\* compare_and_apply with a prepared mutation: receipt first, then the frozen
\* revision, then one write that also bumps the revision and stores the receipt.
CompareAndApply(w) ==
  /\ op[w] \in {"commit", "correct"}
  /\ LET gate == Gate(w)
     IN \/ /\ gate \in {"replay", "reject"}
           /\ Release(w)
           /\ UNCHANGED <<revision, live, slot, receipts, snap, mid, body>>
        \/ /\ gate = "absent"
           /\ revision # snap[w]
           /\ ~SkipRevisionCheck
           /\ Release(w)
           /\ UNCHANGED <<revision, live, slot, receipts, snap, mid, body>>
        \/ /\ gate = "absent"
           /\ \/ revision = snap[w]
              \/ SkipRevisionCheck
           /\ revision < MaxRevision
           /\ revision' = revision + 1
           /\ IF op[w] = "correct"
              THEN /\ live' = live \ Frozen
                   /\ slot' = slot
              ELSE /\ live' = live \cup (IF body[w] = "A" THEN {"c1"} ELSE {"c2"})
                   /\ slot' = body[w]
           /\ StoreReceipt(w)
           /\ Release(w)
           /\ UNCHANGED <<snap, mid, body>>

\* reset_pot: mutation.apply of MutationBatch(reset_pot=True) with no
\* prepared mutation. Receipt first. No revision is compared: FalkorDB
\* retries at the revision it reads, the other backends do not compare.
ResetApply(w) ==
  /\ op[w] = "reset"
  /\ LET gate == Gate(w)
     IN \/ /\ gate \in {"replay", "reject"}
           /\ Release(w)
           /\ UNCHANGED <<revision, live, slot, receipts, snap, mid, body>>
        \/ /\ gate = "absent"
           /\ revision < MaxRevision
           /\ revision' = revision + 1
           /\ live' = {}
           /\ slot' = "none"
           /\ StoreReceipt(w)
           /\ Release(w)
           /\ UNCHANGED <<snap, mid, body>>

Next ==
  \/ \E w \in Writers, chosenOp \in {"commit", "correct"},
          chosenMid \in Mids, chosenBody \in Bodies:
       Prepare(w, chosenOp, chosenMid, chosenBody)
  \/ \E w \in Writers, chosenMid \in Mids \cup {GEN}: RequestReset(w, chosenMid)
  \/ \E w \in Writers: CompareAndApply(w)
  \/ \E w \in Writers: ResetApply(w)

Spec == Init /\ [][Next]_vars

-----------------------------------------------------------------------------
\* Properties the atomic door keeps. Checked by GraphWrite.cfg.

\* A prepared write whose receipt is absent commits only at the revision it
\* was prepared on. This covers commit, mutate, record, and corrections.
\* A removed revision check makes a stale writer bump the revision here.
StaleCompareRejected ==
  [][
    \A w \in Writers:
      /\ op[w] \in {"commit", "correct"}
      /\ op'[w] = "none"
      /\ revision # snap[w]
      /\ Receipt(w) = NULL
      => revision' = revision /\ live' = live /\ slot' = slot
         /\ receipts' = receipts
  ]_vars

\* Same mutation id and same body returns the stored receipt and writes
\* nothing. A reset that is sent again does not wipe the pot again.
ReplayIsStable ==
  [][
    \A w \in Writers:
      /\ op[w] # "none"
      /\ op'[w] = "none"
      /\ Receipt(w) = body[w]
      => UNCHANGED <<revision, live, slot, receipts>>
  ]_vars

\* Same mutation id and a different body is rejected and writes nothing.
DifferentBodyRejected ==
  [][
    \A w \in Writers:
      /\ op[w] # "none"
      /\ op'[w] = "none"
      /\ Receipt(w) # NULL
      /\ Receipt(w) # body[w]
      => UNCHANGED <<revision, live, slot, receipts>>
  ]_vars

\* A stored fingerprint is never replaced or dropped, not even by a reset.
ReceiptsStick ==
  [][
    \A m \in Mids: receipts[m] # NULL => receipts'[m] = receipts[m]
  ]_vars

\* A fresh prepared write at the revision it was prepared on lands: it bumps
\* the revision and stores its receipt. A commit puts its body in the slot. A
\* correction closes every claim that it froze.
FreshWriteLands ==
  [][
    \A w \in Writers:
      /\ op[w] \in {"commit", "correct"}
      /\ op'[w] = "none"
      /\ Receipt(w) = NULL
      /\ revision = snap[w]
      => /\ revision' = revision + 1
         /\ receipts'[mid[w]] = body[w]
         /\ op[w] = "commit" => slot' = body[w]
         /\ op[w] = "correct" => live' \cap Frozen = {}
  ]_vars

\* A reset whose receipt is absent lands: it bumps the revision, clears live
\* claims, and stores its own receipt and no other. A generated id (GEN) has
\* no tracked receipt.
ResetShape ==
  [][
    \A w \in Writers:
      op[w] = "reset" /\ op'[w] = "none" /\ Receipt(w) = NULL =>
        /\ revision' = revision + 1
        /\ live' = {}
        /\ slot' = "none"
        /\ \A m \in Mids \ {mid[w]}: receipts'[m] = receipts[m]
        /\ mid[w] # GEN => receipts'[mid[w]] = body[w]
  ]_vars

\* A correction that lands closes only the claims frozen when it was prepared.
CorrectionPrecision ==
  [][
    \A w \in Writers:
      op[w] = "correct" /\ op'[w] = "none" /\ revision' = revision + 1 =>
        /\ (live \ live') \subseteq Frozen
        /\ (live' \ live) = {}
  ]_vars

=============================================================================
