----------------------------- MODULE DurablePlan -----------------------------
(***************************************************************************)
(* The commit of one stored plan, from several callers and across crashes. *)
(*                                                                         *)
(* A plan holds its frozen change and the revision it was made against.    *)
(* The door is one transaction in the graph store. It looks for the        *)
(* receipt of the plan first, then compares the revision, and then writes  *)
(* the change, the new revision and the receipt together. The status of    *)
(* the plan lives in another store, so any caller can stop between the     *)
(* two.                                                                    *)
(*                                                                         *)
(* A caller takes over a started plan at once. It needs no timeout: the    *)
(* door lets the change land once, whoever sends it. The deadline stops    *)
(* only a plan that no caller has started (PLN-4).                         *)
(***************************************************************************)

EXTENDS Integers

CONSTANTS
  Callers,
  MaxRevision,
  NeedsApproval,
  ExpiresStarted,   \* TRUE is a negative control: a started plan can expire
  ReceiptFirst,     \* FALSE is a negative control: the revision decides first
  DoorIsAtomic      \* FALSE is a negative control: compare, then write

Final == {"committed", "conflict", "expired"}

VARIABLES
  status,     \* of the stored plan
  approved,
  late,       \* the deadline has passed
  revision,
  receipt,
  landed,     \* how often the change was written
  pc,
  seen,       \* the status that a caller read, for its compare-and-set
  told        \* what a caller was answered

vars == <<status, approved, late, revision, receipt, landed, pc, seen, told>>

Expected == 0

Init ==
  /\ status = "ready"
  /\ approved = FALSE
  /\ late = FALSE
  /\ revision = Expected
  /\ receipt = FALSE
  /\ landed = 0
  /\ pc = [c \in Callers |-> "idle"]
  /\ seen = [c \in Callers |-> "ready"]
  /\ told = [c \in Callers |-> "nothing"]

Goto(c, label) == pc' = [pc EXCEPT ![c] = label]
Tell(c, what) == Goto(c, "idle") /\ told' = [told EXCEPT ![c] = what]

\* A compare-and-set on the plan. Another caller may have moved it.
Swap(c, to) == status' = IF status = seen[c] THEN to ELSE status

Approve ==
  /\ approved = FALSE
  /\ approved' = TRUE
  /\ UNCHANGED <<status, late, revision, receipt, landed, pc, seen, told>>

Load(c) ==
  /\ pc[c] = "idle"
  /\ seen' = [seen EXCEPT ![c] = status]
  /\ Goto(c, "look")
  /\ UNCHANGED <<status, approved, late, revision, receipt, landed, told>>

Look(c) ==
  /\ pc[c] = "look"
  /\ IF receipt
     THEN Goto(c, "finish") /\ UNCHANGED told
     ELSE IF seen[c] \in Final
     THEN Tell(c, seen[c])
     ELSE Goto(c, "check") /\ UNCHANGED told
  /\ UNCHANGED <<status, approved, late, revision, receipt, landed, seen>>

Check(c) ==
  /\ pc[c] = "check"
  /\ IF late /\ (seen[c] = "ready" \/ ExpiresStarted)
     THEN /\ Swap(c, "expired")
          /\ Tell(c, IF status = seen[c] THEN "expired" ELSE "changed")
          /\ UNCHANGED seen
     ELSE IF seen[c] = "ready" /\ revision # Expected
     THEN /\ Swap(c, "conflict")
          /\ Tell(c, IF status = seen[c] THEN "conflict" ELSE "changed")
          /\ UNCHANGED seen
     ELSE IF NeedsApproval /\ ~approved
     THEN Tell(c, "refused") /\ UNCHANGED <<status, seen>>
     ELSE IF status = seen[c]
     THEN /\ status' = "started"
          /\ seen' = [seen EXCEPT ![c] = "started"]
          /\ Goto(c, "door")
          /\ UNCHANGED told
     ELSE Tell(c, "changed") /\ UNCHANGED <<status, seen>>
  /\ UNCHANGED <<approved, late, revision, receipt, landed>>

Land(c) ==
  /\ revision' = revision + 1
  /\ receipt' = TRUE
  /\ landed' = landed + 1
  /\ Goto(c, "finish")

Door(c) ==
  /\ pc[c] = "door"
  /\ IF ReceiptFirst /\ receipt
     THEN Goto(c, "finish") /\ UNCHANGED <<revision, receipt, landed>>
     ELSE IF revision # Expected
     THEN Goto(c, "conflict") /\ UNCHANGED <<revision, receipt, landed>>
     ELSE IF DoorIsAtomic
     THEN Land(c)
     ELSE Goto(c, "write") /\ UNCHANGED <<revision, receipt, landed>>
  /\ UNCHANGED <<status, approved, late, seen, told>>

Write(c) ==
  /\ pc[c] = "write"
  /\ revision < MaxRevision
  /\ Land(c)
  /\ UNCHANGED <<status, approved, late, seen, told>>

Conflict(c) ==
  /\ pc[c] = "conflict"
  /\ Swap(c, "conflict")
  /\ Tell(c, "conflict")
  /\ UNCHANGED <<approved, late, revision, receipt, landed, seen>>

Finish(c) ==
  /\ pc[c] = "finish"
  /\ Swap(c, "committed")
  /\ Tell(c, "committed")
  /\ UNCHANGED <<approved, late, revision, receipt, landed, seen>>

\* The caller stops, or its answer is lost.
Crash(c) ==
  /\ pc[c] # "idle"
  /\ Goto(c, "idle")
  /\ UNCHANGED <<status, approved, late, revision, receipt, landed, seen, told>>

DeadlinePasses ==
  /\ ~late
  /\ late' = TRUE
  /\ UNCHANGED <<status, approved, revision, receipt, landed, pc, seen, told>>

OtherWrite ==
  /\ revision < MaxRevision
  /\ revision' = revision + 1
  /\ UNCHANGED <<status, approved, late, receipt, landed, pc, seen, told>>

Step(c) ==
  Load(c) \/ Look(c) \/ Check(c) \/ Door(c) \/ Write(c) \/ Conflict(c) \/ Finish(c)

Next ==
  \/ \E c \in Callers: Step(c) \/ Crash(c)
  \/ Approve \/ DeadlinePasses \/ OtherWrite

Spec == Init /\ [][Next]_vars

-----------------------------------------------------------------------------
TypeOK ==
  /\ status \in {"ready", "started"} \cup Final
  /\ revision \in 0..MaxRevision
  /\ landed \in 0..2

\* PLN-3
LandsOnce == landed <= 1

\* PLN-4 and PLN-5: a final failure means that the change is not in the graph,
\* now or later.
FailedMeansAbsent ==
  /\ status \in {"conflict", "expired"} => ~receipt
  /\ \A c \in Callers: told[c] \in {"conflict", "expired"} => ~receipt
FailedStaysAbsent == [][(status \in {"conflict", "expired"} => receipt' = FALSE)]_vars

CommittedMeansLanded ==
  /\ status = "committed" => receipt
  /\ \A c \in Callers: told[c] = "committed" => receipt

\* PLN-2
LandsApproved == landed > 0 /\ NeedsApproval => approved

\* A finished plan never moves again.
FinalIsFinal == [][(status \in Final => status' = status)]_vars
=============================================================================
