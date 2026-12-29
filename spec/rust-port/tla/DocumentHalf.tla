---- MODULE DocumentHalf ----
(***************************************************************************)
(* The texts of a document and the graph are in two stores that share no   *)
(* transaction. This module checks how one call changes both               *)
(* (DOC-7 and DOC-8 in core-invariants.md).                                *)
(*                                                                         *)
(* An import stores the texts first and then writes the graph. A delete, a *)
(* reset and a snapshot import write the graph first. The caller can stop  *)
(* between the two halves. A reset and a snapshot import have a mutation   *)
(* ID: any later call with it finds the revision at which the graph half   *)
(* landed, and does the other half then. Calls on one pot exclude each     *)
(* other, but a caller that stops holds nothing.                           *)
(*                                                                         *)
(* One document is enough, because the calls touch each document alone.    *)
(***************************************************************************)
EXTENDS Naturals

CONSTANTS
  MaxRev,     \* the graph revisions that are explored
  Resets,     \* mutation IDs of resets
  Snapshots,  \* mutation IDs of snapshot imports, which carry the document
  Compare,    \* "before", "upto" or "none": which documents a half acts on
  StampAlways \* whether a half stamps texts that it finds as it wants them

VARIABLES
  rev,        \* the revision of the graph
  live,       \* whether the texts are there
  stamp,      \* the graph revision at which the texts were last changed
  receipt,    \* mutation ID -> revision of its graph half, 0 if not landed
  busy,       \* the call between its two halves
  since,      \* ghost: the landed mutation IDs that came before the last change
  settled,    \* ghost: the mutation IDs whose both halves are done
  wrong       \* ghost: a late half undid a newer change

vars == <<rev, live, stamp, receipt, busy, since, settled, wrong>>

Ids == Resets \cup Snapshots
Idle == [kind |-> "idle", id |-> 0]
Landed == {m \in Ids : receipt[m] > 0}

Init ==
  /\ rev = 1
  /\ live = FALSE
  /\ stamp = 0
  /\ receipt = [m \in Ids |-> 0]
  /\ busy = Idle
  /\ since = {}
  /\ settled = {}
  /\ wrong = FALSE

Bump == rev < MaxRev /\ rev' = rev + 1

\* --- import: texts, then graph ---

ImportTexts ==
  /\ busy = Idle
  /\ rev < MaxRev
  /\ live' = TRUE
  /\ stamp' = rev
  /\ since' = Landed
  /\ busy' = [kind |-> "import", id |-> 0]
  /\ UNCHANGED <<rev, receipt, settled, wrong>>

ImportGraph ==
  /\ busy.kind = "import"
  /\ Bump
  /\ busy' = Idle
  /\ UNCHANGED <<live, stamp, receipt, since, settled, wrong>>

\* --- delete: graph, then texts ---

DeleteGraph ==
  /\ busy = Idle
  /\ live
  /\ Bump
  /\ busy' = [kind |-> "delete", id |-> 0]
  /\ UNCHANGED <<live, stamp, receipt, since, settled, wrong>>

DeleteTexts ==
  /\ busy.kind = "delete"
  /\ live' = FALSE
  /\ stamp' = rev
  /\ since' = Landed
  /\ busy' = Idle
  /\ UNCHANGED <<rev, receipt, settled, wrong>>

\* --- reset and snapshot import: graph, then texts, also by a later call ---

Land(m) ==
  /\ busy = Idle
  /\ receipt[m] = 0
  /\ Bump
  /\ receipt' = [receipt EXCEPT ![m] = rev + 1]
  /\ busy' = [kind |-> "half", id |-> m]
  /\ UNCHANGED <<live, stamp, since, settled, wrong>>

Replay(m) ==
  /\ busy = Idle
  /\ receipt[m] > 0
  /\ busy' = [kind |-> "half", id |-> m]
  /\ UNCHANGED <<rev, live, stamp, receipt, since, settled, wrong>>

ActsOn(m) ==
  CASE Compare = "before" -> stamp < receipt[m]
    [] Compare = "upto"   -> stamp <= receipt[m]
    [] OTHER              -> TRUE

\* The stamp moves also if the texts are already as the call wants them. With
\* StampAlways = FALSE, an older call could undo them later.
Finish(m) ==
  /\ busy = [kind |-> "half", id |-> m]
  /\ IF ActsOn(m) /\ (StampAlways \/ live = (m \in Resets))
       THEN /\ live' = (m \in Snapshots)
            /\ stamp' = receipt[m]
            /\ since' = {n \in Landed : receipt[n] <= receipt[m]}
            /\ wrong' = (wrong \/ (m \in since /\ live = (m \in Resets)))
       ELSE UNCHANGED <<live, stamp, since, wrong>>
  /\ settled' = settled \cup {m}
  /\ busy' = Idle
  /\ UNCHANGED <<rev, receipt>>

Crash ==
  /\ busy # Idle
  /\ busy' = Idle
  /\ UNCHANGED <<rev, live, stamp, receipt, since, settled, wrong>>

Next ==
  \/ ImportTexts \/ ImportGraph
  \/ DeleteGraph \/ DeleteTexts
  \/ \E m \in Ids : Land(m) \/ Replay(m) \/ Finish(m)
  \/ Crash

Spec == Init /\ [][Next]_vars

\* A late half never removes texts that were imported after its graph half, and
\* never brings back texts that were deleted after it.
NewerChangeStays == ~wrong

\* Once a call is done, the texts are as it left them until something newer
\* changes them. "Newer" is a stamp that is not below its receipt.
DoneIsDone ==
  \A m \in settled :
    \/ live = (m \in Snapshots)
    \/ stamp > receipt[m]
    \/ stamp = receipt[m] /\ m \in since

TypeOK ==
  /\ rev \in 1..MaxRev
  /\ stamp \in 0..MaxRev
  /\ receipt \in [Ids -> 0..MaxRev]

NeverSettledBoth == settled \cap Snapshots = {} \/ settled \cap Resets = {}
====
