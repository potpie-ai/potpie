---- MODULE HomeUpgrade ----
(***************************************************************************)
(* The upgrade of a home from format 3 or earlier to a native format       *)
(* (UPG-1 to UPG-8 and UPG-10 in core-invariants.md), which is 4 here.     *)
(* The step from format 4 to 5 has no writer without a lock, and its       *)
(* folders share one name (UPG-16), which this model does not have.        *)
(*                                                                         *)
(* The new stores are built beside the old ones. Replacing format.json is  *)
(* the one step that switches the home. The upgrade can stop at every      *)
(* step, and the power can fail, which loses what was not synced. A writer *)
(* of an old release that takes no lock can write until its files are      *)
(* gone, and a write that came after the upgrade read the old stores is    *)
(* converted into the new ones before they are used. The old stores are    *)
(* then deleted, unless they have something that the new ones cannot hold. *)
(* In that case a person can ask for the old home back. After the upgrade, *)
(* the home can lose format.json, its catalog of pots, or a file of the    *)
(* backup.                                                                 *)
(*                                                                         *)
(* "only" stands for all that the upgrade looks for before the deletion.   *)
(* The model does not have the rule that finds it, and not a process that  *)
(* still writes to an open file after the last comparison.                 *)
(***************************************************************************)
EXTENDS Integers

CONSTANTS
  MaxOld,       \* how often an old release writes
  MaxNew,       \* how often the new release writes
  MaxStops,     \* how often the upgrade stops halfway
  SyncFirst,    \* whether the new stores are synced before the switch
  Recheck,      \* whether the switch compares the old stores once more
  FenceLast,    \* whether the old stores move away only after the switch
  GuardRestore, \* whether a new write rules out going back
  KeepUsed,     \* whether an upgrade refuses new stores that were in use
  CheckBackup,  \* whether going back needs every file of the backup
  CountStores,  \* whether going back finds writes without the catalog
  CarryLate,    \* whether a late write is converted into the new stores
  Compare,      \* whether the new stores are compared with what was read
  KeepOnly      \* whether a backup stays that has something of its own

VARIABLES
  format,       \* what format.json says
  old,          \* the number of writes in the old stores
  place,        \* where the old stores are: "home", "backup" or "gone"
  only,         \* whether they have something that new stores cannot hold
  deleting,     \* whether format.json says that the backup is on its way out
  new,          \* the new stores: how many old writes they have, -1 for none
  whole,        \* whether the new stores are complete
  synced,       \* whether they outlive a power failure
  added,        \* the writes of the new release in the new stores
  pc,           \* the step of the upgrade
  seen,         \* the old writes that the upgrade read
  stops,
  told,         \* the old writes that the upgrade said it left in the backup
  said,         \* whether the upgrade is over, so that stores can open
  accepted,     \* ghost: the writes of the new release that it confirmed
  lost,         \* whether format.json is gone or older than the stores
  intact,       \* whether the backup is as the upgrade left it
  named         \* whether the catalog names every pot of the new stores

vars == <<format, old, place, new, whole, synced, added, pc, seen, stops,
          told, said, accepted, lost, intact, named, only, deleting>>
files == <<lost, intact, named>>
kept == <<only, deleting>>

TypeOK ==
  /\ format \in {3, 4} /\ old \in 0..MaxOld /\ place \in {"home", "backup", "gone"}
  /\ new \in -1..MaxOld /\ whole \in BOOLEAN /\ synced \in BOOLEAN
  /\ added \in 0..MaxNew /\ accepted \in 0..MaxNew
  /\ pc \in {"idle", "copy", "check", "switch", "fence", "tell", "delete"}
  /\ seen \in 0..MaxOld /\ stops \in 0..MaxStops /\ told \in 0..MaxOld
  /\ said \in BOOLEAN /\ only \in BOOLEAN /\ deleting \in BOOLEAN
  /\ lost \in BOOLEAN /\ intact \in BOOLEAN /\ named \in BOOLEAN

Init ==
  /\ format = 3 /\ old = 1 /\ place = "home"
  /\ new = -1 /\ whole = FALSE /\ synced = FALSE /\ added = 0
  /\ pc = "idle" /\ seen = 0 /\ stops = 0 /\ told = 0 /\ said = FALSE
  /\ accepted = 0
  /\ lost = FALSE /\ intact = TRUE /\ named = TRUE
  /\ only \in BOOLEAN /\ deleting = FALSE

\* An old release does not find its files once they have moved. It can also
\* write what the new stores cannot hold.
OldWrite ==
  /\ place = "home" /\ old < MaxOld
  /\ old' = old + 1 /\ only' \in {only, TRUE}
  /\ UNCHANGED <<deleting, format, place, new, whole, synced, added, pc, seen, stops,
                 told, said, accepted, files>>

\* What an earlier attempt left is dropped, because the home does not use it.
\* A home without format.json looks like an old one.
Begin ==
  /\ pc = "idle"
  /\ \/ format = 3 /\ (place = "home" \/ ~FenceLast)
     \/ lost /\ ~KeepUsed
  /\ pc' = "copy" /\ seen' = old
  /\ new' = -1 /\ whole' = FALSE /\ synced' = FALSE /\ added' = 0
  /\ UNCHANGED <<format, old, place, stops, told, said, accepted, files, kept>>

\* A conversion can go wrong, and only the comparison sees it.
Convert ==
  /\ pc = "copy"
  /\ new' = seen
  /\ whole' \in BOOLEAN /\ synced' = SyncFirst
  /\ pc' = "check"
  /\ UNCHANGED <<format, old, place, added, seen, stops, told, said, accepted, files, kept>>

Check ==
  /\ pc = "check"
  /\ pc' = IF (Recheck /\ old # seen) \/ (Compare /\ ~whole) THEN "idle" ELSE "switch"
  /\ place' = IF ~FenceLast /\ pc' = "switch" THEN "backup" ELSE place
  /\ UNCHANGED <<format, old, new, whole, synced, added, seen, stops, told, said,
                 accepted, files, kept>>

Switch ==
  /\ pc = "switch"
  /\ format' = 4 /\ pc' = "fence"
  /\ UNCHANGED <<old, place, new, whole, synced, added, seen, stops, told, said,
                 accepted, files, kept>>

Fence ==
  /\ pc = "fence"
  /\ place' = "backup" /\ pc' = "tell"
  /\ UNCHANGED <<format, old, new, whole, synced, added, seen, stops, told, said,
                 accepted, files, kept>>

\* Nothing can change the old stores now, so this comparison is the last one.
\* Nobody has used the new stores yet, so a late write is converted into them,
\* and that conversion is compared too. One write to format.json says all this.
Tell ==
  /\ pc = "tell"
  /\ IF CarryLate
       THEN new' = old /\ told' = 0
       ELSE new' = new /\ told' = IF Recheck THEN old - new ELSE 0
  /\ IF new' = new
       THEN whole' = whole
       ELSE \E right \in BOOLEAN : (Compare => right) /\ whole' = right
  /\ deleting' = (told' = 0 /\ (KeepOnly => ~only))
  /\ said' = ~deleting' /\ pc' = IF deleting' THEN "delete" ELSE "idle"
  /\ UNCHANGED <<format, old, place, synced, added, seen, stops, only,
                 accepted, files>>

Delete ==
  /\ pc = "delete"
  /\ place' = "gone" /\ deleting' = FALSE /\ said' = TRUE /\ pc' = "idle"
  /\ UNCHANGED <<format, old, new, whole, synced, added, seen, stops, told,
                 only, accepted, files>>

\* Whoever opens a home in format 4 first finishes what the upgrade left.
Finish ==
  /\ pc = "idle" /\ format = 4 /\ ~said
  /\ pc' = IF deleting THEN "delete" ELSE "fence"
  /\ UNCHANGED <<format, old, place, new, whole, synced, added, seen, stops,
                 told, said, accepted, files, kept>>

NewWrite ==
  /\ format = 4 /\ ~lost /\ pc = "idle" /\ said /\ added < MaxNew
  /\ added' = added + 1 /\ accepted' = accepted + 1
  /\ UNCHANGED <<format, old, place, new, whole, synced, pc, seen, stops, told,
                 said, files, kept>>

\* The files go back first, and format.json last.
Restore ==
  /\ format = 4 /\ place = "backup" /\ ~lost /\ pc = "idle" /\ said
  /\ GuardRestore => (added = 0 \/ (~named /\ ~CountStores))
  /\ CheckBackup => intact
  /\ format' = 3 /\ place' = "home" /\ told' = 0 /\ said' = FALSE
  /\ new' = -1 /\ whole' = FALSE /\ synced' = FALSE /\ added' = 0
  /\ UNCHANGED <<old, pc, seen, stops, accepted, files, kept>>

\* Something outside of Potpie takes a file away, and a person can put it back.
Damage ==
  /\ format = 4 /\ pc = "idle" /\ said
  /\ \/ lost' = ~lost /\ UNCHANGED <<intact, named>>
     \/ intact' = ~intact /\ UNCHANGED <<lost, named>>
     \/ named' = ~named /\ UNCHANGED <<lost, intact>>
  /\ UNCHANGED <<format, old, place, new, whole, synced, added, pc, seen, stops,
                 told, said, accepted, kept>>

\* The process dies. Half a conversion is on the disk.
Stop ==
  /\ pc # "idle" /\ stops < MaxStops
  /\ stops' = stops + 1 /\ pc' = "idle"
  /\ new' = IF pc = "copy" THEN 0 ELSE new
  /\ UNCHANGED <<format, old, place, whole, synced, added, seen, told, said, accepted, files, kept>>

\* format.json is always synced, and unsynced stores are gone.
PowerFails ==
  /\ stops < MaxStops
  /\ stops' = stops + 1 /\ pc' = "idle"
  /\ whole' = (whole /\ synced)
  /\ UNCHANGED <<format, old, place, new, synced, added, seen, told, said, accepted, files, kept>>

Next ==
  \/ OldWrite \/ Begin \/ Convert \/ Check \/ Switch \/ Fence \/ Tell
  \/ Delete \/ Finish \/ NewWrite \/ Restore \/ Damage \/ Stop \/ PowerFails

Spec == Init /\ [][Next]_vars
             /\ WF_vars(Finish) /\ WF_vars(Fence) /\ WF_vars(Tell)
             /\ WF_vars(Delete)

\* At every moment format.json names a complete home.
CompleteHome ==
  /\ format = 3 => place = "home" /\ intact
  /\ format = 4 => whole /\ new >= 0

\* The new release works only on a home whose missing old writes were named.
NothingLostInSilence ==
  (format = 4 /\ said) => place \in {"backup", "gone"} /\ old = new + told

\* The new stores have every write of the old ones before they are used.
NothingOnlyInBackup == (format = 4 /\ said) => new = old

\* The old stores are deleted only when the new ones have all that they had.
DeletedIsKept ==
  (deleting \/ place = "gone") => format = 4 /\ whole /\ new = old /\ ~only

NewWritesStay == added = accepted

\* A home that switched ends with its old stores out of reach.
OldGoesAway == (format = 4) ~> (place # "home" \/ format = 3)
====
