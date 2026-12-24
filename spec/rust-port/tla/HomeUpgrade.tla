---- MODULE HomeUpgrade ----
(***************************************************************************)
(* The upgrade of a home from format 3 or earlier to format 4 (UPG-1 to    *)
(* UPG-8 in core-invariants.md).                                           *)
(*                                                                         *)
(* The new stores are built beside the old ones. Replacing format.json is  *)
(* the one step that switches the home. The upgrade can stop at every      *)
(* step, and the power can fail, which loses what was not synced. A writer *)
(* of an old release that takes no lock can write until its files are      *)
(* gone. A person can ask for the old home back.                           *)
(***************************************************************************)
EXTENDS Integers

CONSTANTS
  MaxOld,       \* how often an old release writes
  MaxNew,       \* how often the new release writes
  MaxStops,     \* how often the upgrade stops halfway
  SyncFirst,    \* whether the new stores are synced before the switch
  Recheck,      \* whether the switch compares the old stores once more
  FenceLast,    \* whether the old stores move away only after the switch
  GuardRestore  \* whether a new write rules out going back

VARIABLES
  format,       \* what format.json says
  old,          \* the number of writes in the old stores
  place,        \* where the old stores are: "home" or "backup"
  new,          \* the new stores: how many old writes they have, -1 for none
  whole,        \* whether the new stores are complete
  synced,       \* whether they outlive a power failure
  added,        \* the writes of the new release in the new stores
  pc,           \* the step of the upgrade
  seen,         \* the old writes that the upgrade read
  stops,
  told,         \* the old writes that the upgrade said it left in the backup
  said,         \* whether that report is on the disk, which ends the upgrade
  accepted      \* ghost: the writes of the new release that it confirmed

vars == <<format, old, place, new, whole, synced, added, pc, seen, stops,
          told, said, accepted>>

TypeOK ==
  /\ format \in {3, 4} /\ old \in 0..MaxOld /\ place \in {"home", "backup"}
  /\ new \in -1..MaxOld /\ whole \in BOOLEAN /\ synced \in BOOLEAN
  /\ added \in 0..MaxNew /\ accepted \in 0..MaxNew
  /\ pc \in {"idle", "copy", "check", "switch", "fence", "tell"}
  /\ seen \in 0..MaxOld /\ stops \in 0..MaxStops /\ told \in 0..MaxOld
  /\ said \in BOOLEAN

Init ==
  /\ format = 3 /\ old = 1 /\ place = "home"
  /\ new = -1 /\ whole = FALSE /\ synced = FALSE /\ added = 0
  /\ pc = "idle" /\ seen = 0 /\ stops = 0 /\ told = 0 /\ said = FALSE
  /\ accepted = 0

\* An old release does not find its files once they have moved.
OldWrite ==
  /\ place = "home" /\ old < MaxOld
  /\ old' = old + 1
  /\ UNCHANGED <<format, place, new, whole, synced, added, pc, seen, stops,
                 told, said, accepted>>

\* What an earlier attempt left is dropped, because the home does not use it.
Begin ==
  /\ pc = "idle" /\ format = 3
  /\ place = "home" \/ ~FenceLast
  /\ pc' = "copy" /\ seen' = old
  /\ new' = -1 /\ whole' = FALSE /\ synced' = FALSE
  /\ UNCHANGED <<format, old, place, added, stops, told, said, accepted>>

Convert ==
  /\ pc = "copy"
  /\ new' = seen
  /\ whole' = TRUE /\ synced' = SyncFirst
  /\ pc' = "check"
  /\ UNCHANGED <<format, old, place, added, seen, stops, told, said, accepted>>

Check ==
  /\ pc = "check"
  /\ pc' = IF Recheck /\ old # seen THEN "idle" ELSE "switch"
  /\ place' = IF ~FenceLast /\ pc' = "switch" THEN "backup" ELSE place
  /\ UNCHANGED <<format, old, new, whole, synced, added, seen, stops, told, said,
                 accepted>>

Switch ==
  /\ pc = "switch"
  /\ format' = 4 /\ pc' = "fence"
  /\ UNCHANGED <<old, place, new, whole, synced, added, seen, stops, told, said,
                 accepted>>

Fence ==
  /\ pc = "fence"
  /\ place' = "backup" /\ pc' = "tell"
  /\ UNCHANGED <<format, old, new, whole, synced, added, seen, stops, told, said,
                 accepted>>

\* Nothing can change the old stores now, so this comparison is the last one.
Tell ==
  /\ pc = "tell"
  /\ told' = IF Recheck THEN old - new ELSE 0
  /\ said' = TRUE /\ pc' = "idle"
  /\ UNCHANGED <<format, old, place, new, whole, synced, added, seen, stops,
                 accepted>>

\* Whoever opens a home in format 4 first finishes what the upgrade left.
Finish ==
  /\ pc = "idle" /\ format = 4 /\ ~said
  /\ pc' = "fence"
  /\ UNCHANGED <<format, old, place, new, whole, synced, added, seen, stops,
                 told, said, accepted>>

NewWrite ==
  /\ format = 4 /\ pc = "idle" /\ said /\ added < MaxNew
  /\ added' = added + 1 /\ accepted' = accepted + 1
  /\ UNCHANGED <<format, old, place, new, whole, synced, pc, seen, stops, told,
                 said>>

\* The files go back first, and format.json last.
Restore ==
  /\ format = 4 /\ pc = "idle" /\ said
  /\ GuardRestore => added = 0
  /\ format' = 3 /\ place' = "home" /\ told' = 0 /\ said' = FALSE
  /\ new' = -1 /\ whole' = FALSE /\ synced' = FALSE /\ added' = 0
  /\ UNCHANGED <<old, pc, seen, stops, accepted>>

\* The process dies. Half a conversion is on the disk.
Stop ==
  /\ pc # "idle" /\ stops < MaxStops
  /\ stops' = stops + 1 /\ pc' = "idle"
  /\ new' = IF pc = "copy" THEN 0 ELSE new
  /\ UNCHANGED <<format, old, place, whole, synced, added, seen, told, said, accepted>>

\* format.json is always synced, and unsynced stores are gone.
PowerFails ==
  /\ stops < MaxStops
  /\ stops' = stops + 1 /\ pc' = "idle"
  /\ whole' = (whole /\ synced)
  /\ UNCHANGED <<format, old, place, new, synced, added, seen, told, said, accepted>>

Next ==
  \/ OldWrite \/ Begin \/ Convert \/ Check \/ Switch \/ Fence \/ Tell
  \/ Finish \/ NewWrite \/ Restore \/ Stop \/ PowerFails

Spec == Init /\ [][Next]_vars
             /\ WF_vars(Finish) /\ WF_vars(Fence) /\ WF_vars(Tell)

\* At every moment format.json names a complete home.
CompleteHome ==
  /\ format = 3 => place = "home"
  /\ format = 4 => whole /\ new >= 0

\* The new release works only on a home whose missing old writes were named.
NothingLostInSilence ==
  (format = 4 /\ said) => place = "backup" /\ old = new + told

NewWritesStay == added = accepted

\* A home that switched ends with its old stores out of reach.
OldGoesAway == (format = 4) ~> (place = "backup" \/ format = 3)
====
