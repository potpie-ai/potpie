---- MODULE HomeRecovery ----
\* Refines HomeUpgrade's Switch, Fence and Restore for one OLD entry.
\* Run both with and without an original. The other entries are independent
\* until the folder sync and marker write. HomeUpgrade checks the writer,
\* guard and damage cases. Here the files are intact and the locks held.
EXTENDS TLC
CONSTANTS StageSettings, SyncRetry, AtomicMove, StageFence, DetachFence, RestoreLast
VARIABLES pc, disk, original, late
vars == <<pc, disk, original, late>>

Init ==
  /\ original \in {"data", "absent"}
  /\ late \in BOOLEAN
  /\ pc = "restart"
  /\ disk = [marker |-> "old", stores |-> "none", settings |-> "none",
             here |-> original, there |-> "absent", restored |-> FALSE]

Go(next, change) == pc' = next /\ disk' = change

\* find, settle, finish and restore dispatch only on durable state. A
\* process kill loses the program counter, including during a retry.
Restart ==
  /\ pc = "restart"
  /\ Go(CASE disk.marker = "old" -> "convert"
          [] disk.marker = "switched" -> "publish"
          [] disk.marker = "settled" -> "requestRestore"
          [] disk.marker = "restoring" -> "unfence"
          [] disk.marker = "restored" -> "done", disk)

Switch ==
  \/ /\ pc = "convert"
     /\ Go("copy", [disk EXCEPT !.stores = "partial"])
  \/ /\ pc = "copy"
     /\ Go("rename", [disk EXCEPT !.settings = IF StageSettings THEN "staged" ELSE "backup"])
  \/ /\ pc = "rename"
     /\ Go("switch", [disk EXCEPT !.stores = "unused"])
  \/ /\ pc = "switch"
     /\ Go("publish", [disk EXCEPT !.marker = "switched"])

Finish ==
  \* The backup name is visible after rename, even on a retry where the
  \* process died before syncing its parent directory on Unix.
  \/ /\ pc = "publish"
     /\ IF disk.settings = "staged"
           THEN Go("sync", [disk EXCEPT !.settings = "visible"])
           ELSE Go(IF SyncRetry THEN "sync" ELSE "move", disk)
  \/ /\ pc = "sync"
     /\ Go("move", [disk EXCEPT !.settings = "backup"])
  \* Rebasing a relative link in place preserves the same data. Without
  \* atomic rename, a kill before unlink leaves what looks like a new write.
  \/ /\ pc = "move"
     /\ CASE disk.here = "data" ->
               IF disk.there = "data" THEN Go("falseLateWrite", disk)
               ELSE IF AtomicMove THEN Go("build", [disk EXCEPT !.here = "absent", !.there = "data"])
               ELSE Go("unlink", [disk EXCEPT !.there = "data"])
          [] disk.here = "absent" -> Go("build", disk)
          [] disk.here = "fence" -> Go("carry", disk)
          [] disk.here = "partial" -> Go("falseLateWrite", disk)
  \/ /\ pc = "unlink"
     /\ Go("build", [disk EXCEPT !.here = "absent"])
  \/ /\ pc = "build"
     /\ Go("install", IF StageFence THEN disk ELSE [disk EXCEPT !.here = "partial"])
  \/ /\ pc = "install"
     /\ Go("carry", [disk EXCEPT !.here = "fence"])
  \* carry renames stores to stores.stale, then stores.partial to stores.
  \* If only the second rename is pending, finish performs it on restart.
  \/ /\ pc = "carry"
     /\ IF late /\ disk.stores = "unused"
           THEN Go("replace", [disk EXCEPT !.stores = "between"])
           ELSE Go("settle", [disk EXCEPT !.stores = "current"])
  \/ /\ pc = "replace"
     /\ Go("settle", [disk EXCEPT !.stores = "current"])
  \/ /\ pc = "settle"
     /\ Go("requestRestore", [disk EXCEPT !.marker = "settled"])

Restore ==
  \/ /\ pc = "requestRestore"
     /\ Go("unfence", [disk EXCEPT !.marker = "restoring"])
  \/ /\ pc = "unfence"
     /\ IF disk.here = "fence"
           THEN Go("remove", [disk EXCEPT !.here = IF DetachFence /\ disk.there = "absent"
                                                     THEN "absent" ELSE "partial"])
           ELSE Go("putBack", disk)
  \/ /\ pc = "remove"
     /\ Go("putBack", [disk EXCEPT !.here = "absent"])
  \/ /\ pc = "putBack"
     /\ Go("settings", IF disk.there = "data"
                          THEN [disk EXCEPT !.here = "data", !.there = "absent"] ELSE disk)
  \/ /\ pc = "settings"
     /\ IF RestoreLast THEN Go("marker", [disk EXCEPT !.restored = TRUE])
                       ELSE Go("done", [disk EXCEPT !.marker = "restored"])
  \/ /\ pc = "marker"
     /\ Go("done", [disk EXCEPT !.marker = "restored"])

Step == Restart \/ Switch \/ Finish \/ Restore
Crash == pc \notin {"done", "restart"} /\ Go("restart", disk)
Done == pc = "done" /\ UNCHANGED vars
Next == ((Step \/ Crash) /\ UNCHANGED <<original, late>>) \/ Done
Spec == Init /\ [][Next]_vars /\ WF_vars(Step /\ UNCHANGED <<original, late>>)

NoOrphan == (pc = "restart" /\ disk.marker = "old") => disk.settings # "backup"
NoFalseLateWrite == pc # "falseLateWrite"
OriginalKept == (original = "data") = (disk.here = "data" \/ disk.there = "data")
Ready == disk.marker = "settled" =>
  disk.here = "fence" /\ disk.stores = "current" /\ disk.settings = "backup"
WholeOnReturn == disk.marker = "restored" => disk.here = original /\ disk.restored
\* With finitely many crashes, retry eventually finishes both operations.
Recovers == (<>[](pc # "restart")) => <>(pc = "done")
====
