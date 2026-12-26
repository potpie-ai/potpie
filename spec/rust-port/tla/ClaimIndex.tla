---- MODULE ClaimIndex ----
(***************************************************************************)
(* The claims of a pot are in LMDB and their vectors are in files that     *)
(* share no transaction with it. This module checks how several processes  *)
(* keep the two together (IDX-1 to IDX-6 in core-invariants.md).           *)
(*                                                                         *)
(* A commit marks each claim whose text it changed as pending, in its own  *)
(* transaction. A drain embeds pending texts without a lock. It then locks *)
(* the files, looks again whether the text is the same, writes and syncs   *)
(* the vector, and clears the mark if the text is still the same. A search *)
(* measures only claims that are not pending.                              *)
(*                                                                         *)
(* Searches share the files, and could keep a drain waiting forever. Each  *)
(* one therefore passes a turnstile first, which a waiting drain holds.    *)
(*                                                                         *)
(* One claim is enough, because each claim has a mark and a slot of its    *)
(* own. A process has one thread that drains and one that searches.        *)
(***************************************************************************)
EXTENDS Naturals

CONSTANTS
  Procs,
  MaxText,    \* the texts that the claim gets, one after the other
  MaxDeaths,  \* how often a process dies or the power fails
  Atomic,     \* whether the mark is set in the transaction of the commit
  Recheck,    \* whether a drain looks at the text again under the lock
  Compare,    \* whether the mark is cleared only for the text that was embedded
  Sync,       \* whether the files are synced before the mark is cleared
  Remap,      \* whether a process reads the slots again after another's write
  Nested,     \* whether a search waits for the files inside its LMDB read
  Turnstile   \* whether a waiting drain holds back new searches

VARIABLES
  text,       \* the committed text of the claim
  pending,    \* the mark in LMDB
  cache,      \* the text whose vector the files hold, as processes see them
  disk,       \* the same, as it is after a power failure
  owner,      \* the process that holds the files exclusively
  turn,       \* the process whose drain holds the turnstile
  drain,      \* process -> step of its drain
  got,        \* process -> the text that its drain embedded
  search,     \* process -> step of its search
  mapped,     \* process -> whether its slot table is the one in the files
  owed,       \* processes that committed and did not set the mark yet
  deaths

vars == <<text, pending, cache, disk, owner, turn, drain, got, search, mapped, owed, deaths>>

Nobody == "nobody"
InFiles == {"files", "gate+files"}
InGate == {"gate", "gate+files"}

Init ==
  /\ text = 0
  /\ pending = FALSE
  /\ cache = 0
  /\ disk = 0
  /\ owner = Nobody
  /\ turn = Nobody
  /\ drain = [p \in Procs |-> "idle"]
  /\ got = [p \in Procs |-> 0]
  /\ search = [p \in Procs |-> "idle"]
  /\ mapped = [p \in Procs |-> TRUE]
  /\ owed = {}
  /\ deaths = 0

\* --- commit ---

Commit(p) ==
  /\ text < MaxText
  /\ p \notin owed
  /\ text' = text + 1
  /\ IF Atomic
       THEN pending' = TRUE /\ UNCHANGED owed
       ELSE owed' = owed \cup {p} /\ UNCHANGED pending
  /\ UNCHANGED <<turn, cache, disk, owner, drain, got, search, mapped, deaths>>

MarkLate(p) ==
  /\ p \in owed
  /\ pending' = TRUE
  /\ owed' = owed \ {p}
  /\ UNCHANGED <<turn, text, cache, disk, owner, drain, got, search, mapped, deaths>>

\* --- drain ---

Embed(p) ==
  /\ drain[p] = "idle"
  /\ pending
  /\ got' = [got EXCEPT ![p] = text]
  /\ drain' = [drain EXCEPT ![p] = "embedded"]
  /\ UNCHANGED <<turn, text, pending, cache, disk, owner, search, mapped, owed, deaths>>

Wait(p) ==
  /\ drain[p] = "embedded"
  /\ turn = Nobody
  /\ turn' = IF Turnstile THEN p ELSE Nobody
  /\ drain' = [drain EXCEPT ![p] = "waiting"]
  /\ UNCHANGED <<text, pending, cache, disk, owner, got, search, mapped, owed, deaths>>

Lock(p) ==
  /\ drain[p] = "waiting"
  /\ owner = Nobody
  /\ \A q \in Procs : search[q] \notin InFiles
  /\ turn' = Nobody
  /\ IF Recheck /\ (~pending \/ text # got[p])
       THEN /\ drain' = [drain EXCEPT ![p] = "idle"]
            /\ UNCHANGED <<owner, mapped>>
       ELSE /\ drain' = [drain EXCEPT ![p] = "locked"]
            /\ owner' = p
            /\ mapped' = [mapped EXCEPT ![p] = Remap \/ @]
  /\ UNCHANGED <<text, pending, cache, disk, got, search, owed, deaths>>

Put(p) ==
  /\ drain[p] = "locked"
  /\ cache' = got[p]
  /\ mapped' = [q \in Procs |-> q = p /\ mapped[p]]
  /\ drain' = [drain EXCEPT ![p] = "put"]
  /\ UNCHANGED <<turn, text, pending, disk, owner, got, search, owed, deaths>>

SyncFiles(p) ==
  /\ drain[p] = "put"
  /\ disk' = IF Sync THEN cache ELSE disk
  /\ drain' = [drain EXCEPT ![p] = "synced"]
  /\ UNCHANGED <<turn, text, pending, cache, owner, got, search, mapped, owed, deaths>>

\* The write may have to grow the map of LMDB. It then waits until no thread of
\* its process reads.
Clear(p) ==
  /\ drain[p] = "synced"
  /\ search[p] \notin InGate
  /\ pending' = IF Compare /\ text # got[p] THEN pending ELSE FALSE
  /\ owner' = Nobody
  /\ drain' = [drain EXCEPT ![p] = "idle"]
  /\ UNCHANGED <<turn, text, cache, disk, got, search, mapped, owed, deaths>>

\* --- search: candidates from LMDB, then their vectors ---

Candidates(p) ==
  /\ search[p] = "idle"
  /\ search' = [search EXCEPT ![p] = IF Nested THEN "gate" ELSE "chosen"]
  /\ UNCHANGED <<turn, text, pending, cache, disk, owner, drain, got, mapped, owed, deaths>>

Measure(p) ==
  /\ search[p] \in {"gate", "chosen"}
  /\ owner = Nobody
  /\ turn = Nobody
  /\ search' = [search EXCEPT ![p] = IF @ = "gate" THEN "gate+files" ELSE "files"]
  /\ mapped' = [mapped EXCEPT ![p] = Remap \/ @]
  /\ UNCHANGED <<turn, text, pending, cache, disk, owner, drain, got, owed, deaths>>

Answer(p) ==
  /\ search[p] \in InFiles
  /\ search' = [search EXCEPT ![p] = "idle"]
  /\ UNCHANGED <<turn, text, pending, cache, disk, owner, drain, got, mapped, owed, deaths>>

\* --- failures ---

\* The system releases the locks of a dead process. The next one opens the files.
Die(p) ==
  /\ deaths < MaxDeaths
  /\ deaths' = deaths + 1
  /\ owner' = IF owner = p THEN Nobody ELSE owner
  /\ turn' = IF turn = p THEN Nobody ELSE turn
  /\ drain' = [drain EXCEPT ![p] = "idle"]
  /\ search' = [search EXCEPT ![p] = "idle"]
  /\ mapped' = [mapped EXCEPT ![p] = TRUE]
  /\ owed' = owed \ {p}
  /\ UNCHANGED <<text, pending, cache, disk, got>>

\* Files that were not synced may or may not have reached the disk.
PowerFails ==
  /\ deaths < MaxDeaths
  /\ deaths' = deaths + 1
  /\ \E left \in {cache, disk} : cache' = left /\ disk' = left
  /\ owner' = Nobody
  /\ turn' = Nobody
  /\ drain' = [p \in Procs |-> "idle"]
  /\ search' = [p \in Procs |-> "idle"]
  /\ mapped' = [p \in Procs |-> TRUE]
  /\ owed' = {}
  /\ UNCHANGED <<text, pending, got>>

Drains(p) == Embed(p) \/ Put(p) \/ SyncFiles(p) \/ Clear(p)
Searches(p) == Measure(p) \/ Answer(p)

Next ==
  \/ \E p \in Procs :
       \/ Commit(p) \/ MarkLate(p)
       \/ Drains(p) \/ Wait(p) \/ Lock(p)
       \/ Candidates(p) \/ Searches(p)
       \/ Die(p)
  \/ PowerFails

\* The turnstile is free again and again, but not all the time.
Spec ==
  /\ Init
  /\ [][Next]_vars
  /\ \A p \in Procs :
       WF_vars(Drains(p)) /\ SF_vars(Wait(p)) /\ WF_vars(Lock(p)) /\ SF_vars(Searches(p))

\* A claim that is not pending has the vector of its text, also after a crash.
MeasuredIsCurrent == ~pending => cache = text
MeasuredIsDurable == ~pending => disk = text

\* Nobody reads or writes the files through an old slot table.
SlotsAreCurrent ==
  \A p \in Procs :
    (search[p] \in InFiles \/ drain[p] \in {"locked", "put", "synced"}) => mapped[p]

\* A drain that waits for the readers of its process never holds the files that
\* one of them waits for.
NoCircularWait ==
  \A p \in Procs : ~(drain[p] = "synced" /\ search[p] = "gate")

FilesHaveOneWriter ==
  owner # Nobody => \A p \in Procs : search[p] \notin InFiles

TypeOK ==
  /\ text \in 0..MaxText
  /\ cache \in 0..MaxText
  /\ disk \in 0..MaxText
  /\ owner \in Procs \cup {Nobody}
  /\ turn \in Procs \cup {Nobody}

\* Every changed claim gets its vector in the end.
DrainFinishes == pending ~> ~pending
====
