------------------------- MODULE OperationCoordinator -------------------------
(***************************************************************************)
(* Phase 0 Rust-port specification for potpie-runtime OperationCoordinator *)
(* and graceful daemon shutdown drain.                                     *)
(*                                                                         *)
(* Operations acquire read/write locks on one or two ConflictKeys in strict*)
(* total order:                                                            *)
(*   Key 1 = Context(pot)                                                  *)
(*   Key 2 = Resource(export/index)                                        *)
(*   Key 3 = Daemon(lifecycle)                                             *)
(*                                                                         *)
(* Models FIFO-fair RwLocks (matching tokio::sync::RwLock in Rust, which   *)
(* prevents both writer starvation and reader starvation), multi-key       *)
(* ordered acquisition (preventing deadlock), and shutdown drain (blocking *)
(* new entries and closing only when active = 0).                          *)
(***************************************************************************)

EXTENDS Integers, FiniteSets, Sequences

CONSTANTS
  Workers,        \* e.g. {"w1", "w2", "w3"}
  EnforceOrder    \* FALSE allows inverted lock acquisition to prove deadlock check

\* Conflict keys ordered 1 < 2:
\*   1 = Context(pot)
\*   2 = Resource(snapshot_or_index)
Keys == {1, 2}

\* Operation kinds matching SafetyClass in potpie/runtime/operations.py:
\*   "read"        : Shared(1)
\*   "write"       : Exclusive(1)
\*   "res_export"  : Shared(1) then Exclusive(2)
\*   "res_mutate"  : Exclusive(1) then Exclusive(2)
OpKinds == {"read", "write", "res_export", "res_mutate"}

VARIABLES
  readers,        \* [Keys -> SUBSET Workers]
  writer,         \* [Keys -> Workers \cup {"none"}]
  queue,          \* [Keys -> Seq(Workers)] FIFO fairness queue per lock
  op,             \* [Workers -> OpKinds \cup {"none"}]
  stage,          \* [Workers -> {"idle", "want1", "want2", "running", "rel2", "rel1"}]
  shuttingDown,   \* BOOLEAN
  closed          \* BOOLEAN

vars == <<readers, writer, queue, op, stage, shuttingDown, closed>>

ActiveWorkers == {w \in Workers : stage[w] # "idle"}

Init ==
  /\ readers = [k \in Keys |-> {}]
  /\ writer = [k \in Keys |-> "none"]
  /\ queue = [k \in Keys |-> <<>>]
  /\ op = [w \in Workers |-> "none"]
  /\ stage = [w \in Workers |-> "idle"]
  /\ shuttingDown = FALSE
  /\ closed = FALSE

FirstKey(kind) ==
  IF ~EnforceOrder /\ kind = "res_mutate" THEN 2 ELSE 1

SecondKey(kind) ==
  IF kind \in {"res_export", "res_mutate"}
  THEN (IF ~EnforceOrder /\ kind = "res_mutate" THEN 1 ELSE 2)
  ELSE 0

FirstMode(kind) ==
  IF kind \in {"read", "res_export"} THEN "read" ELSE "write"

\* Admit a new operation only while daemon is not shutting down, enqueueing
\* the worker at the tail of its first lock's FIFO queue.
StartOp(w, kind) ==
  /\ ~shuttingDown
  /\ ~closed
  /\ stage[w] = "idle"
  /\ op' = [op EXCEPT ![w] = kind]
  /\ stage' = [stage EXCEPT ![w] = "want1"]
  /\ LET k == FirstKey(kind) IN
     queue' = [queue EXCEPT ![k] = Append(@, w)]
  /\ UNCHANGED <<readers, writer, shuttingDown, closed>>

\* Only the head of the FIFO queue can acquire the lock next (matching
\* tokio::sync::RwLock fairness).
AcquireFirst(w) ==
  /\ stage[w] = "want1"
  /\ LET k == FirstKey(op[w])
         m == FirstMode(op[w])
         k2 == SecondKey(op[w])
         nextStage == IF k2 = 0 THEN "running" ELSE "want2"
     IN
     /\ Len(queue[k]) > 0
     /\ Head(queue[k]) = w
     /\ IF m = "read"
        THEN /\ writer[k] = "none"
             /\ readers' = [readers EXCEPT ![k] = @ \cup {w}]
             /\ stage' = [stage EXCEPT ![w] = nextStage]
             /\ queue' = IF nextStage = "want2"
                         THEN [queue EXCEPT ![k] = Tail(@), ![k2] = Append(@, w)]
                         ELSE [queue EXCEPT ![k] = Tail(@)]
             /\ UNCHANGED <<writer, op, shuttingDown, closed>>
        ELSE /\ writer[k] = "none"
             /\ readers[k] = {}
             /\ writer' = [writer EXCEPT ![k] = w]
             /\ stage' = [stage EXCEPT ![w] = nextStage]
             /\ queue' = IF nextStage = "want2"
                         THEN [queue EXCEPT ![k] = Tail(@), ![k2] = Append(@, w)]
                         ELSE [queue EXCEPT ![k] = Tail(@)]
             /\ UNCHANGED <<readers, op, shuttingDown, closed>>

AcquireSecond(w) ==
  /\ stage[w] = "want2"
  /\ LET k == SecondKey(op[w]) IN
     /\ Len(queue[k]) > 0
     /\ Head(queue[k]) = w
     /\ writer[k] = "none"
     /\ readers[k] = {}
     /\ writer' = [writer EXCEPT ![k] = w]
     /\ queue' = [queue EXCEPT ![k] = Tail(@)]
     /\ stage' = [stage EXCEPT ![w] = "running"]
     /\ UNCHANGED <<readers, op, shuttingDown, closed>>

FinishWork(w) ==
  /\ stage[w] = "running"
  /\ stage' = [stage EXCEPT ![w] = IF SecondKey(op[w]) = 0 THEN "rel1" ELSE "rel2"]
  /\ UNCHANGED <<readers, writer, queue, op, shuttingDown, closed>>

ReleaseSecond(w) ==
  /\ stage[w] = "rel2"
  /\ LET k == SecondKey(op[w]) IN
     /\ writer' = [writer EXCEPT ![k] = "none"]
     /\ stage' = [stage EXCEPT ![w] = "rel1"]
     /\ UNCHANGED <<readers, queue, op, shuttingDown, closed>>

ReleaseFirst(w) ==
  /\ stage[w] = "rel1"
  /\ LET k == FirstKey(op[w])
         m == FirstMode(op[w])
     IN
     /\ IF m = "read"
        THEN /\ readers' = [readers EXCEPT ![k] = @ \ {w}]
             /\ UNCHANGED writer
        ELSE /\ writer' = [writer EXCEPT ![k] = "none"]
             /\ UNCHANGED readers
     /\ stage' = [stage EXCEPT ![w] = "idle"]
     /\ op' = [op EXCEPT ![w] = "none"]
     /\ UNCHANGED <<queue, shuttingDown, closed>>

BeginShutdown ==
  /\ ~shuttingDown
  /\ shuttingDown' = TRUE
  /\ UNCHANGED <<readers, writer, queue, op, stage, closed>>

CloseStores ==
  /\ shuttingDown
  /\ ~closed
  /\ ActiveWorkers = {}
  /\ closed' = TRUE
  /\ UNCHANGED <<readers, writer, queue, op, stage, shuttingDown>>

Next ==
  \/ \E w \in Workers:
       \/ \E kind \in OpKinds: StartOp(w, kind)
       \/ AcquireFirst(w)
       \/ AcquireSecond(w)
       \/ FinishWork(w)
       \/ ReleaseSecond(w)
       \/ ReleaseFirst(w)
  \/ BeginShutdown
  \/ CloseStores

FairSpec ==
  /\ Init
  /\ [][Next]_vars
  /\ \A w \in Workers:
       /\ WF_vars(AcquireFirst(w))
       /\ WF_vars(AcquireSecond(w))
       /\ WF_vars(FinishWork(w))
       /\ WF_vars(ReleaseSecond(w))
       /\ WF_vars(ReleaseFirst(w))
  /\ WF_vars(CloseStores)

-----------------------------------------------------------------------------
TypeOK ==
  /\ readers \in [Keys -> SUBSET Workers]
  /\ writer \in [Keys -> Workers \cup {"none"}]
  /\ \A k \in Keys: Len(queue[k]) <= Cardinality(Workers)
  /\ op \in [Workers -> OpKinds \cup {"none"}]
  /\ stage \in [Workers -> {"idle", "want1", "want2", "running", "rel2", "rel1"}]
  /\ shuttingDown \in BOOLEAN
  /\ closed \in BOOLEAN

\* Never a writer alongside readers on the same ConflictKey.
MutualExclusion ==
  \A k \in Keys: writer[k] # "none" => readers[k] = {}

\* No worker may hold both locks illegally or remain active once stores close.
CloseOnlyWhenEmpty ==
  closed => (ActiveWorkers = {} /\ \A k \in Keys: readers[k] = {} /\ writer[k] = "none")

\* Once shutdown starts, no idle worker enters a new operation.
DrainBlocksNewEntries ==
  [][shuttingDown => \A w \in Workers: stage[w] = "idle" => stage'[w] = "idle"]_vars

\* Liveness: every admitted operation eventually completes and returns to idle
\* (this simultaneously proves deadlock-freedom and writer starvation freedom).
AllOpsTerminate ==
  \A w \in Workers: (stage[w] # "idle") ~> (stage[w] = "idle")

\* Liveness: once shutdown begins, stores eventually close cleanly.
ShutdownCompletes ==
  shuttingDown ~> closed

=============================================================================
