------------------------- MODULE OperationCoordinator -------------------------
\* crates/potpie-engine/src/coordinator.rs. Start with a ready coordinator.
\* StartOp, BeginShutdown and ReturnPermit each run under the same gate.
\* A worker may lose its acquire future at any await, including lock_for.
\* This is not the caller dropping ScopedPot::call: the spawned turn in
\* engine.rs still owns that acquisition and runs to completion.

EXTENDS Integers, FiniteSets, Sequences

CONSTANTS
  Workers,
  EnforceOrder,    \* FALSE: a two-key writer takes the resource first
  ReturnOnCancel   \* FALSE: only completed acquisitions return the count

\* Two ConflictKeys after deduplication, Context < Resource. The first
\* three kinds come from conflict_requirements; acquire also accepts a
\* caller-supplied pair of writes. The second lock is always exclusive.
Keys == {1, 2}
OpKinds == {"read", "write", "res_export", "res_mutate"}
Pair(kind) == kind \in {"res_export", "res_mutate"}
First(kind) == IF ~EnforceOrder /\ kind = "res_mutate" THEN 2 ELSE 1
Second(kind) == IF First(kind) = 1 THEN 2 ELSE 1

VARIABLES readers, writers, queue, op, stage, inFlight, lifecycle
vars == <<readers, writers, queue, op, stage, inFlight, lifecycle>>
locks == <<readers, writers>>
gate == <<inFlight, lifecycle>>

Init ==
  /\ readers = [k \in Keys |-> {}]
  /\ writers = [k \in Keys |-> {}]
  /\ queue = [k \in Keys |-> <<>>]
  /\ op = [w \in Workers |-> "none"]
  /\ stage = [w \in Workers |-> "idle"]
  /\ inFlight = 0
  /\ lifecycle = "ready"

Held(w) == {k \in Keys : w \in readers[k] \cup writers[k]}
Active == {w \in Workers : stage[w] \notin {"idle", "gone"}}
NextKey(w) == IF stage[w] \in {"lookup1", "want1"} THEN First(op[w]) ELSE Second(op[w])
Goto(w, s) == stage' = [stage EXCEPT ![w] = s]

\* Admission counts even an acquisition that hasn't queued yet.
StartOp(w, kind) ==
  /\ lifecycle = "ready"
  /\ stage[w] = "idle"
  /\ inFlight' = inFlight + 1
  /\ op' = [op EXCEPT ![w] = kind]
  /\ Goto(w, "lookup1")
  /\ UNCHANGED <<locks, queue, lifecycle>>

\* The map mutex is never held over a lock wait. A lookup may delay
\* arrival at either FIFO, so admission order need not be queue order.
Enqueue(w) ==
  /\ stage[w] \in {"lookup1", "lookup2"}
  /\ queue' = [queue EXCEPT ![NextKey(w)] = Append(@, w)]
  /\ Goto(w, IF stage[w] = "lookup1" THEN "want1" ELSE "want2")
  /\ UNCHANGED <<locks, op, gate>>

Acquire(w) ==
  /\ stage[w] \in {"want1", "want2"}
  /\ LET k == NextKey(w)
         first == stage[w] = "want1"
     IN /\ queue[k] # <<>>
        /\ Head(queue[k]) = w
        /\ writers[k] = {}
        /\ IF first /\ op[w] \in {"read", "res_export"}
           THEN /\ readers' = [readers EXCEPT ![k] = @ \cup {w}]
                /\ UNCHANGED writers
           ELSE /\ readers[k] = {}
                /\ writers' = [writers EXCEPT ![k] = @ \cup {w}]
                /\ UNCHANGED readers
        /\ queue' = [queue EXCEPT ![k] = Tail(@)]
        /\ Goto(w, IF first /\ Pair(op[w]) THEN "lookup2" ELSE "running")
  /\ UNCHANGED <<op, gate>>

\* Dropping a pending Tokio lock future unlinks just that waiter. Its
\* permit still owns any earlier lock until the guard itself drops.
Abandon(w) ==
  /\ stage[w] \in {"lookup1", "lookup2", "want1", "want2"}
  /\ queue' = [queue EXCEPT ![NextKey(w)] = SelectSeq(@, LAMBDA v : v # w)]
  /\ Goto(w, "abandoned")
  /\ op' = [op EXCEPT ![w] = "none"]
  /\ UNCHANGED <<locks, gate>>

FinishWork(w) ==
  /\ stage[w] = "running"
  /\ Goto(w, "dropping")
  /\ op' = [op EXCEPT ![w] = "none"]
  /\ UNCHANGED <<locks, queue, gate>>

\* OperationPermit::drop clears the Vec before returning the count. Do
\* not assume the guards release together or in any particular order.
Release(w) ==
  /\ stage[w] \in {"dropping", "abandoned"}
  /\ \E k \in Held(w):
       /\ readers' = [readers EXCEPT ![k] = @ \ {w}]
       /\ writers' = [writers EXCEPT ![k] = @ \ {w}]
  /\ UNCHANGED <<queue, stage, op, gate>>

ReturnPermit(w) ==
  /\ stage[w] \in {"dropping", "abandoned"}
  /\ Held(w) = {}
  /\ IF stage[w] = "abandoned" /\ ~ReturnOnCancel
     THEN /\ Goto(w, "gone")  \* bound the broken version to one leak per worker
          /\ UNCHANGED inFlight
     ELSE /\ Goto(w, "idle")
          /\ inFlight' = inFlight - 1
  /\ UNCHANGED <<locks, queue, op, lifecycle>>

BeginShutdown ==
  /\ lifecycle = "ready"
  /\ lifecycle' = IF inFlight = 0 THEN "stopped" ELSE "draining"
  /\ UNCHANGED <<locks, queue, op, stage, inFlight>>

\* The drain creates its Notified future before checking the count. Assume
\* notify_waiters wakes it on the last drop; no Tokio internals modeled.
CloseStores ==
  /\ lifecycle = "draining"
  /\ inFlight = 0
  /\ lifecycle' = "stopped"
  /\ UNCHANGED <<locks, queue, op, stage, inFlight>>

Progress(w) == Enqueue(w) \/ Acquire(w) \/ FinishWork(w) \/ Release(w) \/ ReturnPermit(w)

Next ==
  \/ \E w \in Workers:
       \/ \E kind \in OpKinds: StartOp(w, kind)
       \/ Progress(w)
       \/ Abandon(w)
  \/ BeginShutdown
  \/ CloseStores
  \/ lifecycle = "stopped" /\ UNCHANGED vars

\* A continuously enabled worker gets polled, and work eventually ends.
\* Never require cancellation: that would hide a circular wait.
FairSpec ==
  /\ Init
  /\ [][Next]_vars
  /\ \A w \in Workers: WF_vars(Progress(w))
  /\ WF_vars(CloseStores)

-----------------------------------------------------------------------------
TypeOK ==
  /\ readers \in [Keys -> SUBSET Workers]
  /\ writers \in [Keys -> SUBSET Workers]
  /\ op \in [Workers -> OpKinds \cup {"none"}]
  /\ stage \in [Workers -> {"idle", "lookup1", "want1", "lookup2", "want2",
                          "running", "abandoned", "dropping", "gone"}]
  /\ inFlight \in 0..Cardinality(Workers)
  /\ lifecycle \in {"ready", "draining", "stopped"}

PermitAccounting == inFlight = Cardinality(Active)

QueuesMatchWaiters ==
  \A k \in Keys:
    LET waiting == {w \in Workers : stage[w] \in {"want1", "want2"} /\ NextKey(w) = k}
    IN /\ Len(queue[k]) = Cardinality(waiting)
       /\ {queue[k][i] : i \in DOMAIN queue[k]} = waiting

MutualExclusion ==
  \A k \in Keys: writers[k] # {} => (Cardinality(writers[k]) = 1 /\ readers[k] = {})

\* No duplicate or lower key can follow a key we already hold.
OrderedAcquisition ==
  \A w \in Workers: stage[w] \in {"lookup2", "want2"} =>
    (Held(w) = {First(op[w])} /\ First(op[w]) < NextKey(w))

\* Both workers hold the other's next lock. With two keys both waits
\* must be for a second, exclusive lock.
NoCircularWait ==
  ~\E a, b \in Workers:
      /\ stage[a] = "want2" /\ stage[b] = "want2"
      /\ NextKey(a) \in Held(b) /\ NextKey(b) \in Held(a)

CloseOnlyWhenEmpty ==
  lifecycle = "stopped" =>
    /\ Active = {} /\ inFlight = 0
    /\ \A k \in Keys: readers[k] = {} /\ writers[k] = {} /\ queue[k] = <<>>

\* Previously admitted workers may still acquire locks during the drain.
DrainBlocksNewEntries ==
  [][lifecycle # "ready" => (lifecycle' # "ready" /\ Active' \subseteq Active)]_vars

AllOpsTerminate == \A w \in Workers: (w \in Active) ~> (w \notin Active)
ShutdownCompletes == (lifecycle = "draining") ~> (lifecycle = "stopped")

=============================================================================
