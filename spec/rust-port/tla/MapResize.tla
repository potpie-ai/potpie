---- MODULE MapResize ----
\* MAP-1. One shared PotDb. Size counts doublings, not bytes (Kani checks
\* the arithmetic). A transaction can also discover a larger committed map
\* from another process. The local gate alone protects the mapped pointers.
EXTENDS Naturals
CONSTANTS Clients, WaitForUsers, GateSync, RecheckSize, FailClosed
VARIABLES pc, seen, size, high, failed
vars == <<pc, seen, size, high, failed>>

Init == /\ pc = [c \in Clients |-> "idle"]
        /\ seen = [c \in Clients |-> 0]
        /\ size = 0 /\ high = 0 /\ failed = FALSE

At(state) == {c \in Clients : pc[c] = state}
Users == At("txn") \cup At("sync")
CanEnter == ~failed \/ ~FailClosed
Go(c, state) == pc' = [pc EXCEPT ![c] = state]

\* read_txn, write_txn and force_sync use the read side of resize_gate.
Use(c) ==
  /\ pc[c] = "idle" /\ CanEnter
  /\ \/ /\ At("resize") = {} /\ Go(c, "txn")
     \/ /\ (At("resize") = {} \/ ~GateSync) /\ Go(c, "sync")
  /\ UNCHANGED <<seen, size, high, failed>>

Leave(c) ==
  /\ c \in Users
  /\ \/ /\ Go(c, "idle") /\ UNCHANGED seen
     \/ /\ pc[c] = "txn" /\ size < 3
        /\ Go(c, "retry") /\ seen' = [seen EXCEPT ![c] = size]
  /\ UNCHANGED <<size, high, failed>>

\* A pending request holds no gate. Others can grow the environment twice
\* before resize_map gets the exclusive side and checks env.info().
Acquire(c) ==
  /\ pc[c] = "retry" /\ CanEnter /\ At("resize") = {}
  /\ (~WaitForUsers \/ At("txn") = {}) /\ (~GateSync \/ At("sync") = {})
  /\ Go(c, IF RecheckSize /\ size > seen[c] THEN "idle" ELSE "resize")
  /\ UNCHANGED <<seen, size, high, failed>>

\* An error from env.resize can leave the handle without a valid mapping.
Remap(c) ==
  /\ pc[c] = "resize" /\ Go(c, "idle") /\ UNCHANGED seen
  /\ \/ /\ failed' = TRUE /\ UNCHANGED <<size, high>>
     \/ /\ UNCHANGED failed /\ size' = seen[c] + 1
        /\ high' = IF size' > high THEN size' ELSE high

Next == \E c \in Clients : Use(c) \/ Leave(c) \/ Acquire(c) \/ Remap(c)
Spec == Init /\ [][Next]_vars
NoLiveTransaction == At("resize") = {} \/ At("txn") = {}
NoConcurrentSync == At("resize") = {} \/ At("sync") = {}
NoShrink == size = high
NoDanglingAccess == failed => Users \cup At("resize") = {}
NeverStale == ~\E c \in At("retry") : size > seen[c] + 1
====
