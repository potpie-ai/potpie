--------------------------- MODULE IdempotencyKeyV2 ---------------------------
(***************************************************************************)
(* Phase 0 Rust-port specification for keyed writes resolving the two open *)
(* findings recorded in spec/graph-write/IdempotencyKey.tla:               *)
(*                                                                         *)
(* 1. WriteDisposition::Applied vs WriteDisposition::Replayed:             *)
(*    compare_and_apply returns Applied ONLY to the single caller whose    *)
(*    atomic door transaction actually wrote the batch, and Replayed to    *)
(*    every caller that matched an existing receipt. record_once reports   *)
(*    "recorded" ONLY on Applied, and "duplicate" on Replayed.             *)
(*    => RecordedOnce (recorded <= 1) holds in every reachable state.      *)
(*                                                                         *)
(* 2. Retiring failed unapplied owners for content-derived keys:           *)
(*    When RetiresFailedOwner = TRUE, an identical retry whose current     *)
(*    owner ended in {"conflict", "expired"} without landing atomically    *)
(*    demotes that failed owner (reserves' = FALSE) and reserves a fresh   *)
(*    plan on the current revision.                                        *)
(*    => FailedRequestCanBeRetried holds while keeping OneOwnerPerKey,     *)
(*       KeyAppliedAtMostOnce, OnlyOwnerLands, and AcceptedMeansLanded.    *)
(***************************************************************************)

EXTENDS Integers, FiniteSets

CONSTANTS
  MaxRevision,
  MaxPlans,
  AtomicReserve,
  ChecksContent,
  RetiresFailedOwner,
  DistinguishesDisposition, \* FALSE reproduces the legacy RecordedOnce bug
  DoorChecksRevision

Callers == {"a", "b", "c"}
Body(c) == IF c = "c" THEN "B" ELSE "A"

PlanIds == 1..MaxPlans
NoPlan == [body |-> "none"]

Statuses == {"validated", "conflict", "invalid", "error", "committed", "expired"}
Records == [body : {"A", "B"}, reserves : BOOLEAN, status : Statuses,
            expected : 0..MaxRevision, prepared : BOOLEAN]

VARIABLES
  plans,
  nextPlan,
  revision,
  receipt,
  landed,
  ttlPassed,
  recorded,
  pc,
  seen,
  draft,
  mine,
  answer

vars == <<plans, nextPlan, revision, receipt, landed, ttlPassed, recorded,
          pc, seen, draft, mine, answer>>
store == <<plans, nextPlan>>
graph == <<revision, receipt, landed>>
local == <<recorded, seen, draft, mine, answer>>

Stored == {p \in PlanIds : plans[p] # NoPlan}
Owners == {p \in Stored : plans[p].reserves}

Init ==
  /\ plans = [p \in PlanIds |-> NoPlan]
  /\ nextPlan = 1
  /\ revision = 0
  /\ receipt = {}
  /\ landed = [p \in PlanIds |-> 0]
  /\ ttlPassed = {}
  /\ recorded = 0
  /\ pc = [c \in Callers |-> "idle"]
  /\ seen = [c \in Callers |-> 0]
  /\ draft = [c \in Callers |-> "validated"]
  /\ mine = [c \in Callers |-> 0]
  /\ answer = [c \in Callers |-> "none"]

Goto(c, label) == pc' = [pc EXCEPT ![c] = label]
Return(c) ==
  /\ Goto(c, "idle")
  /\ seen' = [seen EXCEPT ![c] = 0]
  /\ draft' = [draft EXCEPT ![c] = "validated"]
  /\ mine' = [mine EXCEPT ![c] = 0]

Answer(c, what) ==
  /\ answer' = [answer EXCEPT ![c] = what]
  /\ recorded' = IF what = "recorded" /\ recorded < 2 THEN recorded + 1
                 ELSE recorded
  /\ Return(c)

Proposed(c, p) ==
  IF plans[p].prepared
  THEN /\ mine' = [mine EXCEPT ![c] = p]
       /\ Goto(c, "status")
       /\ UNCHANGED <<answer, recorded, seen, draft>>
  ELSE Answer(c, "rejected")

Begin(c) ==
  /\ pc[c] = "idle"
  /\ seen' = [seen EXCEPT ![c] = revision]
  /\ answer' = [answer EXCEPT ![c] = "none"]
  /\ Goto(c, "lookup")
  /\ UNCHANGED <<store, graph, ttlPassed, recorded, draft, mine>>

Retirable(c, p) ==
  /\ RetiresFailedOwner
  /\ plans[p].body = Body(c)
  /\ plans[p].status \in {"conflict", "expired"}

NoOwnerFor(c) == \A p \in Owners: Retirable(c, p)

LookupKey(c) ==
  /\ pc[c] = "lookup"
  /\ IF NoOwnerFor(c)
     THEN /\ Goto(c, "lower")
          /\ UNCHANGED local
     ELSE \E p \in Owners:
            IF plans[p].body = Body(c) \/ ~ChecksContent
            THEN Proposed(c, p)
            ELSE /\ Goto(c, "refuse")
                 /\ UNCHANGED local
  /\ UNCHANGED <<store, graph, ttlPassed>>

SaveRefused(c) ==
  /\ pc[c] = "refuse"
  /\ IF nextPlan <= MaxPlans
     THEN /\ plans' = [plans EXCEPT ![nextPlan] =
                        [body |-> Body(c), reserves |-> FALSE,
                         status |-> "invalid", expected |-> 0,
                         prepared |-> FALSE]]
          /\ nextPlan' = nextPlan + 1
     ELSE UNCHANGED store
  /\ Answer(c, "rejected")
  /\ UNCHANGED <<graph, ttlPassed>>

Lower(c) ==
  /\ pc[c] = "lower"
  /\ \/ draft' = [draft EXCEPT ![c] = IF revision = seen[c] THEN "validated"
                                       ELSE "conflict"]
     \/ draft' = [draft EXCEPT ![c] = "invalid"]
  /\ Goto(c, IF AtomicReserve THEN "reserve" ELSE "reserveCheck")
  /\ UNCHANGED <<store, graph, ttlPassed, recorded, seen, mine, answer>>

OwnerAnswers(c) ==
  /\ \E p \in Owners:
       IF plans[p].body = Body(c) THEN Proposed(c, p) ELSE Answer(c, "rejected")
  /\ UNCHANGED store

Insert(c) ==
  /\ nextPlan <= MaxPlans
  /\ plans' = [p \in PlanIds |->
                 IF p = nextPlan
                 THEN [body |-> Body(c), reserves |-> TRUE, status |-> draft[c],
                       expected |-> IF draft[c] = "invalid" THEN 0 ELSE seen[c],
                       prepared |-> draft[c] # "invalid"]
                 ELSE IF p \in Owners /\ Retirable(c, p)
                 THEN [plans[p] EXCEPT !.reserves = FALSE]
                 ELSE plans[p]]
  /\ nextPlan' = nextPlan + 1
  /\ IF draft[c] # "invalid"
     THEN /\ mine' = [mine EXCEPT ![c] = nextPlan]
          /\ Goto(c, "status")
          /\ UNCHANGED <<answer, recorded, seen, draft>>
     ELSE Answer(c, "rejected")

Reserve(c) ==
  /\ pc[c] = "reserve"
  /\ IF NoOwnerFor(c) THEN Insert(c) ELSE OwnerAnswers(c)
  /\ UNCHANGED <<graph, ttlPassed>>

ReserveCheck(c) ==
  /\ pc[c] = "reserveCheck"
  /\ IF NoOwnerFor(c)
     THEN /\ Goto(c, "reserveInsert")
          /\ UNCHANGED <<store, local>>
     ELSE OwnerAnswers(c)
  /\ UNCHANGED <<graph, ttlPassed>>

ReserveInsert(c) ==
  /\ pc[c] = "reserveInsert"
  /\ Insert(c)
  /\ UNCHANGED <<graph, ttlPassed>>

SetStatus(p, status) == plans' = [plans EXCEPT ![p].status = status]

CommitStatus(c) ==
  /\ pc[c] = "status"
  /\ LET p == mine[c] IN
     IF plans[p] # NoPlan /\ p \in receipt
     THEN /\ SetStatus(p, "committed")
          /\ Answer(c, "duplicate")
     ELSE /\ Goto(c, "commit")
          /\ UNCHANGED <<plans, local>>
  /\ UNCHANGED <<nextPlan, graph, ttlPassed>>

Refused(p) ==
  \/ ~plans[p].prepared
  \/ plans[p].status \in {"committed", "conflict", "expired", "invalid"}

Expires(p) ==
  /\ p \in ttlPassed
  /\ plans[p].status # "error" \/ revision # plans[p].expected

\* outcome is now one of:
\*   "applied"  - this call's door transaction actually wrote the batch
\*   "replayed" - matched an existing durable receipt (no write occurred)
\*   "refused"  - rejected without writing
\*   "lost"     - write landed but response was lost
CommitPlan(p, outcome) ==
  IF plans[p] = NoPlan
  THEN /\ outcome = "refused"
       /\ UNCHANGED <<plans, graph>>
  ELSE IF p \in receipt
  THEN /\ outcome = IF DistinguishesDisposition THEN "replayed" ELSE "applied"
       /\ SetStatus(p, "committed")
       /\ UNCHANGED graph
  ELSE IF Refused(p)
  THEN /\ outcome = "refused"
       /\ UNCHANGED <<plans, graph>>
  ELSE IF Expires(p)
  THEN /\ outcome = "refused"
       /\ SetStatus(p, "expired")
       /\ UNCHANGED graph
  ELSE IF p \in ttlPassed
  THEN /\ outcome = "refused"
       /\ UNCHANGED <<plans, graph>>
  ELSE \/ /\ outcome = "refused"
          /\ UNCHANGED <<plans, graph>>
       \/ /\ revision = plans[p].expected
          /\ outcome = "refused"
          /\ SetStatus(p, "error")
          /\ UNCHANGED graph
       \/ /\ revision # plans[p].expected
          /\ outcome = "refused"
          /\ SetStatus(p, "conflict")
          /\ UNCHANGED graph
       \/ /\ ~DoorChecksRevision \/ revision = plans[p].expected
          /\ revision < MaxRevision
          /\ revision' = revision + 1
          /\ receipt' = receipt \cup {p}
          /\ landed' = [landed EXCEPT ![p] = landed[p] + 1]
          /\ \/ outcome = "applied" /\ SetStatus(p, "committed")
             \/ outcome = "lost" /\ SetStatus(p, "error")
             \/ outcome = "lost" /\ UNCHANGED plans

Commit(c) ==
  /\ pc[c] = "commit"
  /\ \E outcome \in {"applied", "replayed", "refused", "lost"}:
       /\ CommitPlan(mine[c], outcome)
       /\ Answer(c, CASE outcome = "applied" -> "recorded"
                      [] outcome = "replayed" -> "duplicate"
                      [] outcome = "refused" -> "rejected"
                      [] outcome = "lost" -> "none")
  /\ UNCHANGED <<nextPlan, ttlPassed>>

OperatorCommit ==
  /\ \E p \in Stored: \E outcome \in {"applied", "replayed", "refused", "lost"}:
       CommitPlan(p, outcome)
  /\ UNCHANGED <<nextPlan, ttlPassed, pc, local>>

Crash(c) ==
  /\ pc[c] # "idle"
  /\ Return(c)
  /\ UNCHANGED <<store, graph, ttlPassed, recorded, answer>>

OtherWrite ==
  /\ revision < MaxRevision
  /\ revision' = revision + 1
  /\ UNCHANGED <<store, receipt, landed, ttlPassed, pc, local>>

PlanTtlPasses ==
  /\ \E p \in Stored \ (ttlPassed \cup receipt):
       /\ plans[p].status \in {"validated", "error"}
       /\ ttlPassed' = ttlPassed \cup {p}
  /\ UNCHANGED <<store, graph, pc, local>>

Next ==
  \/ \E c \in Callers:
       \/ Begin(c) \/ LookupKey(c) \/ SaveRefused(c) \/ Lower(c)
       \/ Reserve(c) \/ ReserveCheck(c) \/ ReserveInsert(c)
       \/ CommitStatus(c) \/ Commit(c) \/ Crash(c)
  \/ OperatorCommit
  \/ OtherWrite
  \/ PlanTtlPasses

Spec == Init /\ [][Next]_vars

-----------------------------------------------------------------------------
TypeOK ==
  /\ plans \in [PlanIds -> Records \cup {NoPlan}]
  /\ nextPlan \in 1..MaxPlans + 1
  /\ revision \in 0..MaxRevision
  /\ receipt \subseteq PlanIds
  /\ landed \in [PlanIds -> 0..MaxRevision]
  /\ ttlPassed \subseteq PlanIds
  /\ recorded \in 0..2
  /\ seen \in [Callers -> 0..MaxRevision]
  /\ draft \in [Callers -> {"validated", "conflict", "invalid"}]
  /\ mine \in [Callers -> 0..MaxPlans]
  /\ answer \in [Callers -> {"none", "recorded", "duplicate", "rejected"}]

OneOwnerPerKey == Cardinality(Owners) <= 1

KeyAppliedAtMostOnce ==
  /\ \A p \in PlanIds: landed[p] <= 1
  /\ \A p, q \in PlanIds: landed[p] > 0 /\ landed[q] > 0 => p = q

OnlyOwnerLands == \A p \in PlanIds: landed[p] > 0 => p \in Owners

AcceptedMeansLanded ==
  \A c \in Callers:
    answer[c] \in {"recorded", "duplicate"} =>
      \E p \in Stored: landed[p] > 0 /\ plans[p].body = Body(c)

\* Finding 1 resolved: a caller retrying after a conflict/expired failure
\* never gets the failed unapplied plan handed back to commit.
FailedUnapplied(p) ==
  /\ plans[p] # NoPlan
  /\ landed[p] = 0
  /\ plans[p].status \in {"conflict", "expired"}

FailedRequestCanBeRetried ==
  [][\A c \in Callers:
       pc[c] # "status" /\ pc'[c] = "status" =>
         (plans'[mine'[c]].status \notin {"conflict", "expired"}
          \/ mine'[c] \notin Stored)]_vars

\* Finding 2 resolved: at most one caller is ever answered "recorded".
RecordedOnce == recorded <= 1

=============================================================================
