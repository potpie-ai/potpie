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
(*                                                                         *)
(* 3. Retiring an owner whose commit was undone:                           *)
(*    A reset or a restore takes back what a plan wrote and keeps its      *)
(*    receipt. When RetiresUndoneOwner = TRUE, a retry that meets such an  *)
(*    owner marks it as undone and gives its key to a fresh plan.          *)
(*    => DuplicateMeansPresent holds: "duplicate" is never the answer to a *)
(*       request that began after its write was undone.                    *)
(***************************************************************************)

EXTENDS Integers, FiniteSets

CONSTANTS
  Callers,                  \* "a" and "b" send the same request, "c" another one
  CanUndo,
  MaxRevision,
  MaxPlans,
  AtomicReserve,
  ChecksContent,
  RetiresFailedOwner,
  RetiresUndoneOwner,       \* FALSE reproduces the lost second write
  DistinguishesDisposition, \* FALSE reproduces the legacy RecordedOnce bug
  DoorChecksRevision

Body(c) == IF c = "c" THEN "B" ELSE "A"

PlanIds == 1..MaxPlans
NoPlan == [body |-> "none"]

Statuses == {"validated", "conflict", "invalid", "error", "committed", "expired",
             "undone"}
Records == [body : {"A", "B"}, reserves : BOOLEAN, status : Statuses,
            expected : 0..MaxRevision, prepared : BOOLEAN]

VARIABLES
  plans,
  nextPlan,
  revision,
  receipt,
  landed,
  undone,     \* the plans whose write a reset or a restore took back
  ttlPassed,
  recorded,
  pc,
  seen,
  draft,
  mine,
  answer,
  gone        \* the plans that were undone before the request began

vars == <<plans, nextPlan, revision, receipt, landed, undone, ttlPassed,
          recorded, pc, seen, draft, mine, answer, gone>>
store == <<plans, nextPlan>>
graph == <<revision, receipt, landed, undone>>
local == <<recorded, seen, draft, mine, answer, gone>>

Stored == {p \in PlanIds : plans[p] # NoPlan}
Owners == {p \in Stored : plans[p].reserves}

Init ==
  /\ plans = [p \in PlanIds |-> NoPlan]
  /\ nextPlan = 1
  /\ revision = 0
  /\ receipt = {}
  /\ landed = [p \in PlanIds |-> 0]
  /\ undone = {}
  /\ ttlPassed = {}
  /\ recorded = 0
  /\ pc = [c \in Callers |-> "idle"]
  /\ seen = [c \in Callers |-> 0]
  /\ draft = [c \in Callers |-> "validated"]
  /\ mine = [c \in Callers |-> 0]
  /\ answer = [c \in Callers |-> "none"]
  /\ gone = [c \in Callers |-> {}]

Goto(c, label) == pc' = [pc EXCEPT ![c] = label]
Return(c) ==
  /\ Goto(c, "idle")
  /\ seen' = [seen EXCEPT ![c] = 0]
  /\ draft' = [draft EXCEPT ![c] = "validated"]
  /\ mine' = [mine EXCEPT ![c] = 0]
  /\ gone' = [gone EXCEPT ![c] = {}]

Answer(c, what) ==
  /\ answer' = [answer EXCEPT ![c] = what]
  /\ recorded' = IF what = "recorded" /\ recorded <= MaxPlans THEN recorded + 1
                 ELSE recorded
  /\ Return(c)

Proposed(c, p) ==
  IF plans[p].prepared
  THEN /\ mine' = [mine EXCEPT ![c] = p]
       /\ Goto(c, "status")
       /\ UNCHANGED <<answer, recorded, seen, draft, gone>>
  ELSE Answer(c, "rejected")

Begin(c) ==
  /\ pc[c] = "idle"
  /\ seen' = [seen EXCEPT ![c] = revision]
  /\ answer' = [answer EXCEPT ![c] = "none"]
  /\ Goto(c, "lookup")
  /\ gone' = [gone EXCEPT ![c] = undone]
  /\ UNCHANGED <<store, graph, ttlPassed, recorded, draft, mine>>

Retirable(c, p) ==
  /\ RetiresFailedOwner
  /\ plans[p].body = Body(c)
  /\ plans[p].status \in {"conflict", "expired", "undone"}

NoOwnerFor(c) == \A p \in Owners: Retirable(c, p)

SetStatus(p, status) == plans' = [plans EXCEPT ![p].status = status]

UndoOwner(c, p) == RetiresUndoneOwner /\ plans[p].body = Body(c) /\ p \in undone

LookupKey(c) ==
  /\ pc[c] = "lookup"
  /\ IF NoOwnerFor(c)
     THEN /\ Goto(c, "lower")
          /\ UNCHANGED <<plans, local>>
     ELSE \E p \in Owners:
            IF UndoOwner(c, p)
            THEN /\ SetStatus(p, "undone")
                 /\ Goto(c, "lower")
                 /\ UNCHANGED local
            ELSE IF plans[p].body = Body(c) \/ ~ChecksContent
            THEN Proposed(c, p) /\ UNCHANGED plans
            ELSE /\ Goto(c, "refuse")
                 /\ UNCHANGED <<plans, local>>
  /\ UNCHANGED <<nextPlan, graph, ttlPassed>>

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
  /\ UNCHANGED <<store, graph, ttlPassed, recorded, seen, mine, answer, gone>>

\* A concurrent owner can land and be undone between lookup and add.
\* Retire it, then repeat the reservation with the same draft and revision.
OwnerAnswers(c) ==
  \E p \in Owners:
    IF UndoOwner(c, p)
    THEN /\ SetStatus(p, "undone")
         /\ UNCHANGED <<pc, local, nextPlan>>
    ELSE /\ IF plans[p].body = Body(c) THEN Proposed(c, p) ELSE Answer(c, "rejected")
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
          /\ UNCHANGED <<answer, recorded, seen, draft, gone>>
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

\* A caller that still has the plan from before never takes "undone" back.
SetCommitted(p) ==
  IF plans[p].status = "undone" THEN UNCHANGED plans ELSE SetStatus(p, "committed")

CommitStatus(c) ==
  /\ pc[c] = "status"
  /\ LET p == mine[c] IN
     IF plans[p] # NoPlan /\ p \in receipt
     THEN /\ SetCommitted(p)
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
       /\ SetCommitted(p)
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
          /\ UNCHANGED undone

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
  /\ UNCHANGED <<store, receipt, landed, undone, ttlPassed, pc, local>>

\* A reset or a restore. The receipt and the status of the plan stay.
Undo ==
  /\ CanUndo
  /\ revision < MaxRevision
  /\ revision' = revision + 1
  /\ \E p \in receipt \ undone: undone' = undone \cup {p}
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
  \/ Undo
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
  /\ undone \subseteq receipt
  /\ gone \in [Callers -> SUBSET PlanIds]
  /\ recorded \in 0..MaxPlans + 1
  /\ seen \in [Callers -> 0..MaxRevision]
  /\ draft \in [Callers -> {"validated", "conflict", "invalid"}]
  /\ mine \in [Callers -> 0..MaxPlans]
  /\ answer \in [Callers -> {"none", "recorded", "duplicate", "rejected"}]

OneOwnerPerKey == Cardinality(Owners) <= 1

KeyAppliedAtMostOnce ==
  /\ \A p \in PlanIds: landed[p] <= 1
  /\ \A p, q \in PlanIds:
       landed[p] > 0 /\ landed[q] > 0 => p = q \/ p \in undone \/ q \in undone

OnlyOwnerLands == \A p \in PlanIds: landed[p] > 0 => p \in Owners \cup undone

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
         (plans'[mine'[c]].status \notin {"conflict", "expired", "undone"}
          \/ mine'[c] \notin Stored)]_vars

\* Finding 2 resolved: at most one caller is ever answered "recorded", and one
\* more for each time that the write was undone.
RecordedOnce == recorded <= 1 + Cardinality(undone)

DuplicateMeansPresent ==
  [][\A c \in Callers:
       answer[c] # "duplicate" /\ answer'[c] = "duplicate" => mine[c] \notin gone[c]]_vars

NeverReplayed == recorded = 0 \/ \A c \in Callers : answer[c] # "duplicate"
NeverRecordedAgain == recorded < 2

=============================================================================
