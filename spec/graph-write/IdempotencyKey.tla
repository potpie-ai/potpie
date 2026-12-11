---------------------------- MODULE IdempotencyKey ----------------------------
(***************************************************************************)
(* One idempotency key in one pot, used by several callers at once. Each   *)
(* caller runs the keyed write path: propose_mutation in                   *)
(* core/mutation_preparation.py, then commit_status and commit, as         *)
(* record_once in application/services/record_capture.py does.             *)
(*                                                                         *)
(* The key is reserved in the plan store by reserve_idempotency. The write *)
(* lands through GraphWorkbenchService.commit. PlanCommit.tla models       *)
(* commit for one plan, and GraphWrite.tla models the backend door. Here   *)
(* commit is one step that keeps what those two models check.              *)
(*                                                                         *)
(* One step is one plan-store call or one backend call. Everything a       *)
(* caller does between two such calls is local and is folded into the      *)
(* step before it. See spec/graph-write/README.md.                         *)
(***************************************************************************)

EXTENDS Integers, FiniteSets

CONSTANTS
  MaxRevision,           \* bound on the pot revision
  MaxPlans,              \* bound on plan rows stored for the key
  AtomicReserve,         \* FALSE: reserve_idempotency finds no owner and inserts in two store calls
  ChecksContent,         \* FALSE: propose returns the key's plan without comparing request fingerprints
  RefusedPlanReserves,   \* TRUE: the audit plan of a refused key reuse reserves the key too
  StoreKeepsPlans,       \* FALSE: the plan store drops a committed or expired plan
  RetiresFailedOwner,    \* TRUE: an identical retry replaces an owner that is conflict or expired
  DoorChecksRevision     \* FALSE: compare_and_apply does not compare the revision

\* a and b send the same request. c sends different content under the same key.
Callers == {"a", "b", "c"}
Body(c) == IF c = "c" THEN "B" ELSE "A"

PlanIds == 1..MaxPlans
NoPlan == [body |-> "none"]

Statuses == {"validated", "conflict", "invalid", "error", "committed", "expired"}
\* The fields of GraphMutationPlanRecord that matter to the key. reserves is
\* reserves_idempotency. expected is prepared.expected_version. prepared is
\* "the row has a PreparedMutation", and a row without one has no expected
\* version (0 here). Each plan has its own mutation_id, so a plan id also
\* names its backend receipt.
Records == [body : {"A", "B"}, reserves : BOOLEAN, status : Statuses,
            expected : 0..MaxRevision, prepared : BOOLEAN]

VARIABLES
  plans,     \* plan store: plan id -> row, or NoPlan
  nextPlan,  \* fresh plan id
  revision,  \* pot revision (mutation.current_version)
  receipt,   \* plan ids whose mutation has a backend receipt
  landed,    \* per plan id: how many times its batch was written
  ttlPassed, \* plan ids with now >= expires_at
  recorded,  \* how many callers were answered "recorded"
  pc,        \* per caller: where it is inside the keyed write
  seen,      \* per caller: the revision propose read first
  draft,     \* per caller: the status of the row it is about to store
  mine,      \* per caller: the plan id propose answered with, 0 for none
  answer     \* per caller: what the last finished call was told

vars == <<plans, nextPlan, revision, receipt, landed, ttlPassed, recorded,
          pc, seen, draft, mine, answer>>
store == <<plans, nextPlan>>
graph == <<revision, receipt, landed>>
local == <<recorded, seen, draft, mine, answer>>

Stored == {p \in PlanIds : plans[p] # NoPlan}
\* The plans that hold the key's reservation.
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
\* The call returns. A caller keeps nothing between two calls.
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

\* propose answered with stored plan p. record_once and mutate_prepared go on
\* to commit when the proposal is ok or the row has a PreparedMutation. An ok
\* row always has one, so the row's prepared field decides.
Proposed(c, p) ==
  IF plans[p].prepared
  THEN /\ mine' = [mine EXCEPT ![c] = p]
       /\ Goto(c, "status")
       /\ UNCHANGED <<answer, recorded, seen, draft>>
  ELSE Answer(c, "rejected")

\* propose_mutation entry: _subgraph_versions reads the pot revision.
Begin(c) ==
  /\ pc[c] = "idle"
  /\ seen' = [seen EXCEPT ![c] = revision]
  /\ answer' = [answer EXCEPT ![c] = "none"]
  /\ Goto(c, "lookup")
  /\ UNCHANGED <<store, graph, ttlPassed, recorded, draft, mine>>

\* Only when RetiresFailedOwner is TRUE: the owner failed, the caller sends
\* the owner's content again, and propose prepares that content again.
Retirable(c, p) ==
  /\ RetiresFailedOwner
  /\ plans[p].body = Body(c)
  /\ plans[p].status \in {"conflict", "expired"}
NoOwnerFor(c) == \A p \in Owners: Retirable(c, p)

\* _plan_for_idempotency_key: get_reservation, or a scan of plan_store.list.
\* The same request gets the owner's plan back. Different content goes on to
\* store a refused plan.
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

\* The idempotency_key_reused branch: plan_store.save of an invalid plan with
\* no PreparedMutation. reserves_idempotency is false for it.
SaveRefused(c) ==
  /\ pc[c] = "refuse"
  /\ IF nextPlan <= MaxPlans
     THEN /\ plans' = [plans EXCEPT ![nextPlan] =
                        [body |-> Body(c), reserves |-> RefusedPlanReserves,
                         status |-> "invalid", expected |-> 0,
                         prepared |-> FALSE]]
          /\ nextPlan' = nextPlan + 1
     ELSE UNCHANGED store
  /\ Answer(c, "rejected")
  /\ UNCHANGED <<graph, ttlPassed>>

\* The validator and the lowerer read the graph, then _subgraph_versions
\* reads the revision again. A moved revision makes the row a conflict. A
\* request that fails validation makes it invalid, with no PreparedMutation.
Lower(c) ==
  /\ pc[c] = "lower"
  /\ \/ draft' = [draft EXCEPT ![c] = IF revision = seen[c] THEN "validated"
                                       ELSE "conflict"]
     \/ draft' = [draft EXCEPT ![c] = "invalid"]
  /\ Goto(c, IF AtomicReserve THEN "reserve" ELSE "reserveCheck")
  /\ UNCHANGED <<store, graph, ttlPassed, recorded, seen, mine, answer>>

\* The store has an owner: the same request gets the owner's plan, and
\* different content raises ValueError with nothing stored.
OwnerAnswers(c) ==
  /\ \E p \in Owners:
       IF plans[p].body = Body(c) THEN Proposed(c, p) ELSE Answer(c, "rejected")
  /\ UNCHANGED store

\* The caller's row becomes the key's owner. A failed owner that the caller
\* replaces stops reserving in the same store call.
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

\* _persist_preparation -> plan_store.reserve_idempotency: one store
\* transaction that returns the key's owner or inserts this row as the owner.
Reserve(c) ==
  /\ pc[c] = "reserve"
  /\ IF NoOwnerFor(c) THEN Insert(c) ELSE OwnerAnswers(c)
  /\ UNCHANGED <<graph, ttlPassed>>

\* Only when AtomicReserve is FALSE: the look for an owner and the insert are
\* two store calls.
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

\* commit_status: the receipt lookup. A receipt makes this call a replay.
CommitStatus(c) ==
  /\ pc[c] = "status"
  /\ LET p == mine[c] IN
     IF plans[p] # NoPlan /\ p \in receipt
     THEN /\ SetStatus(p, "committed")
          /\ Answer(c, "duplicate")
     ELSE /\ Goto(c, "commit")
          /\ UNCHANGED <<plans, local>>
  /\ UNCHANGED <<nextPlan, graph, ttlPassed>>

\* commit refuses this row without a receipt and without a door call: it has
\* no PreparedMutation, or its status is in TERMINAL_PLAN_STATUSES.
Refused(p) ==
  \/ ~plans[p].prepared
  \/ plans[p].status \in {"committed", "conflict", "expired", "invalid"}

\* commit stores expired without a door call: the plan's TTL passed, and
\* either no commit attempt failed before or the revision has moved.
Expires(p) ==
  /\ p \in ttlPassed
  /\ plans[p].status # "error" \/ revision # plans[p].expected

\* GraphWorkbenchService.commit for plan p, as one step. outcome is what the
\* caller is told: "ok" for a committed result, "refused" for a result that
\* is not ok, "lost" when the call raised or the process died after the door.
\* PlanCommit.tla checks the calls inside this step for one plan.
CommitPlan(p, outcome) ==
  IF plans[p] = NoPlan
  THEN /\ outcome = "refused"
       /\ UNCHANGED <<plans, graph>>
  ELSE IF p \in receipt
  THEN \* _complete_execution with the receipt the lookup returned
       /\ outcome = "ok"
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
  THEN \* plan_expired_unresolved: the row stays error
       /\ outcome = "refused"
       /\ UNCHANGED <<plans, graph>>
  ELSE \/ \* commit returns without a write: approval is missing, another
          \* caller holds a live claim, or the receipt lookup is in flight
          /\ outcome = "refused"
          /\ UNCHANGED <<plans, graph>>
       \/ \* the revision read saw the planned revision, the plan was
          \* reserved, and the backend call raises before it writes
          /\ revision = plans[p].expected
          /\ outcome = "refused"
          /\ SetStatus(p, "error")
          /\ UNCHANGED graph
       \/ \* the revision read before the reservation, or compare_and_apply,
          \* refuses a moved revision
          /\ revision # plans[p].expected
          /\ outcome = "refused"
          /\ SetStatus(p, "conflict")
          /\ UNCHANGED graph
       \/ \* compare_and_apply writes the batch, the revision and the receipt.
          \* Without its comparison, a write that another caller landed after
          \* this caller's revision read does not stop it.
          /\ ~DoorChecksRevision \/ revision = plans[p].expected
          /\ revision < MaxRevision
          /\ revision' = revision + 1
          /\ receipt' = receipt \cup {p}
          /\ landed' = [landed EXCEPT ![p] = landed[p] + 1]
          /\ \/ outcome = "ok" /\ SetStatus(p, "committed")
             \/ outcome = "lost" /\ SetStatus(p, "error")
             \/ outcome = "lost" /\ UNCHANGED plans

\* record_once: commit, after commit_status found no receipt. A committed
\* result is reported as "recorded".
Commit(c) ==
  /\ pc[c] = "commit"
  /\ \E outcome \in {"ok", "refused", "lost"}:
       /\ CommitPlan(mine[c], outcome)
       /\ Answer(c, CASE outcome = "ok" -> "recorded"
                      [] outcome = "refused" -> "rejected"
                      [] outcome = "lost" -> "none")
  /\ UNCHANGED <<nextPlan, ttlPassed>>

\* Anybody commits a stored plan by its id: `potpie graph commit`, the commit
\* in mutate_prepared, or a retry that kept the plan id.
OperatorCommit ==
  /\ \E p \in Stored: \E outcome \in {"ok", "refused", "lost"}:
       CommitPlan(p, outcome)
  /\ UNCHANGED <<nextPlan, ttlPassed, pc, local>>

\* The calling process dies between two calls. A retry starts at Begin.
Crash(c) ==
  /\ pc[c] # "idle"
  /\ Return(c)
  /\ UNCHANGED <<store, graph, ttlPassed, recorded, answer>>

\* Any other write to the pot: another key, a write with no key, a reset.
OtherWrite ==
  /\ revision < MaxRevision
  /\ revision' = revision + 1
  /\ UNCHANGED <<store, receipt, landed, ttlPassed, pc, local>>

\* GraphMutationPlanRecord.is_expired becomes true for a plan that commit
\* would still look at.
PlanTtlPasses ==
  /\ \E p \in Stored \ (ttlPassed \cup receipt):
       /\ plans[p].status \in {"validated", "error"}
       /\ ttlPassed' = ttlPassed \cup {p}
  /\ UNCHANGED <<store, graph, pc, local>>

\* Only when StoreKeepsPlans is FALSE: a retention job deletes a finished plan.
Prune ==
  /\ ~StoreKeepsPlans
  /\ \E p \in Stored:
       /\ plans[p].status \in {"committed", "expired"}
       /\ plans' = [plans EXCEPT ![p] = NoPlan]
  /\ UNCHANGED <<nextPlan, graph, ttlPassed, pc, local>>

Next ==
  \/ \E c \in Callers:
       \/ Begin(c) \/ LookupKey(c) \/ SaveRefused(c) \/ Lower(c)
       \/ Reserve(c) \/ ReserveCheck(c) \/ ReserveInsert(c)
       \/ CommitStatus(c) \/ Commit(c) \/ Crash(c)
  \/ OperatorCommit
  \/ OtherWrite
  \/ PlanTtlPasses
  \/ Prune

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

\* Properties the keyed write path keeps. Checked by IdempotencyKey.cfg.

\* At most one stored plan holds the key's reservation.
OneOwnerPerKey == Cardinality(Owners) <= 1

\* The reservation is permanent: the owner's row is never deleted, never
\* stops reserving, and never changes its content.
OwnerIsPermanent ==
  [][\A p \in Owners:
       /\ plans'[p] # NoPlan
       /\ plans'[p].reserves
       /\ plans'[p].body = plans[p].body]_vars

\* Whatever is retried under the key, one batch at most is written to the
\* graph, and it is written once.
KeyAppliedAtMostOnce ==
  /\ \A p \in PlanIds: landed[p] <= 1
  /\ \A p, q \in PlanIds: landed[p] > 0 /\ landed[q] > 0 => p = q

\* A plan that does not hold the reservation writes nothing.
OnlyOwnerLands == \A p \in PlanIds: landed[p] > 0 => p \in Owners

\* The same request gets the owner's plan back: a caller that goes on to
\* commit holds the plan that reserves the key, and that plan has the
\* caller's own content.
ReplayGetsOwner ==
  \A c \in Callers:
    pc[c] \in {"status", "commit"} =>
      /\ mine[c] \in Owners
      /\ plans[mine[c]].body = Body(c)

\* A caller that is told its write is in the graph, as "recorded" or as
\* "duplicate", sent the content that is in the graph under the key.
AcceptedMeansLanded ==
  \A c \in Callers:
    answer[c] \in {"recorded", "duplicate"} =>
      \E p \in Stored: landed[p] > 0 /\ plans[p].body = Body(c)

\* The owner failed without writing: its row is conflict, expired or invalid.
KeyFailed ==
  \E p \in Owners:
    landed[p] = 0 /\ plans[p].status \in {"conflict", "expired", "invalid"}

\* A key whose owner failed stays failed, and nothing is written under it
\* afterwards. "nothing from this plan was applied" stays true, and an
\* identical retry is not prepared again on a newer revision.
FailedKeyStaysFailed ==
  [][KeyFailed => KeyFailed' /\ landed' = landed]_vars

-----------------------------------------------------------------------------
\* Findings. The code breaks these two. IdempotencyKeyRetry.cfg and
\* IdempotencyKeyAnswers.cfg check them, and both must fail.

\* Plan p failed without writing, and commit refuses it from now on.
FailedUnapplied(p) ==
  /\ plans[p] # NoPlan
  /\ landed[p] = 0
  /\ plans[p].status \in {"conflict", "expired"}

\* A request whose plan failed without writing can be sent again under its
\* key: propose does not answer the retry with the failed plan, which commit
\* would refuse again. A step that takes a caller to "status" is propose's
\* answer, and mine' is the plan it answered with. The first failure does not
\* break this. An identical request that gets the failed plan back does. A
\* caller that derives the key from the content has no other key to send.
FailedRequestCanBeRetried ==
  [][\A c \in Callers:
       pc[c] # "status" /\ pc'[c] = "status" => ~FailedUnapplied(mine'[c])]_vars

\* Not a property of the code, and in no config. A witness for
\* RetiresFailedOwner = TRUE: TLC violates it by a path on which a retried
\* request lands after its first plan failed. As the code is, it holds.
RetriedRequestNeverLands ==
  \A p, q \in Stored:
    FailedUnapplied(p) /\ plans[q].body = plans[p].body => landed[q] = 0

\* One write is reported as "recorded" to one caller. Every other caller of
\* the same request is told "duplicate".
RecordedOnce == recorded <= 1

=============================================================================
