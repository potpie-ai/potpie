------------------------------ MODULE PlanCommit ------------------------------
(***************************************************************************)
(* One mutation plan going through GraphWorkbenchService.commit, from      *)
(* several callers at once. The code is commit_mutation in                 *)
(* core/mutation_execution_service.py.                                     *)
(*                                                                         *)
(* The plan row lives in the plan store and changes only by                *)
(* compare_and_set. The write lands through the backend's                  *)
(* compare_and_apply door, which GraphWrite.tla models. Here that door is  *)
(* one step.                                                               *)
(*                                                                         *)
(* One step is one plan-store call or one backend call. Everything a       *)
(* caller does between two such calls is local and is folded into the      *)
(* step before it. See spec/graph-write/README.md.                         *)
(***************************************************************************)

EXTENDS Integers

CONSTANTS
  MaxRevision,           \* bound on the pot revision
  MaxAttempts,           \* bound on commit attempts for the plan
  DoorKeepsContract,     \* FALSE: compare_and_apply checks neither receipt nor revision
  DoorStoresReceipt,     \* FALSE: compare_and_apply writes the batch without its receipt
  LookupFirst,           \* FALSE: the row's status, claim and expiry are answered before the receipt lookup
  RecheckReceipt,        \* FALSE: a moved revision is stored as conflict or expired without a second receipt lookup
  ExpiryNeedsProof,      \* FALSE: a row that had a commit attempt is stored as expired like a row that had none
  ChecksExpiry,          \* FALSE: commit does not look at expires_at
  OwnerDiesBeforeTimeout \* TRUE: a claim goes stale only after its owner stopped

Callers == {"a", "b"}
\* The revision the plan was proposed at (prepared.expected_version).
Expected == 0

Statuses == {"validated", "committing", "committed", "conflict", "expired", "error"}
\* The fields of GraphMutationPlanRecord that commit changes. attempt is
\* commit_attempt_id; 0 is None. why separates the two detail texts an error
\* row can carry. The row's mutation_id is fixed by propose and never changes,
\* so it is not a field here.
Records == [status : Statuses, attempt : 0..MaxAttempts,
            why : {"none", "backend", "lookup", "expired"}]

VARIABLES
  plan,        \* the stored plan row
  revision,    \* pot revision (mutation.current_version)
  receipt,     \* the backend holds a receipt for the plan's mutation id
  landed,      \* how many times this plan's batch has been written
  claimStale,  \* the current attempt is older than commit_claim_timeout_seconds
  planExpired, \* now >= expires_at
  nextAttempt, \* fresh commit_attempt_id
  pc,          \* per caller: where it is inside commit()
  rec,         \* per caller: the plan row it last read or wrote
  sawExpired,  \* per caller: record.is_expired(now) with the now read at entry
  sawStale     \* per caller: _commit_attempt_is_stale with that same now

vars == <<plan, revision, receipt, landed, claimStale, planExpired, nextAttempt,
          pc, rec, sawExpired, sawStale>>
shared == <<plan, revision, receipt, landed, claimStale, planExpired, nextAttempt>>
local == <<rec, sawExpired, sawStale>>

Row(status, attempt, why) == [status |-> status, attempt |-> attempt, why |-> why]

Init ==
  /\ plan = Row("validated", 0, "none")
  /\ revision = Expected
  /\ receipt = FALSE
  /\ landed = 0
  /\ claimStale = FALSE
  /\ planExpired = FALSE
  /\ nextAttempt = 1
  /\ pc = [c \in Callers |-> "idle"]
  /\ rec = [c \in Callers |-> plan]
  /\ sawExpired = [c \in Callers |-> FALSE]
  /\ sawStale = [c \in Callers |-> FALSE]

Goto(c, label) == pc' = [pc EXCEPT ![c] = label]

\* plan_store.compare_and_set(expected=rec[c], replacement=new), then return.
\* Every caller of this ignores or only reports a failed swap.
SwapAndReturn(c, new) ==
  /\ plan' = IF plan = rec[c] THEN new ELSE plan
  /\ Goto(c, "idle")
  /\ UNCHANGED <<revision, receipt, landed, claimStale, planExpired, nextAttempt,
                 local>>

\* commit() entry: read now, then plan_store.get. commit_status and
\* verify_commit enter the same way and stop after the lookup.
Start(c) ==
  /\ pc[c] = "idle"
  /\ rec' = [rec EXCEPT ![c] = plan]
  /\ sawExpired' = [sawExpired EXCEPT ![c] = planExpired]
  /\ sawStale' = [sawStale EXCEPT ![c] = claimStale]
  /\ Goto(c, "lookup")
  /\ UNCHANGED shared

\* What commit decides from the row and the clock alone. "none" means that
\* they do not settle the call.
FromRow(c) ==
  IF rec[c].status \in {"committed", "conflict", "expired"}
    THEN "idle"   \* refused: the row is final
  ELSE IF rec[c].status = "committing" /\ ~sawStale[c]
    THEN "idle"   \* another caller holds a live claim
  ELSE IF ChecksExpiry /\ sawExpired[c]
    THEN IF ExpiryNeedsProof /\ rec[c].status \in {"committing", "error"}
         THEN "expiredVersion" ELSE "markExpired"
  ELSE "none"

\* _lookup_mutation_execution answers. It runs for every row, before commit
\* looks at the row's status, its claim or its expiry.
LookupAnswers(c) ==
  /\ pc[c] = "lookup"
  /\ Goto(c, IF receipt /\ (LookupFirst \/ FromRow(c) = "none") THEN "complete"
             ELSE IF FromRow(c) # "none" THEN FromRow(c)
             ELSE "version")
  /\ UNCHANGED <<shared, local>>

\* The lookup raised or was ambiguous: _fail_unsafe_recovery. It changes the
\* row only when the caller was taking over a stale claim.
LookupFails(c) ==
  /\ pc[c] \in {"lookup", "recheck", "expiredRecheck"}
  /\ Goto(c, IF rec[c].status = "committing" /\ sawStale[c]
             THEN "lookupError" ELSE "idle")
  /\ UNCHANGED <<shared, local>>

\* _complete_execution with the receipt the lookup returned.
Complete(c) ==
  /\ pc[c] = "complete"
  /\ SwapAndReturn(c, Row("committed", 0, "none"))

LookupError(c) ==
  /\ pc[c] = "lookupError"
  /\ SwapAndReturn(c, Row("error", 0, "lookup"))

\* "plan expired before commit". The caller is told that nothing was applied.
\* A row that never had a commit attempt proves that by the swap. A row that
\* had one gets here only through ExpiredVersion and Recheck.
MarkExpired(c) ==
  /\ pc[c] = "markExpired"
  /\ SwapAndReturn(c, [rec[c] EXCEPT !.status = "expired"])

\* The plan expired after a commit attempt started. _subgraph_versions tells
\* whether that attempt can still land: the door takes it only at Expected.
ExpiredVersion(c) ==
  /\ pc[c] = "expiredVersion"
  /\ Goto(c, IF revision = Expected THEN "expiredUnresolved"
             ELSE IF RecheckReceipt THEN "expiredRecheck" ELSE "markExpired")
  /\ UNCHANGED <<shared, local>>

\* The attempt may still write, so the caller is refused without a claim
\* about the graph: a stale committing row becomes error, an error row stays
\* as it is.
ExpiredUnresolved(c) ==
  /\ pc[c] = "expiredUnresolved"
  /\ IF rec[c].status = "committing"
     THEN SwapAndReturn(c, Row("error", 0, "expired"))
     ELSE /\ Goto(c, "idle")
          /\ UNCHANGED <<shared, local>>

\* _subgraph_versions + _version_conflict before the reservation.
Version(c) ==
  /\ pc[c] = "version"
  /\ Goto(c, IF revision = Expected THEN "reserve"
             ELSE IF RecheckReceipt THEN "recheck" ELSE "markConflict")
  /\ UNCHANGED <<shared, local>>

\* The revision moved. It may have moved because this plan's own write landed
\* after the first lookup, so commit looks the receipt up again. No receipt
\* now means no receipt ever: the door refuses a revision that has moved.
Recheck(c) ==
  /\ pc[c] \in {"recheck", "expiredRecheck"}
  /\ Goto(c, IF receipt THEN "complete"
             ELSE IF pc[c] = "recheck" THEN "markConflict" ELSE "markExpired")
  /\ UNCHANGED <<shared, local>>

\* The caller is told "nothing from this plan was applied".
MarkConflict(c) ==
  /\ pc[c] = "markConflict"
  /\ SwapAndReturn(c, [rec[c] EXCEPT !.status = "conflict"])

\* The reservation: status committing, a fresh commit_attempt_id and start
\* time, detail cleared. A caller that finds the attempt bound used up stops.
Reserve(c) ==
  /\ pc[c] = "reserve"
  /\ LET reserved == Row("committing", nextAttempt, "none")
     IN IF nextAttempt <= MaxAttempts /\ plan = rec[c]
        THEN /\ plan' = reserved
             /\ rec' = [rec EXCEPT ![c] = reserved]
             /\ nextAttempt' = nextAttempt + 1
             /\ claimStale' = FALSE
             /\ Goto(c, "apply")
             /\ UNCHANGED <<revision, receipt, landed, planExpired, sawExpired,
                            sawStale>>
        ELSE /\ Goto(c, "idle")
             /\ UNCHANGED <<shared, local>>

\* _apply_if_current -> mutation.compare_and_apply with the prepared mutation.
\* One critical section in every atomic backend. It can raise before it
\* writes, and it can write and then raise (the reply is lost, the on_change
\* callback raises, or the embedded store fails after the file replace).
Apply(c) ==
  /\ pc[c] = "apply"
  /\ \/ /\ DoorKeepsContract
        /\ receipt
        /\ Goto(c, "finalize")
        /\ UNCHANGED <<shared, local>>
     \/ /\ DoorKeepsContract
        /\ ~receipt
        /\ revision # Expected
        /\ Goto(c, "applyConflict")
        /\ UNCHANGED <<shared, local>>
     \/ /\ \/ ~DoorKeepsContract
           \/ ~receipt /\ revision = Expected
        /\ revision < MaxRevision
        /\ revision' = revision + 1
        /\ receipt' = (receipt \/ DoorStoresReceipt)
        /\ landed' = landed + 1
        /\ \/ Goto(c, "finalize")
           \/ Goto(c, "applyError")
        /\ UNCHANGED <<plan, claimStale, planExpired, nextAttempt, local>>
     \/ /\ Goto(c, "applyError")
        /\ UNCHANGED <<shared, local>>

\* GraphMutationVersionConflict from the door: status conflict, attempt cleared.
ApplyConflict(c) ==
  /\ pc[c] = "applyConflict"
  /\ SwapAndReturn(c, Row("conflict", 0, "none"))

\* Backend exception or a result that is not ok.
ApplyError(c) ==
  /\ pc[c] = "applyError"
  /\ SwapAndReturn(c, Row("error", 0, "backend"))

\* _complete_execution with the result the door returned.
Finalize(c) ==
  /\ pc[c] = "finalize"
  /\ SwapAndReturn(c, Row("committed", 0, "none"))

\* The calling process dies between two calls, or returns without a further
\* call (approval missing, recover_stale=False, a status read).
Crash(c) ==
  /\ pc[c] # "idle"
  /\ Goto(c, "idle")
  /\ UNCHANGED <<shared, local>>

\* Any other write to the pot: another plan, a record, a reset.
OtherWrite ==
  /\ revision < MaxRevision
  /\ revision' = revision + 1
  /\ UNCHANGED <<plan, receipt, landed, claimStale, planExpired, nextAttempt,
                 pc, local>>

\* The caller that reserved the current attempt is still inside commit().
OwnerRuns ==
  \E c \in Callers:
    /\ pc[c] \in {"apply", "applyConflict", "applyError", "finalize"}
    /\ rec[c] = plan

\* _commit_attempt_is_stale compares clocks. It does not know whether the
\* owner of the claim is still running.
ClaimTimeoutPasses ==
  /\ plan.status = "committing"
  /\ ~claimStale
  /\ OwnerDiesBeforeTimeout => ~OwnerRuns
  /\ claimStale' = TRUE
  /\ UNCHANGED <<plan, revision, receipt, landed, planExpired, nextAttempt,
                 pc, local>>

PlanTtlPasses ==
  /\ ~planExpired
  /\ planExpired' = TRUE
  /\ UNCHANGED <<plan, revision, receipt, landed, claimStale, nextAttempt,
                 pc, local>>

Next ==
  \/ \E c \in Callers:
       \/ Start(c) \/ LookupAnswers(c) \/ LookupFails(c) \/ Complete(c)
       \/ LookupError(c) \/ MarkExpired(c) \/ ExpiredVersion(c)
       \/ ExpiredUnresolved(c)
       \/ Version(c) \/ Recheck(c) \/ MarkConflict(c)
       \/ Reserve(c) \/ Apply(c) \/ ApplyConflict(c) \/ ApplyError(c)
       \/ Finalize(c) \/ Crash(c)
  \/ OtherWrite
  \/ ClaimTimeoutPasses
  \/ PlanTtlPasses

Spec == Init /\ [][Next]_vars

\* A step that moves some call forward.
Progress ==
  \E c \in Callers:
    \/ Start(c) \/ LookupAnswers(c) \/ Complete(c) \/ LookupError(c)
    \/ MarkExpired(c) \/ ExpiredVersion(c) \/ ExpiredUnresolved(c)
    \/ Version(c) \/ Recheck(c)
    \/ MarkConflict(c) \/ Reserve(c)
    \/ Apply(c) \/ ApplyConflict(c) \/ ApplyError(c) \/ Finalize(c)

\* Somebody keeps calling. The receipt lookup answers now and then. A caller
\* that holds the receipt is, now and then, not killed before it stores the
\* result. Crash, LookupFails and the clocks get no fairness: they may happen
\* at any time or never.
FairSpec ==
  /\ Spec
  /\ WF_vars(Progress)
  /\ SF_vars(\E c \in Callers: LookupAnswers(c))
  /\ SF_vars(\E c \in Callers: Complete(c))

-----------------------------------------------------------------------------
TypeOK ==
  /\ plan \in Records
  /\ revision \in 0..MaxRevision
  /\ receipt \in BOOLEAN
  /\ landed \in 0..MaxRevision
  /\ rec \in [Callers -> Records]

\* Properties commit keeps. Checked by PlanCommit.cfg.

\* The plan's batch is written to the graph at most once.
AppliedAtMostOnce == landed <= 1

\* A plan stored as committed has a backend receipt under its mutation id.
CommittedMeansLanded == plan.status = "committed" => receipt

\* Once the write is in the graph, callers that keep asking get the row to
\* committed, whatever the row said before, and the row stays committed.
LandedGetsCommitted == (landed = 1) ~> [](plan.status = "committed")

\* A plan is stored as conflict or expired, and its caller told that nothing
\* was applied, only when the plan wrote nothing.
FailedMeansNotLanded == plan.status \in {"conflict", "expired"} => landed = 0

\* A call that saw the plan expired on entry reserves no commit attempt. An
\* attempt that was reserved before the plan expired may still finish.
ExpiredPlanStartsNoAttempt ==
  \A c \in Callers:
    sawExpired[c] => pc[c] \notin {"apply", "applyConflict", "applyError", "finalize"}

=============================================================================
