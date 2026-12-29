---- MODULE LedgerFollow ----
(***************************************************************************)
(* A follower copies the deliveries of one ledger stream into a journal    *)
(* and publishes the merges among them to a pot (LED-2 to LED-8 in         *)
(* core-invariants.md).                                                    *)
(*                                                                         *)
(* The ledger, the journal and the pot share no transaction. The follower  *)
(* can stop at every step, and then loses the page and the plan that it    *)
(* only holds in memory. The ledger drops its oldest deliveries, and can   *)
(* start again under a new identity. A plan can end without a write, and   *)
(* a reset or a restore of the pot can take back what a plan wrote.        *)
(***************************************************************************)
EXTENDS Naturals, FiniteSets

CONSTANTS
  MergeOf,     \* delivery -> the merge that it reports, 0 for none
  MaxStream,   \* identities of the stream that are explored
  MaxPlans,
  MaxCrashes,
  OnePage,     \* whether a page and its cursor are saved in one transaction
  SayGap,      \* whether an expired cursor stops the follower
  OwnKey,      \* whether a merge always asks for its plan with its own key
  LandFirst,   \* whether a receipt waits for the verified commit
  AskAfterUndo \* whether a merge asks for another plan if its plan was undone

VARIABLES
  head, floor, stream,         \* the ledger: deliveries floor+1..head are there
  cursor, known, inbox, routed,\* the journal
  work, saved,                 \* the journal: merge -> state, and its plan
  page, held,                  \* memory: a page, and merge -> unsaved plan
  plan, plans,                 \* the pot: plan -> its merge and state
  landed,                      \* ghost: merge -> how often it was written
  undone,                      \* ghost: merge -> how often that was taken back
  accepted,                    \* ghost: deliveries that an operator gave up
  crashes

ledger == <<head, floor, stream>>
journal == <<cursor, known, inbox, routed, work, saved>>
pot == <<plan, plans, landed, undone>>
vars == <<ledger, journal, page, held, pot, accepted, crashes>>

\* Two deliveries report the first merge, and the second reports none.
Stream == <<1, 0, 1>>

Deliveries == DOMAIN MergeOf
Merges == {MergeOf[d] : d \in Deliveries} \ {0}
NoPage == [is |-> "none"]
NoPlan == [merge |-> 0, state |-> "none"]

Init ==
  /\ head = 0 /\ floor = 0 /\ stream = 1
  /\ cursor = 0 /\ known = 0 /\ inbox = {} /\ routed = {}
  /\ work = [m \in Merges |-> "none"]
  /\ saved = [m \in Merges |-> 0]
  /\ page = NoPage
  /\ held = [m \in Merges |-> 0]
  /\ plan = [p \in 1..MaxPlans |-> NoPlan]
  /\ plans = 0
  /\ landed = [m \in Merges |-> 0]
  /\ undone = [m \in Merges |-> 0]
  /\ accepted = {}
  /\ crashes = 0

\* --- the ledger ---

Deliver ==
  /\ head < Cardinality(Deliveries)
  /\ head' = head + 1
  /\ UNCHANGED <<floor, stream, journal, page, held, pot, accepted, crashes>>

Expire ==
  /\ floor < head
  /\ floor' = floor + 1
  /\ UNCHANGED <<head, stream, journal, page, held, pot, accepted, crashes>>

NewStream ==
  /\ stream < MaxStream
  /\ stream' = stream + 1
  /\ UNCHANGED <<head, floor, journal, page, held, pot, accepted, crashes>>

\* --- the journal ---

\* A new identity is read from its start.
From == IF known = stream THEN cursor ELSE 0

Page(after, gap) ==
  \E next \in after..head :
    page' = [is |-> "whole", stream |-> stream, next |-> next, gap |-> gap,
             events |-> (after + 1)..next]

Fetch ==
  /\ page = NoPage
  /\ \/ From >= floor /\ Page(From, {})
     \/ ~SayGap /\ From < floor /\ Page(floor, {})
  /\ UNCHANGED <<ledger, journal, held, pot, accepted, crashes>>

\* An operator gives up what expired.
FetchRest ==
  /\ page = NoPage
  /\ From < floor
  /\ Page(floor, (From + 1)..floor)
  /\ UNCHANGED <<ledger, journal, held, pot, accepted, crashes>>

IsNew == known # page.stream

SaveCursor ==
  /\ cursor' = page.next
  /\ known' = page.stream
  /\ accepted' = (IF IsNew THEN {} ELSE accepted) \cup page.gap
  /\ routed' = IF IsNew THEN {} ELSE routed
  \* Work without a receipt is found again by the replay.
  /\ work' = IF IsNew
             THEN [m \in Merges |-> IF work[m] = "done" THEN "done" ELSE "none"]
             ELSE work
  /\ saved' = IF IsNew
              THEN [m \in Merges |-> IF work[m] = "done" THEN saved[m] ELSE 0]
              ELSE saved
  /\ held' = [m \in Merges |-> 0]

SavePage ==
  /\ OnePage
  /\ page.is = "whole"
  /\ SaveCursor
  /\ inbox' = (IF IsNew THEN {} ELSE inbox) \cup page.events
  /\ page' = NoPage
  /\ UNCHANGED <<ledger, pot, crashes>>

SaveCursorFirst ==
  /\ ~OnePage
  /\ page.is = "whole"
  /\ SaveCursor
  /\ inbox' = IF IsNew THEN {} ELSE inbox
  /\ page' = [page EXCEPT !.is = "events"]
  /\ UNCHANGED <<ledger, pot, crashes>>

SaveEventsLater ==
  /\ page.is = "events"
  /\ inbox' = inbox \cup page.events
  /\ page' = NoPage
  /\ UNCHANGED <<ledger, cursor, known, routed, work, saved, held, pot, accepted, crashes>>

\* One transaction makes work of a delivery, or marks it as skipped.
Route ==
  /\ page = NoPage
  /\ \E d \in inbox :
       /\ inbox' = inbox \ {d}
       /\ routed' = routed \cup {d}
       /\ work' = [m \in Merges |->
            IF m = MergeOf[d] /\ work[m] = "none" THEN "pending" ELSE work[m]]
  /\ UNCHANGED <<ledger, cursor, known, saved, page, held, pot, accepted, crashes>>

\* --- the pot ---

Ended(p) == p # 0 /\ plan[p].state \in {"ended", "undone"}
AsksAgain(p) == Ended(p) /\ (AskAfterUndo \/ plan[p].state = "ended")
Live(m) == {p \in 1..plans : plan[p].merge = m /\ ~Ended(p)}

Propose(m) ==
  /\ page = NoPage
  /\ work[m] = "pending"
  /\ held[m] = 0
  /\ saved[m] = 0 \/ AsksAgain(saved[m])
  /\ IF OwnKey /\ Live(m) # {}
     THEN /\ held' = [held EXCEPT ![m] = CHOOSE p \in Live(m) : TRUE]
          /\ UNCHANGED <<plan, plans>>
     ELSE /\ plans < MaxPlans
          /\ plans' = plans + 1
          /\ plan' = [plan EXCEPT ![plans + 1] = [merge |-> m, state |-> "open"]]
          /\ held' = [held EXCEPT ![m] = plans + 1]
  /\ UNCHANGED <<ledger, journal, page, landed, undone, accepted, crashes>>

SavePlan(m) ==
  /\ page = NoPage
  /\ held[m] # 0
  /\ saved' = [saved EXCEPT ![m] = held[m]]
  /\ held' = [held EXCEPT ![m] = 0]
  /\ UNCHANGED <<ledger, cursor, known, inbox, routed, work, page, pot, accepted, crashes>>

IsOpen(m) ==
  /\ page = NoPage
  /\ work[m] = "pending"
  /\ held[m] = 0
  /\ saved[m] # 0
  /\ plan[saved[m]].state = "open"

Commit(m) ==
  /\ IsOpen(m)
  /\ plan' = [plan EXCEPT ![saved[m]].state = "landed"]
  /\ landed' = [landed EXCEPT ![m] = @ + 1]
  /\ UNCHANGED <<ledger, journal, page, held, plans, undone, accepted, crashes>>

\* The pot moved on, or the deadline passed. One plan is left for each merge.
EndPlan(m) ==
  /\ IsOpen(m)
  /\ plans + Cardinality(Merges) <= MaxPlans
  /\ plan' = [plan EXCEPT ![saved[m]].state = "ended"]
  /\ UNCHANGED <<ledger, journal, page, held, plans, landed, undone, accepted, crashes>>

\* A reset or a restore, also after the receipt is saved (PLN-6).
Undo(p) ==
  /\ plan[p].state = "landed"
  /\ plans + Cardinality(Merges) <= MaxPlans
  /\ plan' = [plan EXCEPT ![p].state = "undone"]
  /\ undone' = [undone EXCEPT ![plan[p].merge] = @ + 1]
  /\ UNCHANGED <<ledger, journal, page, held, plans, landed, accepted, crashes>>

\* Whoever asks for a landed plan again gets the same answer.
Receipt(m) ==
  /\ page = NoPage
  /\ work[m] = "pending"
  /\ held[m] = 0
  /\ saved[m] # 0
  /\ LandFirst => plan[saved[m]].state = "landed"
  /\ work' = [work EXCEPT ![m] = "done"]
  /\ UNCHANGED <<ledger, cursor, known, inbox, routed, saved, page, held, pot, accepted, crashes>>

Crash ==
  /\ crashes < MaxCrashes
  /\ crashes' = crashes + 1
  /\ page' = NoPage
  /\ held' = [m \in Merges |-> 0]
  /\ UNCHANGED <<ledger, journal, pot, accepted>>

Save == SavePage \/ SaveCursorFirst \/ SaveEventsLater
Publish(m) == Propose(m) \/ SavePlan(m) \/ Commit(m) \/ Receipt(m)

Next ==
  \/ Deliver \/ Expire \/ NewStream
  \/ Fetch \/ FetchRest \/ Save \/ Route
  \/ \E m \in Merges : Publish(m) \/ EndPlan(m)
  \/ \E p \in 1..plans : Undo(p)
  \/ Crash

\* Each pass publishes what is saved before it asks for the next page.
Spec ==
  /\ Init
  /\ [][Next]_vars
  /\ WF_vars(Save)
  /\ SF_vars(Route)
  /\ \A m \in Merges :
       SF_vars(Propose(m)) /\ SF_vars(SavePlan(m)) /\ SF_vars(Commit(m)) /\ SF_vars(Receipt(m))

TypeOK ==
  /\ floor \in 0..head
  /\ cursor \in 0..Cardinality(Deliveries)
  /\ inbox \cap routed = {} \/ known > 0
  /\ \A m \in Merges : work[m] \in {"none", "pending", "done"}

\* The cursor passes a delivery only if the journal has it, or if an operator
\* gave it up.
NothingLost == \A d \in 1..cursor : d \in inbox \cup routed \cup accepted

\* What is routed is work, or it was no merge.
SkipIsNoMerge == \A d \in routed : MergeOf[d] # 0 => work[MergeOf[d]] # "none"

\* A merge is written again only if its write was taken back.
LandsOnce == \A m \in Merges : landed[m] <= 1 + undone[m]

ReceiptIsTrue == \A m \in Merges : work[m] = "done" => landed[m] >= 1

WorkEnds == \A m \in Merges : work[m] = "pending" ~> work[m] # "pending"
====
