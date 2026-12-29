---- MODULE Retrieval ----
(***************************************************************************)
(* A question picks candidates from the indexes, measures them outside of  *)
(* any transaction, and then fetches the claims (RET-4 and RET-6 in        *)
(* core-invariants.md). Claims change, end and lose their readers in       *)
(* between. This module checks that an answer is still one that the pot    *)
(* could have given at one moment during the question.                     *)
(*                                                                         *)
(* A claim is allowed if the filter of the question finds it and its       *)
(* reader may see it. Losing either is the same step here. Claim 1 is the  *)
(* best match, then claim 2, and so on.                                    *)
(***************************************************************************)
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS
  Claims,      \* 1..n, best match first
  Budget,      \* how many candidates a question takes
  MaxChanges,  \* how often the claims change
  FilterFirst, \* whether only allowed claims take places in the budget
  Recheck,     \* whether the fetch applies the filter again
  OneSnapshot  \* whether one transaction fetches all the claims

VARIABLES
  allowed,     \* claim -> whether the question may show it
  text,        \* claim -> the version of its text
  history,     \* ghost: each state of the claims since the question began
  step,        \* "pick", "fetch" or "done"
  picked,      \* the candidates that are not fetched yet
  shown        \* the claims of the answer, as <<claim, text>>

vars == <<allowed, text, history, step, picked, shown>>

Now == [allowed |-> allowed, text |-> text]

Init ==
  /\ allowed \in [Claims -> BOOLEAN]
  /\ text = [c \in Claims |-> 0]
  /\ history = <<Now>>
  /\ step = "pick"
  /\ picked = {}
  /\ shown = {}

Change(c) ==
  /\ step # "done"
  /\ Len(history) <= MaxChanges
  /\ \/ allowed' = [allowed EXCEPT ![c] = ~@] /\ UNCHANGED text
     \/ text' = [text EXCEPT ![c] = @ + 1] /\ UNCHANGED allowed
  /\ history' = Append(history, [allowed |-> allowed', text |-> text'])
  /\ UNCHANGED <<step, picked, shown>>

Best(among) == {c \in among : Cardinality({d \in among : d < c}) < Budget}

Pick ==
  /\ step = "pick"
  /\ picked' = Best(IF FilterFirst THEN {c \in Claims : allowed[c]} ELSE Claims)
  /\ step' = "fetch"
  /\ UNCHANGED <<allowed, text, history, shown>>

Read(claims) == {<<c, text[c]>> : c \in {d \in claims : ~Recheck \/ allowed[d]}}

Fetch ==
  /\ step = "fetch"
  /\ \E claims \in IF OneSnapshot THEN {picked} ELSE {{c} : c \in picked} \cup {{}} :
       /\ shown' = shown \cup Read(claims)
       /\ picked' = picked \ claims
       /\ step' = IF picked' = {} THEN "done" ELSE "fetch"
       /\ claims = {} => picked = {}
  /\ UNCHANGED <<allowed, text, history>>

Next == Pick \/ Fetch \/ \E c \in Claims : Change(c)

Spec == Init /\ [][Next]_vars

\* The claims of an answer were all true and allowed at one moment.
OneMoment ==
  step = "done" =>
    \E i \in 1..Len(history) :
      \A one \in shown :
        history[i].allowed[one[1]] /\ history[i].text[one[1]] = one[2]

\* If nothing changed, a claim that may not be shown took nobody's place.
BestAllowed ==
  step = "done" /\ Len(history) = 1 =>
    {one[1] : one \in shown} = Best({c \in Claims : allowed[c]})

TypeOK ==
  /\ allowed \in [Claims -> BOOLEAN]
  /\ step \in {"pick", "fetch", "done"}
  /\ picked \subseteq Claims

NeverFilledAfterChange == step # "done" \/ Len(history) = 1 \/ Cardinality(shown) < Budget
====
