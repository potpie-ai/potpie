---- MODULE HostTicket ----
(***************************************************************************)
(* One client sends one write to a local daemon that can restart as        *)
(* another version at every step (PRO-11, PRO-13 and PRO-14 in             *)
(* protocol.md).                                                           *)
(*                                                                         *)
(* The write uses something that not every version serves. A daemon that    *)
(* does not serve it must refuse it, because running the rest would be a   *)
(* different write. A reply can be lost, and the client then cannot tell   *)
(* whether the write ran.                                                  *)
(***************************************************************************)
EXTENDS Naturals

CONSTANTS
  MaxBoots,
  PerBoot,     \* whether a ticket is good only for the boot that issued it
  Strict,      \* whether a daemon refuses what it does not know
  NeverResend  \* whether a client leaves a write alone after a lost reply

VARIABLES
  boot, serves,        \* the daemon: which boot, and if it knows the write
  ticket,              \* the client: the boot that issued its ticket, 0 for none
  state,               \* the client: what it knows about its write
  wire,                \* the message on its way, with the ticket of a request
  ran,                 \* ghost: how often the write ran
  changed,             \* ghost: a daemon ran it without the part it did not know
  strange              \* ghost: it ran on a boot that the client never met

vars == <<boot, serves, ticket, state, wire, ran, changed, strange>>

Nothing == [is |-> "nothing", ticket |-> 0]
Request(t) == [is |-> "request", ticket |-> t]
Reply(answer) == [is |-> answer, ticket |-> 0]

Answers == {"done", "unserved", "badticket"}
Settled == {"done", "unserved", "unknown"}

TypeOK ==
  /\ boot \in 1..MaxBoots /\ serves \in BOOLEAN
  /\ ticket \in 0..MaxBoots
  /\ state \in {"new", "sent"} \cup Settled
  /\ wire \in [is : {"nothing", "request"} \cup Answers, ticket : 0..MaxBoots]
  /\ ran \in Nat /\ changed \in BOOLEAN /\ strange \in BOOLEAN

Init ==
  /\ boot = 1 /\ serves \in BOOLEAN
  /\ ticket = 0 /\ state = "new" /\ wire = Nothing
  /\ ran = 0 /\ changed = FALSE /\ strange = FALSE

\* A message that is on its way stays there. The next boot can receive it.
Restart ==
  /\ boot < MaxBoots
  /\ boot' = boot + 1
  /\ serves' \in BOOLEAN
  /\ UNCHANGED <<ticket, state, wire, ran, changed, strange>>

Handshake ==
  /\ state = "new" /\ ticket = 0
  /\ ticket' = boot
  /\ UNCHANGED <<boot, serves, state, wire, ran, changed, strange>>

Send ==
  /\ state = "new" /\ ticket # 0
  /\ state' = "sent"
  /\ wire' = Request(ticket)
  /\ UNCHANGED <<boot, serves, ticket, ran, changed, strange>>

Receive ==
  /\ wire.is = "request"
  /\ IF PerBoot /\ wire.ticket # boot
     THEN wire' = Reply("badticket") /\ UNCHANGED <<ran, changed, strange>>
     ELSE IF ~serves /\ Strict
     THEN wire' = Reply("unserved") /\ UNCHANGED <<ran, changed, strange>>
     ELSE /\ wire' = Reply("done")
          /\ ran' = ran + 1
          /\ changed' = (changed \/ ~serves)
          /\ strange' = (strange \/ wire.ticket # boot)
  /\ UNCHANGED <<boot, serves, ticket, state>>

\* A refused ticket proves that nothing ran, so the client starts again.
Hear ==
  /\ wire.is \in Answers
  /\ wire' = Nothing
  /\ IF wire.is = "badticket"
     THEN state' = "new" /\ ticket' = 0
     ELSE state' = wire.is /\ UNCHANGED ticket
  /\ UNCHANGED <<boot, serves, ran, changed, strange>>

\* The connection breaks before or after the daemon received the request.
Lose ==
  /\ wire.is # "nothing"
  /\ wire' = Nothing
  /\ state' = IF NeverResend THEN "unknown" ELSE "new"
  /\ UNCHANGED <<boot, serves, ticket, ran, changed, strange>>

Next == Restart \/ Handshake \/ Send \/ Receive \/ Hear \/ Lose

Spec == Init /\ [][Next]_vars /\ WF_vars(Handshake) /\ WF_vars(Send)
             /\ WF_vars(Receive) /\ WF_vars(Hear)

\* The two that keep lost replies from causing a second write.
RunsAtMostOnce == ran <= 1
AnswerIsTrue ==
  /\ state = "done" => ran = 1
  /\ state = "unserved" => ran = 0

RunsAsAsked == ~changed
RunsWhereItWasMet == ~strange

\* Restarts end, so the client does not start again for ever.
Settles == <>(state \in Settled)
====
