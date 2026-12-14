---
title: Reading evidence
description: Decide whether a search result supports the change you want to make, and what to check when it doesn't.
sidebar:
  order: 23
---

A search result tells you that the graph holds a related item. It does not tell you that the item explains the code in front of you. Before you act on a result, check that it describes the same code and that it is still true.

For example, you review a change that removes the duplicate-event check from the payments webhook handler. A teammate remembers a bug that involved retries. A search for "retries" will return results. The useful question is whether that bug explains this check.

## Start with the task, then narrow the question

Start with the whole task:

```bash
potpie resolve "review removing duplicate-event handling from payments webhooks" --include decisions,prior_bugs
```

`potpie resolve` uses the task text to infer an intent, and the intent selects the evidence families to search. For this task text, the inferred intent does not search past fixes, so `--include` names the families explicitly. A decision can explain why someone added the check. A past fix can show what failed without it. A verification record can show what someone tested. The output lists the searched families on a `searched=` line. Check that line before you conclude that a record does not exist.

If a result names a handler or a test, use that name in a narrower search. This search looks only for past bugs and fixes:

```bash
potpie search "duplicate webhook delivery" --include prior_bugs
```

## Read a match like a reviewer

Each kind of match calls for a different check:

| Match | What to do with it |
| --- | --- |
| A decision about duplicate deliveries in the payments handler | Open its source. Check that it describes the same handler and that the delivery contract has not changed since. |
| A possible match about retries in the mail worker | Treat it as a lead. Similar wording does not show that payments can receive duplicates. |
| A runbook passage about replaying failed events | Read the surrounding section. An operator replay and an automatic provider retry can reach different code. |

An exact match on an identifier tells you which item you found. It does not tell you whether the item's claim is still true. In this review, a test that delivers the same event twice checks the current behavior. The original decision explains why the team wanted that behavior. You may need both.

![Replay test example in two rows: with the guard on, the handler processes the first delivery and skips the same event when it arrives again. With the guard off, the handler processes both deliveries, if nothing else in the handler prevents a second write.](../assets/replay-test.svg)

The first delivery tells you nothing about the guard, because both versions process it. Count the writes after the second delivery. If the handler still writes only once without the guard, find out what else prevents the duplicate before you credit this check.

## When nothing comes back

First, check [which pot the checkout selects](/products/potpie/concepts/pots-and-sources/). Then check whether anyone recorded the decision or imported the document that you expected. Registering a repository does not add its pull requests or tests to the graph.

If the pot has no answer, go back to the code, the test, or the original discussion. When you know why the check exists, [record the decision and its rationale](/products/potpie/guides/using-context/#record-a-decision-or-fix). The next reviewer can then find it.
