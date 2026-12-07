---
title: Reading evidence
description: Decide whether a search result supports the change you want to make, and what to check when it doesn't.
sidebar:
  order: 23
---

You’re reviewing a change that removes the duplicate-event check from a payments handler. Someone remembers a bug involving retries. Finding a result for “retries” is easy; the useful question is whether that bug explains **this** check.

## Start with the task, then narrow the question

```bash
potpie resolve "review removing duplicate-event handling from payments webhooks"
```

`resolve` uses the task to choose which kinds of evidence to gather. A decision can explain why the check was added. A past fix can tell you what failed without it. A verification record can tell you what someone tested. Look at which families were searched before assuming one of those records is missing.

If a result names a handler or a test, use that name for a narrower search. To look specifically for past bugs and fixes:

```bash
potpie search "duplicate webhook delivery" --include prior_bugs
```

## Read a match like a reviewer

| Suppose you find… | What would you do with it? |
| --- | --- |
| A decision about duplicate deliveries in the payments handler | Open its source. Check that it describes the same handler and that the delivery contract hasn't changed since. |
| A possible match about retries in the mail worker | Use it as a lead. Similar wording doesn't establish that payments can receive duplicates. |
| A runbook passage about replaying failed events | Read the surrounding section. An operator replay and an automatic provider retry might reach different code. |

Even an exact match on an identifier tells you **which item** you found, not whether its claim is still true. For this review, a test that delivers the same event twice can check present behavior. The original decision can explain why the team wanted that behavior. You may need both.

![Replay test example: both versions process the first event. On redelivery, the guard skips it. Without the guard, the handler may write a second time.](/products/potpie/assets/replay-test.svg)

The first delivery tells you nothing about the guard: both versions pass. Count writes after the **second** delivery. If removing the guard still produces only one write, find out what else prevented the duplicate before crediting this particular check.

## When nothing comes back

First check [which pot the checkout selects](/products/potpie/concepts/pots-and-sources/). Then check whether anyone recorded the decision or imported the document you expected. Registering a repository doesn't put its pull requests or tests in the graph.

If the pot has no answer, go back to the code, test, or original discussion. Once you know why the check exists, [record the decision and its rationale](/products/potpie/guides/using-context/#record-a-learning) so the next reviewer knows where to start.
