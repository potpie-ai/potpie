---
title: Context graph
description: How Potpie represents project knowledge and returns evidence for a task.
sidebar:
  order: 20
---

Suppose you find a check in the payments service that skips webhook events it has already seen. The code tells you **what** it skips. To decide whether you can remove the check, you need to know **why** someone put it there.

## Follow a decision back to its source

In this example the **entity** is the payments service. The **claim** is that it must skip duplicate webhook events. Two sources help you judge that claim, but they answer different questions.

![The payments service has a decision to skip duplicate events. The pull request explains why; the replay test checks whether the guard still works.](/products/potpie/assets/webhook-claim.svg)

The same service can have many claims: who owns it, where it runs, or which change fixed a bug. Keeping the service separate from the statements about it means a new owner needn’t erase the reason for the webhook check. A claim can carry an observation time and confidence score. When a later claim supersedes it, the old one can remain as history.

See [Graph ontology](/products/potpie/concepts/ontology/) for how entity keys
work and which relationships can connect different types of entities.

## What should you record?

“Investigated webhooks today” won’t help the next person decide anything. “Keep the duplicate-event check because delivery can be retried” gives them a decision and a reason to look up. Include enough scope to tell which handler you mean, and keep a reference to the code, test, or discussion that supports it.

A **record** is a durable learning written with `potpie record`. Structured
records such as `decision`, `fix`, `bug_pattern`, `preference`, `policy`, and
`verification` are validated and retrievable through the relevant evidence
families. Supported free-form records such as `workflow` and `runbook_note`
are stored as notes.

## Evidence families

Potpie groups evidence into named families so a task can look for the kinds
of context it needs. These are common built-in families:

| Family | What it returns |
| --- | --- |
| `decisions` | Decisions and their rationale. |
| `prior_bugs` | Bug patterns, past fixes, and verification history. |
| `coding_preferences` | Conventions and policies for writing code. |
| `owners` | Who owns what. |
| `infra_topology` | Services, environments, datastores, and dependencies. |
| `features` | Product features and where they live. |
| `timeline` | Recent changes, pull requests, tickets, and incidents. |
| `docs` | Document summaries and matching passages. |
| `resources` | Matching text from imported documents. |

## Evidence, not answers

`resolve` gathers context for a task; `search` narrows the lookup to a specific
topic or identifier. Both return ranked evidence rather than a generated
answer. The caller interprets the evidence and can inspect its sources.

For a worked example of deciding what a result actually proves, see [Reading evidence](/products/potpie/concepts/reading-evidence/). To browse the connections in your own pot, [open the graph explorer](/products/potpie/guides/graph-explorer/).
