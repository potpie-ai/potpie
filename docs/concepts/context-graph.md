---
title: Context graph
description: How Potpie represents project knowledge and returns evidence for a task.
sidebar:
  order: 20
---

The **context graph** stores what a project knows as entities and claims about those entities. An **entity** is a thing in the project, such as a service, a team, or a decision. A **claim** is one statement about an entity, linked to the sources that support it. Code shows what a system does. The graph keeps the reasons and the evidence that the code does not show.

For example, the payments service has a check that skips webhook events it has already processed. The code shows what the check skips. Before you remove the check, you need to know why someone added it.

## Follow a decision back to its source

In this example, the entity is the payments service. The claim is that the service must skip duplicate webhook events. Two sources support the claim, and each one answers a different question.

![Graph of one decision: the payments service has the decision "Skip duplicate events" because a retry can deliver the same event twice. A pull request explains why the guard was added. A replay test checks whether the guard still works.](../assets/webhook-claim.svg)

One entity can have many claims, such as who owns it, where it runs, or which change fixed a bug. The graph stores the service separately from the claims about it. When the owner changes, the claim about the webhook check stays. A claim can carry an observation time and a confidence value. When a later claim supersedes an earlier one, the graph marks the earlier claim invalid from that time and keeps it as history.

See [Graph ontology](/products/potpie/concepts/ontology/) for how entity keys work and which relationships can connect different types of entities.

## What to record

A record is useful when it states a decision and its reason. "Investigated webhooks today" does not help the next person decide anything. "Keep the duplicate-event check because the provider can retry a delivery" gives them a decision and a reason to look up. Name the handler that the record applies to. Keep a reference to the code, test, or discussion that supports it.

A **record** is a durable learning that you write with `potpie record`. Structured record types are `decision`, `fix`, `bug_pattern`, `preference`, `policy`, and `verification`. `potpie` validates their required details, and a dedicated reader returns them through the matching evidence family. Free-form record types, such as `workflow` and `runbook_note`, store the summary and details as a note.

## Evidence families

Potpie groups evidence into named families. A task can then ask for only the kinds of context that it needs. Potpie has these built-in families:

| Family | What it returns |
| --- | --- |
| `decisions` | Decisions, their rationale, and what they affect. |
| `prior_bugs` | Bug patterns, fixes that worked, fixes that failed, and verification outcomes. |
| `coding_preferences` | Coding preferences and policies that apply to the task scope. |
| `owners` | Owners of services and repositories, and team membership. |
| `infra_topology` | Services, environments, deployments, and dependencies. |
| `features` | Features that a repository or service provides, and where they are implemented. |
| `timeline` | Activities that mention the scope, such as pull requests, tickets, deploys, and alerts. |
| `docs` | Documents and document sections, matched on their summaries and text. |
| `resources` | Matching passages from the text of imported documents. |

Enabled extensions can add more families. `potpie graph catalog` lists them.

## Evidence, not answers

`potpie resolve` gathers context for a task. `potpie search` looks up a specific phrase or entity. Both commands return ranked evidence, not a generated answer. The caller reads the evidence and can open its sources.

For a worked example of what a result proves, see [Reading evidence](/products/potpie/concepts/reading-evidence/). To browse the connections in your own pot, [open the graph explorer](/products/potpie/guides/graph-explorer/).
