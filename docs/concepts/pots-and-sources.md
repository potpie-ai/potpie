---
title: Pots and sources
description: How pots isolate project context and how registered sources affect repository routing.
sidebar:
  order: 21
---

Imagine your payments API and its retry worker live in different repositories. A fix in one changes what the other can assume. If your agent needs to remember that relationship while working in either checkout, register both repositories in the same **pot**.

## Decide what belongs together

![The API and worker repositories both link to the payments pot. The mail repository links to a separate pot, so its retry worker has a different history.](/products/potpie/assets/pot-boundaries.svg)

A **pot** holds one isolated body of project context, including the graph and
any documents imported into it. Use one pot for a project, or share a pot
across repositories that need the same context. A pot has a name and an ID
such as `pot_3fdc0062e631`; either can identify it. A standard local setup
creates and activates a pot named `default`.

Use separate pots when the same words mean different things. A billing project and a mail service might both have a “retry worker”; a search in the billing pot shouldn't bring back the mail team's incident notes. Switching pots changes which evidence you can find. It doesn't copy any of it.

## How Potpie chooses a pot

For context commands that infer the pot from your working directory, Potpie
looks on the [selected host](/products/potpie/concepts/architecture/#local-and-managed-hosts) in
this order:

1. The explicit `--pot` reference, if supplied.
2. The current repository's default pot, if configured.
3. The only pot linked to the current repository, if there is exactly one.
4. The active pot, if no pots are linked or if the active pot is one of
   several linked pots.

If multiple pots are linked and none is the active pot, the command reports
an ambiguous selection instead of choosing one arbitrarily.

For example, suppose `default` is active when you open the payments repository:

| What is configured? | Where does your lookup go? |
| --- | --- |
| The repository default is `payments`. | To `payments`, even though `default` is active. |
| Both `payments` and `sandbox` are linked, with no repository default. | Neither. `default` isn't one of those links, so you must choose. |
| You pass `--pot sandbox` for this lookup. | To `sandbox` for this command. You haven't changed the repository default. |

If a result looks like it belongs to another project, run `potpie pot linked` and `potpie pot default show` from the checkout before changing your search terms.

## Registration is not ingestion

A **source** is a place a pot can draw context from: a code repository, a
Linear team, a Jira project, a Confluence space, a Notion workspace, or a URL.
Registration stores metadata about the source. It does not scan a repository,
fetch a page, or write facts to the graph. Agents can read registered sources
and add relevant facts as they work; imported documents are stored and
indexed separately from source registration.

Registering a repository normally also sets the repository's default pot.
The registration command uses the explicit `--pot` or the active pot, not
the repository's existing default or links. This lets the command establish a
repository association rather than be routed by the one it is changing.

For the webhook example, registering the repository tells the agent where to look. Reading the retry test and recording why it exists gives the next session something to find. See [Manage pots and sources](/products/potpie/guides/pots-and-sources/) for the commands.
