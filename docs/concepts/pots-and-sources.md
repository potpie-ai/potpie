---
title: Pots and sources
description: How pots isolate project context and how registered sources affect repository routing.
sidebar:
  order: 21
---

A **pot** holds one isolated body of project context. It contains the context graph and any documents imported into it. A lookup in one pot never returns evidence from another pot. Use one pot for a project, or share one pot across repositories that need the same context.

For example, a payments API and its retry worker live in two repositories. A fix in one repository changes what the other can assume. To let your coding agent use that relationship in either checkout, register both repositories in the same pot.

## Decide what belongs together

![Three repositories and two pots: the API repository and the worker repository both link to the payments pot, whose retry worker replays a payment event. The mail repository links to a separate mail pot, whose retry worker retries an email.](../assets/pot-boundaries.svg)

A pot has a name and an ID. On the local host, an ID looks like `pot_3fdc0062e631`. Either the name or the ID identifies the pot. `potpie setup` creates a pot named `default` and makes it the active pot, unless you pass another name with `--pot`.

Use separate pots when the same words mean different things. A billing project and a mail service can both have a "retry worker". A search in the billing pot should not return the mail team's incident notes. Switching pots changes which evidence you can find. It does not copy evidence between pots.

## How Potpie chooses a pot

Context commands such as `potpie resolve`, `potpie search`, and `potpie record` choose a pot on the [selected host](/products/potpie/concepts/architecture/#local-and-managed-hosts). `potpie` checks these options in order and uses the first one that applies:

1. The pot that you name with `--pot`.
2. The default pot of the current repository, if one is set.
3. The only pot linked to the current repository, if exactly one pot is linked.
4. The active pot, if several pots are linked and the active pot is one of them.
5. The active pot, if no pot is linked to the current repository.

If several pots are linked to the repository and none of them is the active pot, the command fails with an `ambiguous_pot` error. It does not choose a pot for you.

For local graph commands, a repository registered by path matches from inside that directory, including its subdirectories. It does not match from a parent directory or from a separate Git checkout nested inside it.

The table below shows the result when `default` is the active pot and you work in the payments repository:

| Configuration | Pot that the lookup uses |
| --- | --- |
| The repository default is `payments`. | `payments`, even though `default` is active. |
| `payments` and `sandbox` are both linked, and no repository default is set. | None. `default` is not one of the linked pots, so you must choose one. |
| You pass `--pot sandbox` for one lookup. | `sandbox`, for this command only. The repository default does not change. |

## Registration is not ingestion

A **source** is a place that a pot can draw context from. A source can be a code repository, a Linear team, a Jira project, a Confluence space, a Notion workspace, or a URL. When you register a source, `potpie` stores its kind, location, and name in the pot. Registration does not scan a repository, fetch a page, or write claims to the graph. Coding agents read registered sources and record relevant facts as they work. Imported documents are stored and indexed separately from source registration.

Registering a repository also sets that pot as the repository's default pot, unless you pass `--no-default`. Registration targets the pot that you name with `--pot`, or the active pot. It ignores the repository's existing default and linked pots. Registration creates the link between the repository and the pot, so it cannot use that link to choose its target.

In the webhook example, registering the repository tells the coding agent where to look. The next session finds something only after someone reads the replay test and records why the check exists. See [Manage pots and sources](/products/potpie/guides/pots-and-sources/) for the commands.
