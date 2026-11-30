---
title: Core concepts
description: Pots, sources, the daemon, hosts, skills, records, and how Potpie returns evidence.
---

## Context graph

The context graph stores **claims**: sourced statements about **entities** in
your project, such as a service, a decision, a bug, a person, or a file. Each
claim records where it came from, when it was observed, and how confident it is.
When a fact changes, the newer claim supersedes the older one, and the history
is kept.

Potpie groups facts into families that agents ask for by name:

| Family | Holds |
| --- | --- |
| `decisions` | Decisions and their rationale. |
| `prior_bugs` | Bug patterns, past fixes, and verification history. |
| `coding_preferences` | Conventions and policies for writing code. |
| `owners` | Who owns what. |
| `infra_topology` | Services, environments, datastores, and dependencies. |
| `features` | Product features and where they live. |
| `timeline` | Recent changes, pull requests, tickets, and incidents. |
| `docs` | Document summaries and document text. |
| `resources` | Text of imported documents. |

## Pots

A **pot** is an isolated graph, usually one per project or team. Every read and
write targets exactly one pot. Setup creates a pot named `default`.

The CLI picks a pot for each command in this order:

1. the `--pot` option,
2. the default pot of the current repository, if one is set,
3. the active pot.

Pots have an ID such as `pot_3fdc0062e631` and a name. Either works wherever a
command takes a pot reference.

## Sources

A **source** is something a pot draws context from: a repository, a Linear
team, a Jira project, a Confluence space, a Notion workspace, or a URL.
Registering a source with `potpie source add` stores its metadata only; it does
not scan or ingest anything. Agents add facts from sources as tasks need them.

Registering a repository also makes the pot the **repository default**, so
commands run inside that repository use that pot automatically.

## Daemon

The **daemon** is a background process that owns the local graph and document
stores. The CLI talks to it over a local socket with a per-install credential.
`potpie setup` starts it, and `potpie daemon` commands manage it. The daemon
also serves the graph explorer opened by `potpie ui`.

## Hosts

A **host** is where commands run:

- `local`: the daemon on your machine. Always available, single-user.
- `managed`: a hosted context-graph service shared by a team.

See [Managed hosts](../guides/managed-hosts.md).

## Skills

**Skills** are instruction files that Potpie installs into a coding harness.
They teach the agent when to pull context, how to record learnings, how to add
a repository's baseline, and how to import documents. Potpie also adds a short
managed block to the harness's `AGENTS.md` or `CLAUDE.md` that points the agent
at these skills. See [Coding harnesses and skills](../guides/coding-harnesses.md).

## Records

A **record** is a durable learning written with `potpie record`. Structured
types (`decision`, `fix`, `bug_pattern`, `preference`, `policy`,
`verification`) are validated and read back through their own families.
Free-form types such as `workflow` or `runbook_note` are stored as notes.

## Evidence, not answers

`resolve` and `search` return ranked evidence with sources and confidence. They
never write a summary or call a model. The agent reads the evidence and decides
what it means. Results also report coverage: which families were searched and
whether the match was exact or only possible.
