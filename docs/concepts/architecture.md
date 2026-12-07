---
title: Architecture
description: How coding agents, the CLI, the daemon, and local or managed hosts work together.
sidebar:
  order: 22
---

Ask your agent, “Why does the payments handler skip duplicate events?” Two different jobs happen here. Potpie finds evidence saved for this project. Your agent reads it, checks it against the code, and answers you.

## Follow a local lookup

Start at the terminal and follow the request to the stored decision. You can run the same lookup yourself; the agent doesn't have a private route into the graph.

![Sequence diagram: the CLI sends the task to the local daemon API. The engine reads the selected pot and returns matching evidence through the API to the CLI.](/products/potpie/assets/local-lookup.svg)

Read the arrows from top to bottom. The first crosses a process boundary: `potpie resolve` talks to the daemon over an authenticated local connection. The engine runs on the daemon side. What comes back is ranked evidence, such as a recorded decision or a passage from a runbook. Whoever asked the question still has to decide what that evidence proves.

## Coding agents and the CLI

Potpie's **skills** are instruction files installed into a coding agent's
harness. They teach the agent when to look up project context, when to consult
source material, and what to record for future tasks. Depending on the harness
and install scope, an instruction file such as `AGENTS.md` or `CLAUDE.md` can
point the agent to those skills. The agent uses the same CLI commands you can
run in a terminal. See [Coding agents](/products/potpie/integrations/coding-agents/) for
harness support and installation.

## Local daemon and context engine

Local setup starts the daemon so the graph is available between terminal commands and agent sessions. The daemon also serves the [graph explorer](/products/potpie/guides/graph-explorer/): `potpie ui` lets you inspect the same project's entities and claims in a browser. If a local lookup can't connect, `potpie status` is a better first check than rewriting the question.

## Local and managed hosts

A **host** is the destination for context operations. The **local** host is
the daemon on your machine and is the default. A **managed** host is a
separately configured service that can give teammates access to the same pots.
Selecting a managed host routes context operations to that service; it does
not move a local pot or install skills remotely. Setup, daemon management,
skill installation, and integration logins remain local.

A host-qualified pot reference, such as `managed:payments`, can select both
the host and the pot. An unqualified name is looked up on the selected host,
not across hosts.

This matters when two teammates both have a local pot named `payments`. The names match, but the data lives on different machines. To work from the same evidence, both people need access to the same pot on the same host. See [Use a managed host](/products/potpie/guides/managed-hosts/) for setup.
