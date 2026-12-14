---
title: Architecture
description: How coding agents, the CLI, the daemon, and local or managed hosts work together.
sidebar:
  order: 22
---

Potpie splits a context lookup into two jobs. The Potpie CLI and the daemon find evidence stored for the project. The coding agent reads that evidence, checks it against the code, and writes the answer. For example, if you ask your coding agent why the payments handler skips duplicate webhook events, Potpie returns the stored decision and its sources. The agent decides what they prove.

## Follow a local lookup

A coding agent uses the same commands that you run in a terminal. It has no private route into the context graph.

![Sequence diagram inside the local daemon process: the CLI sends a resolve task to the daemon API, the API passes it to the engine, the engine reads the selected pot, and the matching evidence returns through the API to the CLI as ranked results.](../assets/local-lookup.svg)

Read the diagram from top to bottom. The first message crosses a process boundary. `potpie resolve` connects to the daemon over an authenticated local connection. The daemon listens on a private Unix socket, or on a loopback TCP port when a socket is not available, and requires a bearer token. The context engine runs inside the daemon process. The engine returns ranked evidence, such as a recorded decision or a passage from a runbook. The caller still decides what that evidence proves.

## Coding agents and the CLI

Potpie **skills** are instruction files that `potpie` installs into a coding agent's skill directory. A skill tells the agent when to look up project context, when to read source material, and what to record for later tasks. Depending on the coding agent and the install scope, Potpie also merges a short routing block into an instruction file such as `AGENTS.md` or `CLAUDE.md`. The block points the agent to the skills. See [Coding agents](/products/potpie/integrations/coding-agents/) for supported coding agents and installation.

## Local daemon and context engine

`potpie setup` starts the daemon. The daemon keeps the graph available between terminal commands and agent sessions. The daemon also serves the [graph explorer](/products/potpie/guides/graph-explorer/). Run `potpie ui` to inspect the entities and claims in a browser. Without `--pot`, the explorer opens the active pot, not the repository's default pot that lookups use. To inspect the pot that a lookup used, pass it, as in `potpie ui --pot payments`. The explorer needs the daemon. If `CONTEXT_ENGINE_HOST_MODE=in_process` is set, setup does not start the daemon, and `potpie ui` fails with `daemon_unavailable`. If a local lookup cannot connect, run `potpie status` before you rephrase the question. It reports the host, pot, backend, and skill readiness.

## Local and managed hosts

A **host** is the destination for context operations. The **local host** is the daemon on your machine, and it is the default. A **managed host** is a separately configured context graph service that can give teammates access to the same pots. You configure it with `potpie host set <url>`.

When you select a managed host, context operations go to that service. The selection does not move a local pot, and it does not install skills on the managed host. Setup, daemon management, skill installation, and integration logins always run on your machine. `potpie --host managed setup` fails. If you made the managed host active with `potpie host use managed`, `potpie setup` runs against your machine instead.

A host-qualified pot reference such as `managed:payments` selects the host and the pot for one command without changing the active host. `potpie pot use` is the exception: `potpie pot use managed:payments` persists `managed` as the active host, so later unqualified commands target the managed host. `potpie` looks up an unqualified name such as `payments` on the selected host only. It does not search the other host.

Pot names are labels on one host. If two teammates each have a local pot named `payments`, the names match but the data lives on two machines. To work from the same evidence, both people need access to the same pot on the same managed host. See [Use a managed host](/products/potpie/guides/managed-hosts/) for setup.
