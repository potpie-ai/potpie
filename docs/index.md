---
title: Introduction to Potpie
description: Learn what Potpie stores, how coding agents use it, and how to get started locally.
sidebar:
  label: Overview
  order: 1
---

Potpie is an open-source tool that gives coding agents a persistent, sourced context graph for a project. The graph connects code to the decisions, past fixes, owners, and conventions that explain how a project works. Claude Code, Codex, Cursor, and OpenCode can read and update it across sessions.

**[Follow the quickstart](./quickstart/)** to set up Potpie in a repository and read back your first decision. The local setup needs no Potpie account.

![Potpie graph explorer showing connected project entities](https://raw.githubusercontent.com/potpie-ai/potpie/main/assets/web_ui.png)

## How it works

The CLI registers sources such as repositories and issue trackers. Registration alone does not index them. When you ask your agent to learn a repository or investigate a change, its installed skills guide it to read the sources and record what it finds. On a later task, the agent can retrieve the facts and check their evidence. Potpie stores and retrieves context; the coding agent interprets it.

The graph lives on your machine by default. Read the [architecture overview](./concepts/architecture/) for the roles of the CLI, daemon, and storage, or see [managed hosts](./guides/managed-hosts/) to share a graph with a team.

## Where to go next

- **Getting started:** [Install the CLI](./getting-started/installation/) and [set up your first repository](./quickstart/).
- **Concepts:** Learn [what the graph stores](./concepts/context-graph/) and [how pots and sources scope context](./concepts/pots-and-sources/).
- **Guides:** [Read and record context](./guides/using-context/), [explore the graph](./guides/graph-explorer/), or [add documents](./guides/documents/).
- **Integrations:** Configure a [coding agent](./integrations/coding-agents/), connect [source control](./integrations/source-control/), or add [project tools](./integrations/project-tools/).
- **Troubleshooting:** [Diagnose setup, daemon, or search problems](./troubleshooting/).
- **Contributing:** [Set up a development checkout, run tests, or propose a change](./contributing/).
