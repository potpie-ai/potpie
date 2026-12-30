---
title: Introduction to Potpie
description: Learn what Potpie stores, how coding agents use it, and how to get started locally.
sidebar:
  label: Overview
  order: 1
---

Potpie is an open-source CLI that stores a context graph for each project on your machine. The graph links code to the decisions, past fixes, owners, and conventions behind it. Each fact carries a reference to its source. Claude Code, Codex, Cursor, and OpenCode read the graph and write to it across sessions.

[Follow the quickstart](/products/potpie/quickstart/) to set up Potpie in a repository and record your first decision. The local setup needs no Potpie account.

![The Potpie graph explorer showing project entities and the links between them](https://raw.githubusercontent.com/potpie-ai/potpie/main/assets/web_ui.png)

## How it works

You use the Potpie CLI to register sources, such as repositories and issue trackers, in a pot. Registration stores only the source's location. It does not read the source. Potpie installs skills into your coding agent. When you ask the agent to learn a repository or investigate a change, the skills tell it to read the sources and record what it finds. On a later task, the agent retrieves those facts and checks their evidence. Potpie stores and retrieves the facts. The coding agent decides what they mean for the task.

By default, the graph is stored on your machine. The [architecture overview](/products/potpie/concepts/architecture/) explains the roles of the CLI, the daemon, and storage. To share a graph with a team, see [Managed hosts](/products/potpie/guides/managed-hosts/).

## Where to go next

These pages cover the next steps:

- [Install the CLI](/products/potpie/installation/), then [set up your first repository](/products/potpie/quickstart/).
- [Upgrade from Python 2.0.0 through 2.1.0](/products/potpie/installation/#move-from-a-python-release).
- Look up [CLI commands](/products/potpie/reference/cli/), [configuration settings](/products/potpie/reference/configuration/), or [Python SDK methods](/products/potpie/reference/python-sdk/).
- Learn [what the graph stores](/products/potpie/concepts/context-graph/) and [how pots and sources scope context](/products/potpie/concepts/pots-and-sources/).
- [Read and record context](/products/potpie/guides/using-context/), [explore the graph](/products/potpie/guides/graph-explorer/), or [add documents](/products/potpie/guides/documents/).
- Configure a [coding agent](/products/potpie/integrations/coding-agents/), connect [source control](/products/potpie/integrations/source-control/), or add [project tools](/products/potpie/integrations/project-tools/).
- [Diagnose setup, daemon, or search problems](/products/potpie/troubleshooting/).
- [Set up a development checkout, run tests, or propose a change](/products/potpie/contributing/).
